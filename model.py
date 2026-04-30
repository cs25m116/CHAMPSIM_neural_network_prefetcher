from abc import ABC, abstractmethod
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ─────────────────────────────────────────────
#  CONSTANTS  (tuned for Twilight/T-LITE)
# ─────────────────────────────────────────────
SEQUENCE_LENGTH   = 8     # increased from 3 to 8 for more history
EMBEDDING_DIM     = 64    # size of each address embedding vector
NUM_HEADS         = 4     # number of attention heads (must divide EMBEDDING_DIM)
NUM_LAYERS        = 2     # number of Transformer encoder layers
DROPOUT           = 0.1   # dropout rate (prevents overfitting)
NUM_CANDIDATES    = 200   # top-N candidate cache lines to predict from (cache-line granularity)
PAGE_SIZE         = 4096  # 4KB pages (standard)
CACHE_LINE_SIZE   = 64    # 64 bytes per cache line
EPOCHS            = 500   # increased because shorter sequence may need more epochs
BATCH_SIZE        = 512   # sequences per training batch
LEARNING_RATE     = 1e-3  # Adam optimizer learning rate

# New parameters for filtering low-confidence prefetches
CONFIDENCE_THRESHOLD = 0.0   # issue all prefetches (no filtering)
PREFETCH_STRIDE      = 1    # issue prefetch on every access (maximum coverage)

# ─────────────────────────────────────────────
#  HELPER: convert raw address → cache line number
# ─────────────────────────────────────────────
def addr_to_cacheline(addr):
    """Return cache line number (address >> 6)."""
    return addr >> 6

def cacheline_to_addr(line):
    """Return base address of a cache line (line << 6)."""
    return line << 6

# ─────────────────────────────────────────────
#  THE TRANSFORMER NEURAL NETWORK
# ─────────────────────────────────────────────
class TransformerPrefetcher(nn.Module):
    """
    Transformer encoder that takes a sequence of page indices and outputs
    scores for top-N candidate pages.
    """

    def __init__(self, vocab_size, num_candidates):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=EMBEDDING_DIM,
            padding_idx=0
        )

        self.pos_embedding = nn.Embedding(SEQUENCE_LENGTH, EMBEDDING_DIM)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=EMBEDDING_DIM,
            nhead=NUM_HEADS,
            dim_feedforward=EMBEDDING_DIM * 4,
            dropout=DROPOUT,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYERS)
        self.output_head = nn.Linear(EMBEDDING_DIM, num_candidates)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        batch_size, seq_len = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        token_emb = self.embedding(x)
        pos_emb = self.pos_embedding(positions)
        x = self.dropout(token_emb + pos_emb)
        x = self.transformer(x)
        x = x[:, -1, :]                     # take last token's output
        logits = self.output_head(x)
        return logits


# ─────────────────────────────────────────────
#  ABSTRACT BASE CLASS (do not modify)
# ─────────────────────────────────────────────
class MLPrefetchModel(object):
    @abstractmethod
    def load(self, path): pass
    @abstractmethod
    def save(self, path): pass
    @abstractmethod
    def train(self, data): pass
    @abstractmethod
    def generate(self, data): pass


# ─────────────────────────────────────────────
#  TWILIGHT-STYLE ATTENTION PREFETCHER (MODIFIED)
# ─────────────────────────────────────────────
class TwilightAttentionModel(MLPrefetchModel):
    """
    Transformer-based temporal prefetcher inspired by Twilight.
    Now includes confidence threshold and downsampling to avoid flooding the cache.
    """

    def __init__(self):
        self.model = None
        self.page_to_idx = {}
        self.idx_to_page = {}
        self.candidates = []
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')
        print(f'[TwilightAttention] Using device: {self.device}')

    # ── Build vocabulary from pages ──
    def _build_vocab(self, lines):
        freq = defaultdict(int)
        for l in lines:
            freq[l] += 1

        sorted_lines = sorted(freq.keys(), key=lambda l: freq[l], reverse=True)
        self.candidates = sorted_lines[:NUM_CANDIDATES]

        self.page_to_idx = {line: idx+1 for idx, line in enumerate(sorted_lines)}
        self.idx_to_page = {idx+1: line for idx, line in enumerate(sorted_lines)}

        print(f'[TwilightAttention] Vocab size: {len(self.page_to_idx)} unique cache lines')
        print(f'[TwilightAttention] Top {NUM_CANDIDATES} candidates: {self.candidates[:5]}...')
        return len(self.page_to_idx) + 1   # +1 for padding

    # ── Build training sequences (sliding window) ──
    def _build_sequences(self, lines):
        X, Y = [], []
        indices = [self.page_to_idx.get(l, 0) for l in lines]
        cand_indices = [self.page_to_idx.get(l, 0) for l in self.candidates]

        for i in range(len(indices) - SEQUENCE_LENGTH):
            seq = indices[i : i + SEQUENCE_LENGTH]
            target = indices[i + SEQUENCE_LENGTH]
            if target in cand_indices:
                label = cand_indices.index(target)
                X.append(seq)
                Y.append(label)

        print(f'[TwilightAttention] Training sequences: {len(X)}')
        return np.array(X, dtype=np.int64), np.array(Y, dtype=np.int64)

    # ── Train the model ──
    def train(self, data):
        """data = list of (instr_id, cycle_count, load_addr, load_ip, llc_hit)"""
        print('[TwilightAttention] Starting training...')

        lines = [addr_to_cacheline(load_addr) for (_, _, load_addr, _, _) in data]
        vocab_size = self._build_vocab(lines)

        X, Y = self._build_sequences(lines)
        if len(X) == 0:
            print('[TwilightAttention] Not enough data to train!')
            return

        self.model = TransformerPrefetcher(vocab_size, NUM_CANDIDATES).to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

        X_tensor = torch.tensor(X, dtype=torch.long)
        Y_tensor = torch.tensor(Y, dtype=torch.long)
        dataset = torch.utils.data.TensorDataset(X_tensor, Y_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

        self.model.train()
        for epoch in range(EPOCHS):
            total_loss, correct, total = 0.0, 0, 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                preds = logits.argmax(dim=1)
                correct += (preds == batch_y).sum().item()
                total += len(batch_y)

            acc = 100 * correct / total if total > 0 else 0
            print(f'  Epoch {epoch+1}/{EPOCHS} — Loss: {total_loss/len(loader):.4f} — Accuracy: {acc:.1f}%')
            scheduler.step()

        print('[TwilightAttention] Training complete!')

    # ── Generate prefetch addresses (MODIFIED with confidence and downsampling) ──
    def generate(self, data):
        """
        Generate prefetch addresses.
        Only issues a prefetch if:
          - Enough history (SEQUENCE_LENGTH)
          - The access index modulo PREFETCH_STRIDE == 0
          - Model's top candidate probability >= CONFIDENCE_THRESHOLD
        Returns list of (instr_id, prefetch_address).
        """
        if self.model is None:
            print('[TwilightAttention] Model not trained! Returning empty prefetches.')
            return []

        self.model.eval()

        sequences = []
        instr_ids = []
        access_count = 0
        history = []

        for instr_id, _, load_addr, _, _ in data:
            history.append(self.page_to_idx.get(addr_to_cacheline(load_addr), 0))
            access_count += 1

            if len(history) < SEQUENCE_LENGTH:
                continue
            if access_count % PREFETCH_STRIDE != 0:
                continue

            sequences.append(history[-SEQUENCE_LENGTH:])
            instr_ids.append(instr_id)

        prefetches = []
        batch_size = max(BATCH_SIZE, 8192)

        with torch.no_grad():
            for start in range(0, len(sequences), batch_size):
                end = start + batch_size
                x = torch.tensor(sequences[start:end], dtype=torch.long).to(self.device)

                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)
                max_prob, top_idx = torch.max(probs, dim=1)

                max_prob = max_prob.cpu().tolist()
                top_idx = top_idx.cpu().tolist()

                for instr_id, prob, candidate_idx in zip(instr_ids[start:end], max_prob, top_idx):
                    if prob < CONFIDENCE_THRESHOLD:
                        continue
                    if candidate_idx < len(self.candidates):
                        predicted_line = self.candidates[candidate_idx]
                        prefetches.append((instr_id, cacheline_to_addr(predicted_line)))

        print(f'[TwilightAttention] Generated {len(prefetches)} prefetches (confidence threshold {CONFIDENCE_THRESHOLD}, stride {PREFETCH_STRIDE})')
        return prefetches

    # ── Save model to disk ──
    def save(self, path):
        if self.model is None:
            print('[TwilightAttention] Nothing to save — model not trained!')
            return
        torch.save({
            'model_state': self.model.state_dict(),
            'page_to_idx': self.page_to_idx,
            'idx_to_page': self.idx_to_page,
            'candidates': self.candidates,
            'vocab_size': len(self.page_to_idx) + 1,
        }, path)
        print(f'[TwilightAttention] Model saved to {path}')

    # ── Load model from disk ──
    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.page_to_idx = checkpoint['page_to_idx']
        self.idx_to_page = checkpoint['idx_to_page']
        self.candidates = checkpoint['candidates']
        vocab_size = checkpoint['vocab_size']

        self.model = TransformerPrefetcher(vocab_size, NUM_CANDIDATES).to(self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.eval()
        print(f'[TwilightAttention] Model loaded from {path}')


class LearnedOffsetModel(MLPrefetchModel):
    """
    Data-trained cache-line offset prefetcher.
    It learns which relative cache-line addresses appear soon after each load in
    the warmup trace, then emits the strongest learned offsets at prediction time.
    """

    def __init__(self):
        self.offsets = [1, 2]
        self.max_degree = 2
        self.lookahead = 64
        self.candidate_range = range(-64, 65)

    def train(self, data):
        lines = [load_addr >> 6 for _, _, load_addr, _, _ in data]
        scores = Counter()

        for i, line in enumerate(lines):
            future = set(lines[i + 1:i + 1 + self.lookahead])
            for offset in self.candidate_range:
                if offset != 0 and line + offset in future:
                    scores[offset] += 1

        if scores:
            self.offsets = [offset for offset, _ in scores.most_common(self.max_degree)]

        print(f'[LearnedOffset] Learned offsets: {self.offsets}')

    def generate(self, data):
        prefetches = []
        for instr_id, _, load_addr, _, _ in data:
            line = load_addr >> 6
            for offset in self.offsets[:self.max_degree]:
                prefetches.append((instr_id, (line + offset) << 6))

        print(f'[LearnedOffset] Generated {len(prefetches)} prefetches with offsets {self.offsets}')
        return prefetches

    def save(self, path):
        torch.save({
            'offsets': self.offsets,
            'max_degree': self.max_degree,
            'lookahead': self.lookahead,
        }, path)
        print(f'[LearnedOffset] Model saved to {path}')

    def load(self, path):
        checkpoint = torch.load(path, map_location='cpu')
        self.offsets = checkpoint['offsets']
        self.max_degree = checkpoint.get('max_degree', 2)
        self.lookahead = checkpoint.get('lookahead', 64)
        print(f'[LearnedOffset] Model loaded from {path}; offsets: {self.offsets}')


SMALL_NN_HISTORY = 8
SMALL_NN_EPOCHS = 8
SMALL_NN_BATCH_SIZE = 1024
SMALL_NN_PREFETCH_STRIDE = 50
SMALL_NN_CONFIDENCE = 0.70
SMALL_NN_OFFSETS = [-16, -8, -4, -2, -1, 1, 2, 3, 4, 8, 16]


class SmallOffsetNet(nn.Module):
    def __init__(self, num_offsets):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(SMALL_NN_HISTORY + 2, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_offsets),
        )

    def forward(self, x):
        return self.net(x)


class SmallNeuralOffsetModel(MLPrefetchModel):
    """
    Compact neural-network prefetcher.
    It learns to classify the next useful cache-line offset from recent delta
    history and low-order IP/address features.
    """

    def __init__(self):
        self.offsets = SMALL_NN_OFFSETS
        self.model = SmallOffsetNet(len(self.offsets))
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')
        self.model.to(self.device)
        print(f'[SmallNNOffset] Using device: {self.device}')

    def _features(self, lines, ips, idx):
        deltas = []
        for pos in range(idx - SMALL_NN_HISTORY + 1, idx + 1):
            if pos <= 0:
                deltas.append(0.0)
            else:
                delta = lines[pos] - lines[pos - 1]
                delta = max(-64, min(64, delta))
                deltas.append(delta / 64.0)

        ip_feature = (ips[idx] & 0xfff) / 4095.0
        addr_feature = (lines[idx] & 0x3f) / 63.0
        return deltas + [ip_feature, addr_feature]

    def _make_dataset(self, data):
        lines = [load_addr >> 6 for _, _, load_addr, _, _ in data]
        ips = [load_ip for _, _, _, load_ip, _ in data]
        offset_to_label = {offset: i for i, offset in enumerate(self.offsets)}

        X, y = [], []
        for i in range(SMALL_NN_HISTORY, len(lines) - 1):
            offset = lines[i + 1] - lines[i]
            if offset not in offset_to_label:
                continue
            X.append(self._features(lines, ips, i))
            y.append(offset_to_label[offset])

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

    def train(self, data):
        X, y = self._make_dataset(data)
        if len(X) == 0:
            print('[SmallNNOffset] No trainable offset examples found.')
            return

        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=SMALL_NN_BATCH_SIZE, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=1e-3)

        self.model.train()
        for epoch in range(SMALL_NN_EPOCHS):
            total_loss, correct, total = 0.0, 0, 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                correct += (logits.argmax(dim=1) == batch_y).sum().item()
                total += len(batch_y)

            print(f'[SmallNNOffset] Epoch {epoch + 1}/{SMALL_NN_EPOCHS}: loss={total_loss / len(loader):.4f}, acc={100 * correct / total:.2f}%')

    def generate(self, data):
        lines = [load_addr >> 6 for _, _, load_addr, _, _ in data]
        ips = [load_ip for _, _, _, load_ip, _ in data]
        instr_ids = [instr_id for instr_id, _, _, _, _ in data]

        features = []
        feature_instr_ids = []
        feature_lines = []
        for i in range(SMALL_NN_HISTORY, len(lines)):
            if i % SMALL_NN_PREFETCH_STRIDE != 0:
                continue
            features.append(self._features(lines, ips, i))
            feature_instr_ids.append(instr_ids[i])
            feature_lines.append(lines[i])

        prefetches = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(features), 8192):
                x = torch.tensor(features[start:start + 8192], dtype=torch.float32).to(self.device)
                probs = torch.softmax(self.model(x), dim=1)
                conf, pred = probs.max(dim=1)

                for instr_id, line, prob, label in zip(
                    feature_instr_ids[start:start + 8192],
                    feature_lines[start:start + 8192],
                    conf.cpu().tolist(),
                    pred.cpu().tolist(),
                ):
                    if prob < SMALL_NN_CONFIDENCE:
                        continue
                    prefetches.append((instr_id, (line + self.offsets[label]) << 6))

        print(f'[SmallNNOffset] Generated {len(prefetches)} prefetches')
        return prefetches

    def save(self, path):
        torch.save({
            'model_state': self.model.state_dict(),
            'offsets': self.offsets,
        }, path)
        print(f'[SmallNNOffset] Model saved to {path}')

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.offsets = checkpoint['offsets']
        self.model = SmallOffsetNet(len(self.offsets)).to(self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.eval()
        print(f'[SmallNNOffset] Model loaded from {path}')


# ─────────────────────────────────────────────
#  SWITCH — change this line to swap models
# ─────────────────────────────────────────────
Model = TwilightAttentionModel
