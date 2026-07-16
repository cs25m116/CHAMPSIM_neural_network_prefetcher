# CHAMPSim Neural Network Prefetcher

This repository explores a neural-network-based approach to cache prefetching for ChampSim-style memory traces. The implementation is inspired by the general idea behind attention-based and learned prefetching methods: instead of relying only on fixed heuristics, the prefetcher uses recent memory-access history to learn patterns that are likely to recur and to issue future cache-line requests ahead of time.

## About the paper-inspired idea

The underlying research idea is simple but important: many memory access streams contain temporal structure. If a prefetcher can recognize these recurring patterns early, it can reduce cache misses and improve system performance. In the spirit of the paper’s direction, this repository implements a lightweight experimental version of that idea using neural models rather than purely hand-crafted rules.

The core motivation is to move from static prefetching policies toward learned behavior that can adapt to the observed access stream.

## What this repository contains

The project focuses on a small set of prefetching models implemented in [model.py](model.py):

- TwilightAttentionModel: a Transformer-style model that uses a short history window to predict likely next cache lines.
- LearnedOffsetModel: a simple learned-offset prefetcher that discovers recurring relative cache-line patterns from the trace.
- SmallNeuralOffsetModel: a compact neural network that predicts useful offsets using delta history and simple address/IP features.

All of these models share a basic interface:

- load(path)
- save(path)
- train(data)
- generate(data)

The expected input format is a list of tuples shaped like this:

```python
(instr_id, cycle_count, load_addr, load_ip, llc_hit)
```

## How the approach works

The implementation follows a typical trace-driven workflow:

1. Memory addresses are converted into cache-line numbers.
2. A sliding window of recent accesses is used as the model input.
3. The model predicts one or more future cache-line targets.
4. Prefetches are emitted only when the model confidence is high enough, which helps reduce useless traffic.

This makes the code suitable as a research prototype for comparing learned prefetchers against simpler rule-based baselines.

## Repository contents

- [model.py](model.py): core model definitions, training logic, and inference logic.
- [report_bfs10_results.csv](report_bfs10_results.csv): evaluation summary for the bfs-10 trace.
- [report_bfs19_results.csv](report_bfs19_results.csv): evaluation summary for the bfs-19 trace.
- [report_bfs19_results_v2.csv](report_bfs19_results_v2.csv): alternate bfs-19 evaluation artifacts.
- [report_bfs19_cacheline.csv](report_bfs19_cacheline.csv): cache-line level reporting for the bfs-19 trace.
- Trace files such as [bfs-10.trace-from_file.txt](bfs-10.trace-from_file.txt) and [bfs-10.trace-small_nn.txt](bfs-10.trace-small_nn.txt): example traces used during experimentation.
- [model_bc-0.txt.xz_TwilightAttention.pt](model_bc-0.txt.xz_TwilightAttention.pt): an example saved checkpoint.

## Requirements

The code depends on:

- Python 3.8+
- NumPy
- PyTorch

Install them with:

```bash
pip install numpy torch
```

## Quick start

This repository is primarily a model module rather than a standalone CLI, so the workflow is usually:

```python
from model import TwilightAttentionModel

model = TwilightAttentionModel()
model.train(training_data)
prefetches = model.generate(test_data)
model.save("my_model.pt")
```

To switch to a different model, change the final line in [model.py](model.py):

```python
Model = TwilightAttentionModel
```

## Notes on the included results

The provided CSV reports are included as experiment artifacts. They show that simple learned offset-based strategies can sometimes perform very well on these traces, while the more complex neural variants may behave differently depending on the data and the filtering settings.

For example, the bfs-10 report shows that the best offset-based method achieved strong IPC and coverage improvements compared with the baseline. These results should be interpreted as part of a research prototype rather than a definitive benchmark.

## Summary

This repository is best viewed as a compact, trace-driven research prototype for exploring learned prefetching ideas in a simple and understandable way. It is useful for understanding how neural prefetchers can be constructed, trained, and compared against simpler heuristics.
