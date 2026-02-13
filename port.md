# Files Used and Paths

This note lists the repository files used to answer the recent questions about pipeline flow, autofocus variants, and precision behavior.

## Core implementation files
- `torchbp/autofocus.py`
- `torchbp/ops/backproj.py`
- `torchbp/csrc/cuda/backproj.cu`

## Test/benchmark files
- `tests/test_torchbp.py`
- `tests/benchmark_backprojection.py`

## Example pipeline files
- `examples/sar_process_safetensor.py`
- `examples/sar_process_safetensor_gpga.py`

## Existing documentation file from previous change
- `docs/fp16_performance_notes.md`
