# FP16 vs FP32 in torchbp CUDA path

This note summarizes why most CUDA code still computes in FP32 and what speedup to expect from FP16 input data.

## Why most CUDA code uses FP32 math

Based on the current kernels:

- Geometry and phase calculations are done in `float` (`sqrtf`, `asinf`, `atan2f`, `__sincosf`, phase coefficients, coordinate math).
- Accumulation is in FP32 (`pixel_re`, `pixel_im`, weight sums).
- Output tensors are allocated as complex FP32 (`torch::kComplexFloat`) for both polar BP and GPGA helper kernels.
- Cartesian backprojection currently only accepts complex FP32 input.

So, when using complex FP16 input, the implementation mainly reduces input memory traffic; it does **not** switch the whole algorithm to low-precision arithmetic.

## Expected acceleration by stage (rule-of-thumb)

Because the kernels are a mix of interpolation + transcendental math + global memory loads, speedup is typically below the 2x often associated with FP16 tensor-core GEMM.

### 1) Backprojection (polar)

- Expected: **~1.15x to 1.45x**.
- Best case (very memory-bound setups): up to ~1.6x.
- Why: only input samples become half precision; interpolation/phase/accumulation stay FP32.

### 2) GPGA backprojection core

- Expected: **~1.10x to 1.35x**.
- Similar behavior to polar BP: half input, FP32 output and FP32 math for geometry/phase.

### 3) Motion compensation ("mocomp")

In this repository, there is no dedicated CUDA kernel named `mocomp`; the pulse-domain processing path in examples is mostly PyTorch FFT + phase operations.

- If run as currently written (complex64-heavy), FP16 impact is usually **small (~1.0x to 1.2x)**.
- If reworked to true half/AMP-safe FFT + phase chain, potential can be larger, but numerical sensitivity often forces mixed precision.

### 4) End-to-end pipeline from pulses

For the full chain (windowing, FFT, RVP, autofocus iterations, final BP):

- Expected overall: **~1.05x to 1.30x** in most realistic settings.
- Reason: several stages still run effectively in FP32 (positions, phase terms, outputs, parts of autofocus), so only some steps benefit from half input.

## Practical implication

If your goal is maximum speedup, FP16 input alone helps, but the big wins will come from:

1. reducing memory traffic and interpolation cost,
2. reducing autofocus iteration count,
3. fusing pulse-domain steps,
4. selectively keeping critical phase accumulation in FP32 while moving non-critical ops to mixed precision.

