# Pyc

A lightweight, C-native tensor and numerical compute library inspired by PyTorch—without Python overhead, hidden allocations, or heavy runtime magic.

## Why Pyc?
- **C-first memory control:** Caller-provided output buffers (`out`) in operations so you can reuse memory or control allocation lifetimes.
- **Zero-copy strided views:** `pyc_reshape` and `pyc_transpose` create views with `owns_data = 0` and updated strides, while `pyc_matmul`, `pyc_dot`, and `pyc_copy` respect tensor strides.
- **Strict C11:** Built cleanly with `-std=c11 -Wall -Wextra -Werror -O2`.

## Quick Start

```bash
make all && make clean
```

## Current API (`include/pyc.h`)
- **Allocation & Views:** `pyc_zeros`, `pyc_ones`, `pyc_reshape`, `pyc_transpose`, `pyc_free`
- **Operations:** `pyc_fill`, `pyc_copy`, `pyc_add`, `pyc_sub`, `pyc_mul`, `pyc_scale`, `pyc_axpy`, `pyc_dot`, `pyc_matmul`, `pyc_relu`, `pyc_sigmoid`, `pyc_tanh`
- **Reductions & Losses:** `pyc_sum`, `pyc_mean`, `pyc_mse`

## Examples (`examples/`)
- `linear_step.c`: Basic linear expression and step update with `pyc_matmul`, `pyc_sub`, and `pyc_scale`
- `mse_step.c`: Mean squared error loss and gradient-style step update
- `axpy_step.c`: `pyc_axpy` parameter update step
- `mlp_step.c`: Two-layer forward pass with `pyc_matmul`, `pyc_tanh`, `pyc_sigmoid`, and `pyc_mse`

## Why C over Python (and PyTorch)?

Pyc is not trying to replace the full PyTorch ecosystem or large-scale GPU training frameworks. Instead, it focuses on areas where pure C11 gives clear engineering advantages—especially on resource-constrained devices like a **Raspberry Pi**:

* **No interpreter or heavy runtime overhead:** There is no Python VM, dynamic dispatch per tiny operation, or hidden background runtime magic. What you write is close to what the CPU executes.
* **Explicit memory control & predictable lifetimes:** Callers pass output buffers (`out`) to operations and control allocation and `pyc_free(...)` lifetimes directly, avoiding surprise allocations inside tight loops.
* **Zero-copy strided views:** Operations like `pyc_reshape` and `pyc_transpose` create lightweight views (`owns_data = 0`) instead of needlessly duplicating memory when only layout/strides change.
* **Better fit for constrained hardware (like Raspberry Pi):** Smaller cache sizes, tighter RAM, and long-running edge tasks reward low overhead, careful memory reuse, and predictable behavior—without pulling in a massive runtime stack.
* **Full visibility into the math and data layout:** Every shape, stride, and step is right there in C11, making it ideal for learning how tensor engines work under the hood, experimenting with bare-metal/embedded ideas, or building compact custom compute pipelines.
