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
