/*
 * Pyc - Open Source Project
 * Licensed under the MIT License (see LICENSE and NOTICE files).
 *
 * Anyone is welcome to use, copy, modify, add to, or trim parts of this code
 * however they like—and if you can help improve it or contribute, even better!
 */

#include "pyc.h"
#include <math.h>


#if defined(__GNUC__) || defined(__clang__)
#define PYC_HELPER_UNUSED __attribute__((unused))
#else
#define PYC_HELPER_UNUSED
#endif

PYC_HELPER_UNUSED static inline PycStatus pyc_check_tensor_basic(const PycTensor *t) {
    if (!t || !t->data || !t->shape || !t->strides) {
        return PYC_ERR_NULL;
    }
    if (t->ndim == 0) {
        return PYC_ERR_SHAPE;
    }
    return PYC_OK;
}

PYC_HELPER_UNUSED static inline PycStatus pyc_check_same_shape(const PycTensor *a, const PycTensor *b) {
    PycStatus st = pyc_check_tensor_basic(a);
    if (st != PYC_OK) return st;
    st = pyc_check_tensor_basic(b);
    if (st != PYC_OK) return st;

    if (a->ndim != b->ndim) {
        return PYC_ERR_SHAPE;
    }
    for (size_t d = 0; d < a->ndim; ++d) {
        if (a->shape[d] != b->shape[d]) {
            return PYC_ERR_SHAPE;
        }
    }
    return PYC_OK;
}

PYC_HELPER_UNUSED static inline PycStatus pyc_check_matmul_shapes(const PycTensor *a,
                                                                  const PycTensor *b,
                                                                  const PycTensor *out) {
    PycStatus st = pyc_check_tensor_basic(a);
    if (st != PYC_OK) return st;
    st = pyc_check_tensor_basic(b);
    if (st != PYC_OK) return st;
    st = pyc_check_tensor_basic(out);
    if (st != PYC_OK) return st;

    if (a->ndim != 2 || b->ndim != 2 || out->ndim != 2) {
        return PYC_ERR_SHAPE;
    }
    if (a->shape[1] != b->shape[0] ||
        out->shape[0] != a->shape[0] ||
        out->shape[1] != b->shape[1]) {
        return PYC_ERR_SHAPE;
    }
    return PYC_OK;
}



static int pyc_is_contiguous(const PycTensor *t) {
    if (!t || !t->shape || !t->strides || t->ndim == 0) {
        return 0;
    }
    size_t expected = 1u;
    for (size_t d = t->ndim; d > 0; d--) {
        if (t->strides[d - 1] != expected) {
            return 0;
        }
        if (t->shape[d - 1] > 0 && expected > ((size_t)-1) / t->shape[d - 1]) {
            return 0;
        }
        expected *= t->shape[d - 1];
    }
    return 1;
}

static size_t pyc_linear_to_offset(const PycTensor *t, size_t linear_idx) {
    size_t rem = linear_idx;
    size_t off = 0u;
    for (size_t d = t->ndim; d > 0; d--) {
        size_t dim = t->shape[d - 1];
        size_t coord = (dim > 0) ? (rem % dim) : 0u;
        rem = (dim > 0) ? (rem / dim) : 0u;
        off += coord * t->strides[d - 1];
    }
    return off;
}

int pyc_fill(PycTensor *t, float value) {
    PycStatus st = pyc_check_tensor_basic(t);
    if (st != PYC_OK) {
        return (int)st;
    }
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] = value;
    }
    return 0;
}

int pyc_copy(const PycTensor *src, PycTensor *out) {
    PycStatus st = pyc_check_same_shape(src, out);
    if (st != PYC_OK) {
        return (int)st;
    }
    if (!src->shape || !src->strides || !out->shape || !out->strides) {
        return -1;
    }
    if (src->ndim != out->ndim || src->size != out->size || src->ndim == 0 || src->ndim > 16) {
        return -1;
    }
    for (size_t i = 0; i < src->ndim; i++) {
        if (src->shape[i] != out->shape[i] || src->shape[i] == 0) {
            return -1;
        }
    }
    if (src->ndim == 1) {
        size_t n = src->shape[0];
        size_t ss0 = src->strides[0], so0 = out->strides[0];
        for (size_t i = 0; i < n; i++) {
            out->data[i * so0] = src->data[i * ss0];
        }
        return 0;
    }
    if (src->ndim == 2) {
        size_t r = src->shape[0], c = src->shape[1];
        size_t ss0 = src->strides[0], ss1 = src->strides[1];
        size_t so0 = out->strides[0], so1 = out->strides[1];
        for (size_t i = 0; i < r; i++) {
            for (size_t j = 0; j < c; j++) {
                out->data[i * so0 + j * so1] = src->data[i * ss0 + j * ss1];
            }
        }
        return 0;
    }
    size_t coords[16] = {0};
    for (size_t elem = 0; elem < src->size; elem++) {
        size_t src_off = 0, out_off = 0;
        for (size_t d = 0; d < src->ndim; d++) {
            src_off += coords[d] * src->strides[d];
            out_off += coords[d] * out->strides[d];
        }
        out->data[out_off] = src->data[src_off];
        for (size_t d = src->ndim; d > 0; d--) {
            coords[d - 1]++;
            if (coords[d - 1] < src->shape[d - 1]) {
                break;
            }
            coords[d - 1] = 0;
        }
    }
    return 0;
}

int pyc_add(const PycTensor *a, const PycTensor *b, PycTensor *out) {
    PycStatus st = pyc_check_same_shape(a, b);
    if (st != PYC_OK) {
        return (int)st;
    }
    st = pyc_check_same_shape(a, out);
    if (st != PYC_OK) {
        return (int)st;
    }
    if (pyc_is_contiguous(a) && pyc_is_contiguous(b) && pyc_is_contiguous(out)) {
        for (size_t i = 0; i < a->size; i++) {
            out->data[i] = a->data[i] + b->data[i];
        }
    } else {
        for (size_t i = 0; i < a->size; i++) {
            size_t ia = pyc_linear_to_offset(a, i);
            size_t ib = pyc_linear_to_offset(b, i);
            size_t io = pyc_linear_to_offset(out, i);
            out->data[io] = a->data[ia] + b->data[ib];
        }
    }
    return 0;
}

int pyc_sub(const PycTensor *a, const PycTensor *b, PycTensor *out) {
    PycStatus st = pyc_check_same_shape(a, b);
    if (st != PYC_OK) {
        return (int)st;
    }
    st = pyc_check_same_shape(a, out);
    if (st != PYC_OK) {
        return (int)st;
    }
    if (pyc_is_contiguous(a) && pyc_is_contiguous(b) && pyc_is_contiguous(out)) {
        for (size_t i = 0; i < a->size; i++) {
            out->data[i] = a->data[i] - b->data[i];
        }
    } else {
        for (size_t i = 0; i < a->size; i++) {
            size_t ia = pyc_linear_to_offset(a, i);
            size_t ib = pyc_linear_to_offset(b, i);
            size_t io = pyc_linear_to_offset(out, i);
            out->data[io] = a->data[ia] - b->data[ib];
        }
    }
    return 0;
}

int pyc_mul(const PycTensor *a, const PycTensor *b, PycTensor *out) {
    PycStatus st = pyc_check_same_shape(a, b);
    if (st != PYC_OK) {
        return (int)st;
    }
    st = pyc_check_same_shape(a, out);
    if (st != PYC_OK) {
        return (int)st;
    }
    if (pyc_is_contiguous(a) && pyc_is_contiguous(b) && pyc_is_contiguous(out)) {
        for (size_t i = 0; i < a->size; i++) {
            out->data[i] = a->data[i] * b->data[i];
        }
    } else {
        for (size_t i = 0; i < a->size; i++) {
            size_t ia = pyc_linear_to_offset(a, i);
            size_t ib = pyc_linear_to_offset(b, i);
            size_t io = pyc_linear_to_offset(out, i);
            out->data[io] = a->data[ia] * b->data[ib];
        }
    }
    return 0;
}

int pyc_scale(const PycTensor *t, float alpha, PycTensor *out) {
    PycStatus st = pyc_check_same_shape(t, out);
    if (st != PYC_OK) {
        return (int)st;
    }
    for (size_t i = 0; i < t->size; i++) {
        out->data[i] = t->data[i] * alpha;
    }
    return 0;
}

int pyc_axpy(float alpha, const PycTensor *x, const PycTensor *y, PycTensor *out) {
    PycStatus st = pyc_check_same_shape(x, y);
    if (st != PYC_OK) {
        return (int)st;
    }
    st = pyc_check_same_shape(x, out);
    if (st != PYC_OK) {
        return (int)st;
    }
    for (size_t i = 0; i < x->size; i++) {
        out->data[i] = alpha * x->data[i] + y->data[i];
    }
    return 0;
}

int pyc_dot(const PycTensor *a, const PycTensor *b, float *out) {
    if (!out) {
        return (int)PYC_ERR_NULL;
    }
    PycStatus st = pyc_check_same_shape(a, b);
    if (st != PYC_OK) {
        return (int)st;
    }
    if (!a->shape || !a->strides || !b->shape || !b->strides) {
        return -1;
    }
    if (a->ndim != 1 || b->ndim != 1 || a->shape[0] != b->shape[0] || a->shape[0] == 0) {
        return -1;
    }
    size_t n = a->shape[0];
    size_t sa0 = a->strides[0];
    size_t sb0 = b->strides[0];
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += (double)a->data[i * sa0] * (double)b->data[i * sb0];
    }
    *out = (float)acc;
    return 0;
}

#ifndef PYC_MATMUL_TILE
#define PYC_MATMUL_TILE 32
#endif

#ifndef PYC_MATMUL_TILE
#define PYC_MATMUL_TILE 32
#endif



int pyc_matmul(const PycTensor *a, const PycTensor *b, PycTensor *out) {
    PycStatus st = pyc_check_matmul_shapes(a, b, out);
    if (st != PYC_OK) {
        return (int)st;
    }

    const size_t m = a->shape[0];
    const size_t k_dim = a->shape[1];
    const size_t n = b->shape[1];

    const size_t sa0 = a->strides[0];
    const size_t sa1 = a->strides[1];
    const size_t sb0 = b->strides[0];
    const size_t sb1 = b->strides[1];
    const size_t so0 = out->strides[0];
    const size_t so1 = out->strides[1];

    const int a_contig = (sa0 == k_dim && sa1 == 1);
    const int b_contig = (sb0 == n && sb1 == 1);
    const int o_contig = (so0 == n && so1 == 1);

    const size_t TILE = 32;

    if (a_contig && b_contig && o_contig) {
        const size_t total = m * n;
        for (size_t idx = 0; idx < total; ++idx) {
            out->data[idx] = 0.0f;
        }
        for (size_t ii = 0; ii < m; ii += TILE) {
            const size_t i_max = (ii + TILE < m) ? (ii + TILE) : m;
            for (size_t kk = 0; kk < k_dim; kk += TILE) {
                const size_t k_max = (kk + TILE < k_dim) ? (kk + TILE) : k_dim;
                for (size_t jj = 0; jj < n; jj += TILE) {
                    const size_t j_max = (jj + TILE < n) ? (jj + TILE) : n;

                    for (size_t i = ii; i < i_max; ++i) {
                        const float *a_row = a->data + i * k_dim;
                        float *o_row = out->data + i * n;
                        for (size_t k = kk; k < k_max; ++k) {
                            const float a_ik = a_row[k];
                            const float *b_row = b->data + k * n;
                            for (size_t j = jj; j < j_max; ++j) {
                                o_row[j] += a_ik * b_row[j];
                            }
                        }
                    }
                }
            }
        }
        return (int)PYC_OK;
    }

    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            out->data[i * so0 + j * so1] = 0.0f;
        }
    }

    for (size_t ii = 0; ii < m; ii += TILE) {
        const size_t i_max = (ii + TILE < m) ? (ii + TILE) : m;
        for (size_t kk = 0; kk < k_dim; kk += TILE) {
            const size_t k_max = (kk + TILE < k_dim) ? (kk + TILE) : k_dim;
            for (size_t jj = 0; jj < n; jj += TILE) {
                const size_t j_max = (jj + TILE < n) ? (jj + TILE) : n;

                for (size_t i = ii; i < i_max; ++i) {
                    const float *a_row = a->data + i * sa0;
                    float *o_row = out->data + i * so0;
                    for (size_t k = kk; k < k_max; ++k) {
                        const float a_ik = a_row[k * sa1];
                        const float *b_row = b->data + k * sb0;
                        for (size_t j = jj; j < j_max; ++j) {
                            o_row[j * so1] += a_ik * b_row[j * sb1];
                        }
                    }
                }
            }
        }
    }

    return (int)PYC_OK;
}

void pyc_relu(PycTensor *t) {
    if (pyc_check_tensor_basic(t) != PYC_OK) {
        return;
    }
    for (size_t i = 0; i < t->size; i++) {
        if (t->data[i] < 0.0f) {
            t->data[i] = 0.0f;
        }
    }
}

int pyc_sigmoid(const PycTensor *t, PycTensor *out) {
    PycStatus st = pyc_check_same_shape(t, out);
    if (st != PYC_OK) {
        return (int)st;
    }
    for (size_t i = 0; i < t->size; i++) {
        float x = t->data[i];
        out->data[i] = 1.0f / (1.0f + expf(-x));
    }
    return 0;
}

int pyc_tanh(const PycTensor *t, PycTensor *out) {
    PycStatus st = pyc_check_same_shape(t, out);
    if (st != PYC_OK) {
        return (int)st;
    }
    for (size_t i = 0; i < t->size; i++) {
        out->data[i] = tanhf(t->data[i]);
    }
    return 0;
}

int pyc_sum(const PycTensor *t, float *out) {
    if (!out) {
        return (int)PYC_ERR_NULL;
    }
    PycStatus st = pyc_check_tensor_basic(t);
    if (st != PYC_OK) {
        return (int)st;
    }
    double acc = 0.0;
    if (pyc_is_contiguous(t)) {
        for (size_t i = 0; i < t->size; i++) {
            acc += (double)t->data[i];
        }
    } else {
        for (size_t i = 0; i < t->size; i++) {
            size_t it = pyc_linear_to_offset(t, i);
            acc += (double)t->data[it];
        }
    }
    *out = (float)acc;
    return 0;
}

int pyc_mean(const PycTensor *t, float *out) {
    if (!out) {
        return (int)PYC_ERR_NULL;
    }
    PycStatus st = pyc_check_tensor_basic(t);
    if (st != PYC_OK) {
        return (int)st;
    }
    float s = 0.0f;
    if (pyc_sum(t, &s) != 0) {
        return -1;
    }
    *out = s / (float)t->size;
    return 0;
}

int pyc_mse(const PycTensor *pred, const PycTensor *target, float *out) {
    if (!out) {
        return (int)PYC_ERR_NULL;
    }
    PycStatus st = pyc_check_same_shape(pred, target);
    if (st != PYC_OK) {
        return (int)st;
    }
    if (!pred->shape || !target->shape || pred->ndim != target->ndim || pred->size != target->size || pred->size == 0) {
        return -1;
    }
    for (size_t i = 0; i < pred->ndim; i++) {
        if (pred->shape[i] != target->shape[i]) {
            return -1;
        }
    }
    double acc = 0.0;
    if (pyc_is_contiguous(pred) && pyc_is_contiguous(target)) {
        for (size_t i = 0; i < pred->size; i++) {
            double diff = (double)pred->data[i] - (double)target->data[i];
            acc += diff * diff;
        }
    } else {
        for (size_t i = 0; i < pred->size; i++) {
            size_t ip = pyc_linear_to_offset(pred, i);
            size_t it = pyc_linear_to_offset(target, i);
            double diff = (double)pred->data[ip] - (double)target->data[it];
            acc += diff * diff;
        }
    }
    *out = (float)(acc / (double)pred->size);
    return 0;
}
