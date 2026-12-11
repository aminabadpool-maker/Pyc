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

static int check_same_shape_3(const PycTensor *a, const PycTensor *b, const PycTensor *out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) {
        return -1;
    }
    if (!a->shape || !b->shape || !out->shape) {
        return -1;
    }
    if (a->ndim != b->ndim || a->ndim != out->ndim || a->size != b->size || a->size != out->size) {
        return -1;
    }
    for (size_t i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i] || a->shape[i] != out->shape[i]) {
            return -1;
        }
    }
    return 0;
}

static int check_same_shape_2(const PycTensor *t, const PycTensor *out) {
    if (!t || !out || !t->data || !out->data) {
        return -1;
    }
    if (!t->shape || !out->shape || t->ndim != out->ndim || t->size != out->size) {
        return -1;
    }
    for (size_t i = 0; i < t->ndim; i++) {
        if (t->shape[i] != out->shape[i]) {
            return -1;
        }
    }
    return 0;
}

int pyc_fill(PycTensor *t, float value) {
    if (!t || !t->data) {
        return -1;
    }
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] = value;
    }
    return 0;
}

int pyc_copy(const PycTensor *src, PycTensor *out) {
    if (!src || !out || !src->data || !out->data) {
        return -1;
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
    if (check_same_shape_3(a, b, out) != 0) {
        return -1;
    }
    for (size_t i = 0; i < a->size; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }
    return 0;
}

int pyc_sub(const PycTensor *a, const PycTensor *b, PycTensor *out) {
    if (check_same_shape_3(a, b, out) != 0) {
        return -1;
    }
    for (size_t i = 0; i < a->size; i++) {
        out->data[i] = a->data[i] - b->data[i];
    }
    return 0;
}

int pyc_mul(const PycTensor *a, const PycTensor *b, PycTensor *out) {
    if (check_same_shape_3(a, b, out) != 0) {
        return -1;
    }
    for (size_t i = 0; i < a->size; i++) {
        out->data[i] = a->data[i] * b->data[i];
    }
    return 0;
}

int pyc_scale(const PycTensor *t, float alpha, PycTensor *out) {
    if (check_same_shape_2(t, out) != 0) {
        return -1;
    }
    for (size_t i = 0; i < t->size; i++) {
        out->data[i] = t->data[i] * alpha;
    }
    return 0;
}

int pyc_axpy(float alpha, const PycTensor *x, const PycTensor *y, PycTensor *out) {
    if (check_same_shape_3(x, y, out) != 0) {
        return -1;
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
    size_t m = a->shape[0];
    size_t k = a->shape[1];
    size_t n = b->shape[1];
    if (b->shape[0] != k || out->shape[0] != m || out->shape[1] != n) {
        return -1;
    }

    size_t sa0 = a->strides[0], sa1 = a->strides[1];
    size_t sb0 = b->strides[0], sb1 = b->strides[1];
    size_t so0 = out->strides[0], so1 = out->strides[1];

    if (sa0 == k && sa1 == 1 && sb0 == n && sb1 == 1 && so0 == n && so1 == 1) {
        const size_t bs = PYC_MATMUL_TILE;
        for (size_t idx = 0; idx < m * n; idx++) {
            out->data[idx] = 0.0f;
        }

        for (size_t ii = 0; ii < m; ii += bs) {
            size_t i_max = (ii + bs < m) ? (ii + bs) : m;
            for (size_t pp = 0; pp < k; pp += bs) {
                size_t p_max = (pp + bs < k) ? (pp + bs) : k;
                for (size_t jj = 0; jj < n; jj += bs) {
                    size_t j_max = (jj + bs < n) ? (jj + bs) : n;

                    for (size_t i = ii; i < i_max; i++) {
                        float *c_row = out->data + i * n;
                        for (size_t p = pp; p < p_max; p++) {
                            float av = a->data[i * k + p];
                            const float *b_row = b->data + p * n;
                            for (size_t j = jj; j < j_max; j++) {
                                c_row[j] += av * b_row[j];
                            }
                        }
                    }
                }
            }
        }
        return 0;
    }

    /* مسیر بهینه وقتی A و out پیوسته و B ترانهاده است: B_trans[j][p] در data[j * k + p] */
    if (sa0 == k && sa1 == 1 && sb0 == 1 && sb1 == k && so0 == n && so1 == 1) {
        const size_t bs = PYC_MATMUL_TILE;
        for (size_t idx = 0; idx < m * n; idx++) {
            out->data[idx] = 0.0f;
        }

        for (size_t ii = 0; ii < m; ii += bs) {
            size_t i_max = (ii + bs < m) ? (ii + bs) : m;
            for (size_t jj = 0; jj < n; jj += bs) {
                size_t j_max = (jj + bs < n) ? (jj + bs) : n;
                for (size_t pp = 0; pp < k; pp += bs) {
                    size_t p_max = (pp + bs < k) ? (pp + bs) : k;

                    for (size_t i = ii; i < i_max; i++) {
                        const float *a_row = a->data + i * k;
                        float *c_row = out->data + i * n;
                        for (size_t j = jj; j < j_max; j++) {
                            const float *bt_row = b->data + j * k;
                            double acc = (double)c_row[j];
                            for (size_t p = pp; p < p_max; p++) {
                                acc += (double)a_row[p] * (double)bt_row[p];
                            }
                            c_row[j] = (float)acc;
                        }
                    }
                }
            }
        }
        return 0;
    }

    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            out->data[i * so0 + j * so1] = 0.0f;
        }
    }

    for (size_t i = 0; i < m; i++) {
        for (size_t p = 0; p < k; p++) {
            float av = a->data[i * sa0 + p * sa1];
            for (size_t j = 0; j < n; j++) {
                out->data[i * so0 + j * so1] += av * b->data[p * sb0 + j * sb1];
            }
        }
    }
    return 0;
}

void pyc_relu(PycTensor *t) {
    if (!t || !t->data) {
        return;
    }
    for (size_t i = 0; i < t->size; i++) {
        if (t->data[i] < 0.0f) {
            t->data[i] = 0.0f;
        }
    }
}

int pyc_sigmoid(const PycTensor *t, PycTensor *out) {
    if (check_same_shape_2(t, out) != 0) {
        return -1;
    }
    for (size_t i = 0; i < t->size; i++) {
        float x = t->data[i];
        out->data[i] = 1.0f / (1.0f + expf(-x));
    }
    return 0;
}

int pyc_tanh(const PycTensor *t, PycTensor *out) {
    if (check_same_shape_2(t, out) != 0) {
        return -1;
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
    for (size_t i = 0; i < t->size; i++) {
        acc += (double)t->data[i];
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
    for (size_t i = 0; i < pred->size; i++) {
        double diff = (double)pred->data[i] - (double)target->data[i];
        acc += diff * diff;
    }
    *out = (float)(acc / (double)pred->size);
    return 0;
}
