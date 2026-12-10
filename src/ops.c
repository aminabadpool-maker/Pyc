#include "pyc.h"

int pyc_add(const PycTensor *a, const PycTensor *b, PycTensor *out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) {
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
    for (size_t i = 0; i < a->size; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }
    return 0;
}

int pyc_matmul(const PycTensor *a, const PycTensor *b, PycTensor *out) {
    if (!a || !b || !out || !a->data || !b->data || !out->data) {
        return -1;
    }
    if (a->ndim != 2 || b->ndim != 2 || out->ndim != 2) {
        return -1;
    }
    size_t m = a->shape[0];
    size_t k = a->shape[1];
    size_t n = b->shape[1];
    if (b->shape[0] != k || out->shape[0] != m || out->shape[1] != n) {
        return -1;
    }

    for (size_t i = 0; i < m * n; i++) {
        out->data[i] = 0.0f;
    }

    for (size_t i = 0; i < m; i++) {
        for (size_t p = 0; p < k; p++) {
            float av = a->data[i * k + p];
            for (size_t j = 0; j < n; j++) {
                out->data[i * n + j] += av * b->data[p * n + j];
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
