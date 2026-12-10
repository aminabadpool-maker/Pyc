#include "pyc.h"
#include <stdlib.h>
#include <string.h>

static size_t compute_size(size_t ndim, const size_t *shape) {
    if (ndim == 0 || !shape) {
        return 0;
    }
    size_t total = 1;
    for (size_t i = 0; i < ndim; i++) {
        if (shape[i] == 0) {
            return 0;
        }
        if (total > (size_t)-1 / shape[i]) {
            return 0;
        }
        total *= shape[i];
    }
    return total;
}

static PycTensor *pyc_alloc_tensor(size_t ndim, const size_t *shape, float fill_val) {
    size_t size = compute_size(ndim, shape);
    if (size == 0) {
        return NULL;
    }

    PycTensor *t = (PycTensor *)calloc(1, sizeof(PycTensor));
    if (!t) {
        return NULL;
    }

    t->shape = (size_t *)malloc(ndim * sizeof(size_t));
    t->strides = (size_t *)malloc(ndim * sizeof(size_t));
    t->data = (float *)malloc(size * sizeof(float));
    if (!t->shape || !t->strides || !t->data) {
        pyc_free(t);
        return NULL;
    }

    t->ndim = ndim;
    t->size = size;
    t->owns_data = 1;

    for (size_t i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
    }

    size_t stride = 1;
    for (size_t i = ndim; i > 0; i--) {
        t->strides[i - 1] = stride;
        stride *= shape[i - 1];
    }

    for (size_t i = 0; i < size; i++) {
        t->data[i] = fill_val;
    }

    return t;
}

PycTensor *pyc_zeros(size_t ndim, const size_t *shape) {
    return pyc_alloc_tensor(ndim, shape, 0.0f);
}

PycTensor *pyc_ones(size_t ndim, const size_t *shape) {
    return pyc_alloc_tensor(ndim, shape, 1.0f);
}

void pyc_free(PycTensor *t) {
    if (!t) {
        return;
    }
    if (t->owns_data) {
        free(t->data);
    }
    free(t->shape);
    free(t->strides);
    free(t);
}
