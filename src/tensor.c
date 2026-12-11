/*
 * Pyc - Open Source Project
 * Licensed under the MIT License (see LICENSE and NOTICE files).
 *
 * Anyone is welcome to use, copy, modify, add to, or trim parts of this code
 * however they like—and if you can help improve it or contribute, even better!
 */

#include "pyc.h"
#include <stdlib.h>
#include <string.h>

#ifndef PYC_MAX_NDIM
#define PYC_MAX_NDIM 16u
#endif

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

static void fill_contiguous_strides(size_t ndim, const size_t *shape, size_t *strides) {
    size_t stride = 1;
    for (size_t i = ndim; i > 0; i--) {
        strides[i - 1] = stride;
        stride *= shape[i - 1];
    }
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
    if (size > ((size_t)-1) / sizeof(float) || ndim > ((size_t)-1) / sizeof(size_t)) {
        pyc_free(t);
        return NULL;
    }
    t->data = (float *)malloc(size * sizeof(float));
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
    fill_contiguous_strides(ndim, shape, t->strides);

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

PycTensor *pyc_reshape(const PycTensor *t, size_t ndim, const size_t *new_shape) {
    if (!t || !t->data || !new_shape || ndim == 0 || ndim > (size_t)PYC_MAX_NDIM) {
        return NULL;
    }
    size_t new_size = compute_size(ndim, new_shape);
    if (new_size == 0 || new_size != t->size) {
        return NULL;
    }

    PycTensor *view = (PycTensor *)calloc(1, sizeof(PycTensor));
    if (!view) {
        return NULL;
    }

    view->shape = (size_t *)malloc(ndim * sizeof(size_t));
    view->strides = (size_t *)malloc(ndim * sizeof(size_t));
    if (!view->shape || !view->strides) {
        pyc_free(view);
        return NULL;
    }

    view->data = t->data;
    view->ndim = ndim;
    view->size = t->size;
    view->owns_data = 0;

    for (size_t i = 0; i < ndim; i++) {
        view->shape[i] = new_shape[i];
    }
    fill_contiguous_strides(ndim, new_shape, view->strides);
    return view;
}

PycTensor *pyc_transpose(const PycTensor *t) {
    if (!t || !t->data || t->ndim != 2 || !t->shape || !t->strides) {
        return NULL;
    }

    PycTensor *view = (PycTensor *)calloc(1, sizeof(PycTensor));
    if (!view) {
        return NULL;
    }

    view->shape = (size_t *)malloc(2 * sizeof(size_t));
    view->strides = (size_t *)malloc(2 * sizeof(size_t));
    if (!view->shape || !view->strides) {
        pyc_free(view);
        return NULL;
    }

    view->data = t->data;
    view->ndim = 2;
    view->size = t->size;
    view->owns_data = 0;

    view->shape[0] = t->shape[1];
    view->shape[1] = t->shape[0];
    view->strides[0] = t->strides[1];
    view->strides[1] = t->strides[0];
    return view;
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
