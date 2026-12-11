#include "pyc_ffi_types.h"
#ifndef PYC_H
#define PYC_H

#include <stddef.h>

typedef struct {
    float *data;
    size_t *shape;
    size_t *strides;
    size_t ndim;
    size_t size;
    int owns_data;
} PycTensor;

PycTensor *pyc_zeros(size_t ndim, const size_t *shape);
PycTensor *pyc_ones(size_t ndim, const size_t *shape);
PycTensor *pyc_reshape(const PycTensor *t, size_t ndim, const size_t *new_shape);
PycTensor *pyc_transpose(const PycTensor *t);
void       pyc_free(PycTensor *t);

int        pyc_fill(PycTensor *t, float value);
int        pyc_copy(const PycTensor *src, PycTensor *out);
int        pyc_add(const PycTensor *a, const PycTensor *b, PycTensor *out);
int        pyc_sub(const PycTensor *a, const PycTensor *b, PycTensor *out);
int        pyc_mul(const PycTensor *a, const PycTensor *b, PycTensor *out);
int        pyc_scale(const PycTensor *t, float alpha, PycTensor *out);
int        pyc_axpy(float alpha, const PycTensor *x, const PycTensor *y, PycTensor *out);
int        pyc_dot(const PycTensor *a, const PycTensor *b, float *out);
int        pyc_matmul(const PycTensor *a, const PycTensor *b, PycTensor *out);
void       pyc_relu(PycTensor *t);
int        pyc_sigmoid(const PycTensor *t, PycTensor *out);
int        pyc_tanh(const PycTensor *t, PycTensor *out);
int        pyc_sum(const PycTensor *t, float *out);
int        pyc_mean(const PycTensor *t, float *out);
int        pyc_mse(const PycTensor *pred, const PycTensor *target, float *out);

#endif
