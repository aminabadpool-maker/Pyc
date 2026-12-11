#ifndef PYC_FFI_TYPES_H
#define PYC_FFI_TYPES_H

#include <stddef.h>

typedef enum {
    PYC_OK = 0,
    PYC_ERR_NULL = -1,
    PYC_ERR_SHAPE = -2,
    PYC_ERR_ALLOC = -3
} PycStatus;

typedef struct {
    float *data;
    size_t *shape;
    size_t *strides;
    size_t ndim;
    size_t size;
    int owns_data;
} PycTensor;

#endif /* PYC_FFI_TYPES_H */
