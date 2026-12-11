#ifndef PYC_FFI_TYPES_H
#define PYC_FFI_TYPES_H

#ifndef PYC_STATUS_DEFINED
#define PYC_STATUS_DEFINED
typedef enum {
    PYC_OK = 0,
    PYC_ERR_NULL = -1,
    PYC_ERR_SHAPE = -2,
    PYC_ERR_ALLOC = -3
} PycStatus;
#endif

#endif /* PYC_FFI_TYPES_H */
