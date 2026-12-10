#include "pyc.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    size_t sh[2] = {2, 2};
    PycTensor *pred = pyc_ones(2, sh);
    PycTensor *target = pyc_zeros(2, sh);
    PycTensor *err = pyc_zeros(2, sh);
    PycTensor *sq_err = pyc_zeros(2, sh);
    PycTensor *grad_step = pyc_zeros(2, sh);
    float mse = 0.0f;

    assert(pred && target && err && sq_err && grad_step);
    assert(pyc_sub(pred, target, err) == 0);
    assert(pyc_mul(err, err, sq_err) == 0);
    assert(pyc_mean(sq_err, &mse) == 0);
    assert(pyc_scale(err, -0.2f, grad_step) == 0);

    printf("mse=%.4f, grad_step[0]=%.4f\n", mse, grad_step->data[0]);

    pyc_free(grad_step);
    pyc_free(sq_err);
    pyc_free(err);
    pyc_free(target);
    pyc_free(pred);
    return 0;
}
