#include "pyc.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    size_t x_sh[2] = {2, 2}, w_sh[2] = {2, 2};
    PycTensor *x = pyc_ones(2, x_sh);
    PycTensor *w = pyc_ones(2, w_sh);
    PycTensor *target = pyc_zeros(2, x_sh);
    PycTensor *pred = pyc_zeros(2, x_sh);
    PycTensor *err = pyc_zeros(2, x_sh);
    PycTensor *w_next = pyc_zeros(2, w_sh);

    assert(x && w && target && pred && err && w_next);
    assert(pyc_fill(target, 1.0f) == 0);
    assert(pyc_matmul(x, w, pred) == 0);
    assert(pyc_sub(pred, target, err) == 0);
    assert(pyc_axpy(-0.1f, err, w, w_next) == 0);

    printf("pred[0]=%.2f, err[0]=%.2f, w_next[0]=%.2f\n", pred->data[0], err->data[0], w_next->data[0]);

    pyc_free(w_next);
    pyc_free(err);
    pyc_free(pred);
    pyc_free(target);
    pyc_free(w);
    pyc_free(x);
    return 0;
}
