#include "pyc.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    size_t x_sh[2] = {2, 3};
    size_t w_sh[2] = {3, 2};
    size_t h_sh[2] = {2, 2};

    PycTensor *x = pyc_ones(2, x_sh);
    PycTensor *w = pyc_ones(2, w_sh);
    PycTensor *h = pyc_zeros(2, h_sh);
    PycTensor *target = pyc_ones(2, h_sh);
    PycTensor *diff = pyc_zeros(2, h_sh);
    PycTensor *step = pyc_zeros(2, h_sh);

    assert(x && w && h && target && diff && step);
    assert(pyc_matmul(x, w, h) == 0);
    pyc_relu(h);
    assert(pyc_sub(h, target, diff) == 0);
    assert(pyc_scale(diff, 0.1f, step) == 0);

    printf("h[0]=%.2f, diff[0]=%.2f, step[0]=%.2f\n", h->data[0], diff->data[0], step->data[0]);

    pyc_free(step);
    pyc_free(diff);
    pyc_free(target);
    pyc_free(h);
    pyc_free(w);
    pyc_free(x);
    return 0;
}
