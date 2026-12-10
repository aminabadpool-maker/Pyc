#include "pyc.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    size_t x_sh[2] = {2, 3};
    size_t w1_sh[2] = {3, 2};
    size_t h_sh[2] = {2, 2};
    size_t w2_sh[2] = {2, 2};

    PycTensor *x = pyc_ones(2, x_sh);
    PycTensor *w1 = pyc_ones(2, w1_sh);
    PycTensor *z1 = pyc_zeros(2, h_sh);
    PycTensor *h1 = pyc_zeros(2, h_sh);
    PycTensor *w2 = pyc_ones(2, w2_sh);
    PycTensor *z2 = pyc_zeros(2, h_sh);
    PycTensor *pred = pyc_zeros(2, h_sh);
    PycTensor *target = pyc_zeros(2, h_sh);
    assert(x && w1 && z1 && h1 && w2 && z2 && pred && target);

    assert(pyc_fill(w1, 0.25f) == 0);
    assert(pyc_fill(w2, 0.5f) == 0);
    assert(pyc_fill(target, 0.6f) == 0);

    assert(pyc_matmul(x, w1, z1) == 0);
    assert(pyc_tanh(z1, h1) == 0);
    assert(pyc_matmul(h1, w2, z2) == 0);
    assert(pyc_sigmoid(z2, pred) == 0);

    float loss = 0.0f;
    assert(pyc_mse(pred, target, &loss) == 0);
    printf("mlp_step: h1[0]=%.4f, pred[0]=%.4f, mse=%.6f\\n", h1->data[0], pred->data[0], loss);

    pyc_free(target); pyc_free(pred); pyc_free(z2); pyc_free(w2);
    pyc_free(h1); pyc_free(z1); pyc_free(w1); pyc_free(x);
    return 0;
}
