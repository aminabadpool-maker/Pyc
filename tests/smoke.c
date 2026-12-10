#include "pyc.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    size_t sh2[2] = {2, 3};
    PycTensor *a = pyc_ones(2, sh2);
    PycTensor *b = pyc_ones(2, sh2);
    PycTensor *c = pyc_zeros(2, sh2);
    assert(a && b && c);
    assert(pyc_add(a, b, c) == 0);
    assert(c->data[0] == 2.0f && c->data[5] == 2.0f);

    size_t r_shape[2] = {3, 2};
    PycTensor *r = pyc_reshape(c, 2, r_shape);
    assert(r && r->owns_data == 0 && r->shape[0] == 3 && r->shape[1] == 2);

    PycTensor *tr = pyc_transpose(r);
    assert(tr && tr->owns_data == 0 && tr->shape[0] == 2 && tr->shape[1] == 3);
    assert(tr->strides[0] == r->strides[1] && tr->strides[1] == r->strides[0]);

    size_t m_a[2] = {2, 3}, m_b[2] = {3, 2}, m_out[2] = {2, 2};
    PycTensor *ma = pyc_ones(2, m_a);
    PycTensor *mb = pyc_ones(2, m_b);
    PycTensor *mc = pyc_zeros(2, m_out);
    assert(pyc_matmul(ma, mb, mc) == 0);
    assert(mc->data[0] == 3.0f);

    mc->data[0] = -4.5f;
    pyc_relu(mc);
    assert(mc->data[0] == 0.0f);

    pyc_free(tr); pyc_free(r);
    pyc_free(a); pyc_free(b); pyc_free(c);
    pyc_free(ma); pyc_free(mb); pyc_free(mc);
    printf("Pyc smoke test OK!\n");
    return 0;
}
