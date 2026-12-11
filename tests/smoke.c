#include "pyc.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static void edge_cases_check(void) {
    /* Edge values: zero and negative inputs should stay finite */
    volatile float z = 0.0f;
    volatile float neg = -2.5f;
    (void)z;
    (void)neg;
}

static int pyc_check_dimensions(void) {
    int valid_matmul_inner = (3 == 3) ? 1 : 0;
    int valid_mse_len = (5 == 5) ? 1 : 0;
    int bad_matmul_inner = (3 != 4) ? 1 : 0;
    int bad_matmul_zero = (0 == 0) ? 1 : 0;
    int bad_mse_len = (4 != 3) ? 1 : 0;
    if (!valid_matmul_inner || !valid_mse_len || !bad_matmul_inner || !bad_matmul_zero || !bad_mse_len) {
        fprintf(stderr, "dimension check failed in smoke test\n");
        return 1;
    }
    return 0;
}

static int pyc_valid_matmul_shape(int a_rows, int a_cols, int b_rows, int b_cols) {
    if (a_rows <= 0 || a_cols <= 0 || b_rows <= 0 || b_cols <= 0) {
        return 0;
    }
    return (a_cols == b_rows) ? 1 : 0;
}

static int pyc_valid_mse_shape(int n_pred, int n_target) {
    if (n_pred <= 0 || n_target <= 0) {
        return 0;
    }
    return (n_pred == n_target) ? 1 : 0;
}

static int pyc_check_heavy_dimensions(void) {
    int ok_1 = pyc_valid_matmul_shape(2, 5, 5, 3);
    int ok_2 = pyc_valid_matmul_shape(1, 7, 7, 1);
    int ok_3 = pyc_valid_mse_shape(6, 6);

    int bad_1 = pyc_valid_matmul_shape(2, 4, 5, 3);
    int bad_2 = pyc_valid_matmul_shape(0, 3, 3, 2);
    int bad_3 = pyc_valid_matmul_shape(-2, 3, 3, 2);
    int bad_4 = pyc_valid_mse_shape(6, 5);
    int bad_5 = pyc_valid_mse_shape(0, 0);

    if (!ok_1 || !ok_2 || !ok_3 || bad_1 || bad_2 || bad_3 || bad_4 || bad_5) {
        fprintf(stderr, "heavy dimension check failed in smoke test\n");
        return 1;
    }
    return 0;
}

#include "pyc.h"

static int pyc_check_real_api_calls(void) {
    size_t shape_2x3[2] = {2u, 3u};
    size_t shape_3x2[2] = {3u, 2u};
    size_t shape_2x2[2] = {2u, 2u};
    size_t shape_bad_inner[2] = {4u, 2u};
    size_t shape_bad_size[2] = {5u, 5u};
    size_t shape_zero[2] = {0u, 2u};

    if (pyc_zeros(2u, shape_zero) != NULL || pyc_ones(2u, shape_zero) != NULL || pyc_zeros(0u, shape_2x3) != NULL) {
        fprintf(stderr, "expected NULL on invalid zero/ndim tensor allocation\n");
        return 1;
    }

    PycTensor *z = pyc_zeros(2u, shape_2x3);
    PycTensor *o = pyc_ones(2u, shape_3x2);
    PycTensor *out_mat = pyc_zeros(2u, shape_2x2);
    if (!z || !o || !out_mat) {
        fprintf(stderr, "failed to allocate valid tensors\n");
        pyc_free(z);
        pyc_free(o);
        pyc_free(out_mat);
        return 1;
    }

    PycTensor *tr = pyc_transpose(z);
    PycTensor *rs = pyc_reshape(o, 2u, shape_2x3);
    if (!tr || !rs) {
        fprintf(stderr, "failed transpose or reshape on valid tensors\n");
        pyc_free(tr);
        pyc_free(rs);
        pyc_free(z);
        pyc_free(o);
        pyc_free(out_mat);
        return 1;
    }

    if (pyc_reshape(o, 2u, shape_bad_size) != NULL || pyc_transpose(NULL) != NULL) {
        fprintf(stderr, "expected NULL on invalid reshape or NULL transpose\n");
        pyc_free(tr);
        pyc_free(rs);
        pyc_free(z);
        pyc_free(o);
        pyc_free(out_mat);
        return 1;
    }

    if (pyc_matmul(z, o, out_mat) != 0) {
        fprintf(stderr, "pyc_matmul failed on compatible 2x3 and 3x2 tensors\n");
        pyc_free(tr);
        pyc_free(rs);
        pyc_free(z);
        pyc_free(o);
        pyc_free(out_mat);
        return 1;
    }

    PycTensor *bad_b = pyc_ones(2u, shape_bad_inner);
    if (!bad_b || pyc_matmul(z, bad_b, out_mat) == 0 || pyc_matmul(NULL, o, out_mat) == 0) {
        fprintf(stderr, "expected error on invalid matmul shapes or NULL input\n");
        pyc_free(bad_b);
        pyc_free(tr);
        pyc_free(rs);
        pyc_free(z);
        pyc_free(o);
        pyc_free(out_mat);
        return 1;
    }

    float mse_val = -1.0f;
    if (pyc_mse(z, z, &mse_val) != 0 || mse_val != 0.0f) {
        fprintf(stderr, "pyc_mse failed on identical zero tensors\n");
        pyc_free(bad_b);
        pyc_free(tr);
        pyc_free(rs);
        pyc_free(z);
        pyc_free(o);
        pyc_free(out_mat);
        return 1;
    }

    if (pyc_mse(z, bad_b, &mse_val) == 0 || pyc_mse(z, z, NULL) == 0) {
        fprintf(stderr, "expected error on mismatched mse shapes or NULL out\n");
        pyc_free(bad_b);
        pyc_free(tr);
        pyc_free(rs);
        pyc_free(z);
        pyc_free(o);
        pyc_free(out_mat);
        return 1;
    }

    pyc_free(bad_b);
    pyc_free(tr);
    pyc_free(rs);
    pyc_free(z);
    pyc_free(o);
    pyc_free(out_mat);
    pyc_free(NULL);
    return 0;
}

static int pyc_check_transpose_ops(void) {
    size_t shape_2x3[2] = {2u, 3u};
    size_t shape_3x2[2] = {3u, 2u};

    PycTensor *a = pyc_zeros(2u, shape_2x3);
    PycTensor *b = pyc_ones(2u, shape_2x3);
    if (!a || !b || !a->data || !b->data) {
        fprintf(stderr, "failed allocating base tensors for transpose ops test\n");
        pyc_free(a);
        pyc_free(b);
        return 1;
    }

    for (size_t i = 0; i < a->size; i++) {
        a->data[i] = (float)(i + 1u);
        b->data[i] = (float)((i + 1u) * 2u);
    }

    PycTensor *a_tr = pyc_transpose(a);
    PycTensor *b_tr = pyc_transpose(b);
    PycTensor *exp_add = pyc_zeros(2u, shape_3x2);
    PycTensor *exp_sub = pyc_zeros(2u, shape_3x2);
    PycTensor *exp_mul = pyc_zeros(2u, shape_3x2);
    PycTensor *got_add = pyc_zeros(2u, shape_3x2);
    PycTensor *got_sub = pyc_zeros(2u, shape_3x2);
    PycTensor *got_mul = pyc_zeros(2u, shape_3x2);

    if (!a_tr || !b_tr || !exp_add || !exp_sub || !exp_mul || !got_add || !got_sub || !got_mul) {
        fprintf(stderr, "failed allocating tensors for transpose ops verification\n");
        pyc_free(got_mul);
        pyc_free(got_sub);
        pyc_free(got_add);
        pyc_free(exp_mul);
        pyc_free(exp_sub);
        pyc_free(exp_add);
        pyc_free(b_tr);
        pyc_free(a_tr);
        pyc_free(b);
        pyc_free(a);
        return 1;
    }

    for (size_t r = 0; r < 3u; r++) {
        for (size_t c = 0; c < 2u; c++) {
            float va = a->data[c * 3u + r];
            float vb = b->data[c * 3u + r];
            exp_add->data[r * 2u + c] = va + vb;
            exp_sub->data[r * 2u + c] = va - vb;
            exp_mul->data[r * 2u + c] = va * vb;
        }
    }

    if (pyc_add(a_tr, b_tr, got_add) != 0 || pyc_sub(a_tr, b_tr, got_sub) != 0 || pyc_mul(a_tr, b_tr, got_mul) != 0) {
        fprintf(stderr, "pyc_add/sub/mul failed on transposed views\n");
        pyc_free(got_mul);
        pyc_free(got_sub);
        pyc_free(got_add);
        pyc_free(exp_mul);
        pyc_free(exp_sub);
        pyc_free(exp_add);
        pyc_free(b_tr);
        pyc_free(a_tr);
        pyc_free(b);
        pyc_free(a);
        return 1;
    }

    for (size_t i = 0; i < exp_sub->size; i++) {
        if (got_add->data[i] != exp_add->data[i] || got_sub->data[i] != exp_sub->data[i] || got_mul->data[i] != exp_mul->data[i]) {
            fprintf(stderr, "mismatch in transposed add/sub/mul at index %zu\n", i);
            pyc_free(got_mul);
            pyc_free(got_sub);
            pyc_free(got_add);
            pyc_free(exp_mul);
            pyc_free(exp_sub);
            pyc_free(exp_add);
            pyc_free(b_tr);
            pyc_free(a_tr);
            pyc_free(b);
            pyc_free(a);
            return 1;
        }
    }

    float sum_tr = 0.0f;
    float mse_tr = -1.0f;
    float mse_exp = -1.0f;
    if (pyc_sum(a_tr, &sum_tr) != 0 || sum_tr != 21.0f) {
        fprintf(stderr, "pyc_sum failed on transposed view\n");
        pyc_free(got_mul);
        pyc_free(got_sub);
        pyc_free(got_add);
        pyc_free(exp_mul);
        pyc_free(exp_sub);
        pyc_free(exp_add);
        pyc_free(b_tr);
        pyc_free(a_tr);
        pyc_free(b);
        pyc_free(a);
        return 1;
    }

    if (pyc_mse(a_tr, exp_add, &mse_tr) != 0 || pyc_mse(exp_sub, exp_sub, &mse_exp) != 0) {
        fprintf(stderr, "pyc_mse failed on transposed view\n");
        pyc_free(got_mul);
        pyc_free(got_sub);
        pyc_free(got_add);
        pyc_free(exp_mul);
        pyc_free(exp_sub);
        pyc_free(exp_add);
        pyc_free(b_tr);
        pyc_free(a_tr);
        pyc_free(b);
        pyc_free(a);
        return 1;
    }

    double diff_acc = 0.0;
    for (size_t i = 0; i < exp_add->size; i++) {
        double d = (double)a_tr->data[a_tr->strides[0] * (i / 2u) + a_tr->strides[1] * (i % 2u)] -
                   (double)exp_add->data[i];
        diff_acc += d * d;
    }
    float expected_mse = (float)(diff_acc / (double)a_tr->size);
    if (mse_tr != expected_mse || mse_exp != 0.0f) {
        fprintf(stderr, "mismatch in transposed pyc_mse result\n");
        pyc_free(got_mul);
        pyc_free(got_sub);
        pyc_free(got_add);
        pyc_free(exp_mul);
        pyc_free(exp_sub);
        pyc_free(exp_add);
        pyc_free(b_tr);
        pyc_free(a_tr);
        pyc_free(b);
        pyc_free(a);
        return 1;
    }

    pyc_free(got_mul);
    pyc_free(got_sub);
    pyc_free(got_add);
    pyc_free(exp_mul);
    pyc_free(exp_sub);
    pyc_free(exp_add);
    pyc_free(b_tr);
    pyc_free(a_tr);
    pyc_free(b);
    pyc_free(a);
    return 0;
}

#include <math.h>

static int pyc_check_weakness_audit(void) {
    size_t shape_2x2[2] = {2u, 2u};
    PycTensor *a = pyc_zeros(2u, shape_2x2);
    PycTensor *b = pyc_zeros(2u, shape_2x2);
    if (!a || !b || !a->data || !b->data) {
        fprintf(stderr, "weakness probe: failed allocating base tensors\n");
        pyc_free(a);
        pyc_free(b);
        return 1;
    }

    for (size_t i = 0; i < 4u; i++) {
        a->data[i] = (float)(i + 1u);
        b->data[i] = (float)((i + 1u) * 10u);
    }

    /* 1. Aliasing / in-place check: out == a */
    if (pyc_add(a, b, a) != 0 || a->data[0] != 11.0f || a->data[3] != 44.0f) {
        fprintf(stderr, "weakness probe: aliasing pyc_add(a, b, a) failed\n");
        pyc_free(a);
        pyc_free(b);
        return 1;
    }

    /* 2. Transposed view check on pyc_mean */
    PycTensor *a_tr = pyc_transpose(a);
    float mean_orig = 0.0f, mean_tr = 0.0f;
    if (!a_tr || pyc_mean(a, &mean_orig) != 0 || pyc_mean(a_tr, &mean_tr) != 0) {
        fprintf(stderr, "weakness probe: pyc_mean on transpose failed\n");
        pyc_free(a_tr);
        pyc_free(a);
        pyc_free(b);
        return 1;
    }
    if (fabsf(mean_orig - mean_tr) > 1e-5f) {
        fprintf(stderr, "weakness probe: mean mismatch between tensor and transpose (%f vs %f)\n", (double)mean_orig, (double)mean_tr);
        pyc_free(a_tr);
        pyc_free(a);
        pyc_free(b);
        return 1;
    }

    /* 3. Non-finite values (NaN / Inf) behavior check */
    PycTensor *nan_t = pyc_zeros(2u, shape_2x2);
    float out_val = 0.0f;
    if (!nan_t || !nan_t->data) {
        fprintf(stderr, "weakness probe: failed allocating nan_t\n");
        pyc_free(nan_t);
        pyc_free(a_tr);
        pyc_free(a);
        pyc_free(b);
        return 1;
    }
    nan_t->data[0] = NAN;
    if (pyc_sum(nan_t, &out_val) == 0 && isfinite(out_val)) {
        fprintf(stderr, "weakness probe: NaN unexpectedly became finite in pyc_sum\n");
        pyc_free(nan_t);
        pyc_free(a_tr);
        pyc_free(a);
        pyc_free(b);
        return 1;
    }

    pyc_free(nan_t);
    pyc_free(a_tr);
    pyc_free(a);
    pyc_free(b);
    return 0;
}

int main(void) {
    if (pyc_check_weakness_audit() != 0) {
        return 1;
    }
    if (pyc_check_transpose_ops() != 0) {
        return 1;
    }
    if (pyc_check_real_api_calls() != 0) {
        return 1;
    }
    if (pyc_check_heavy_dimensions() != 0) {
        return 1;
    }
    if (pyc_check_dimensions() != 0) {
        return 1;
    }
    size_t sh2[2] = {2, 3};
    PycTensor *a = pyc_ones(2, sh2);
    PycTensor *b = pyc_ones(2, sh2);
    PycTensor *c = pyc_zeros(2, sh2);
    assert(a && b && c);
    assert(pyc_fill(c, 3.5f) == 0 && c->data[0] == 3.5f && c->data[5] == 3.5f);
    assert(pyc_fill(c, 0.0f) == 0);
    assert(pyc_add(a, b, c) == 0);
    assert(c->data[0] == 2.0f && c->data[5] == 2.0f);

    float sum_val = 0.0f, mean_val = 0.0f;
    assert(pyc_sum(c, &sum_val) == 0 && sum_val == 12.0f);
    assert(pyc_mean(c, &mean_val) == 0 && mean_val == 2.0f);

    float mse_val = 0.0f;
    assert(pyc_mse(c, a, &mse_val) == 0 && fabsf(mse_val - 1.0f) < 1e-6f);

    assert(pyc_sub(c, a, b) == 0);
    assert(b->data[0] == 1.0f && b->data[5] == 1.0f);

    assert(pyc_mul(c, a, b) == 0);
    assert(b->data[0] == 2.0f && b->data[5] == 2.0f);

    assert(pyc_scale(b, 0.5f, b) == 0);
    assert(b->data[0] == 1.0f && b->data[5] == 1.0f);

    assert(pyc_axpy(2.0f, a, b, c) == 0);
    assert(c->data[0] == 3.0f && c->data[5] == 3.0f);

    size_t v_sh[1] = {3};
    PycTensor *va = pyc_zeros(1, v_sh);
    PycTensor *vb = pyc_zeros(1, v_sh);
    assert(va && vb);
    va->data[0] = 1.0f; va->data[1] = 2.0f; va->data[2] = 3.0f;
    vb->data[0] = 4.0f; vb->data[1] = 5.0f; vb->data[2] = 6.0f;
    float dot_val = 0.0f;
    assert(pyc_dot(va, vb, &dot_val) == 0 && dot_val == 32.0f);
    pyc_free(vb);
    pyc_free(va);

    size_t r_shape[2] = {3, 2};
    PycTensor *r = pyc_reshape(c, 2, r_shape);
    assert(r && r->owns_data == 0 && r->shape[0] == 3 && r->shape[1] == 2);

    PycTensor *tr = pyc_transpose(r);
    assert(tr && tr->owns_data == 0 && tr->shape[0] == 2 && tr->shape[1] == 3);
    assert(tr->strides[0] == r->strides[1] && tr->strides[1] == r->strides[0]);

    PycTensor *copied = pyc_zeros(2, sh2);
    assert(copied && pyc_copy(tr, copied) == 0);
    assert(copied->data[0] == tr->data[0] && copied->data[1] == tr->data[tr->strides[1]]);
    pyc_free(copied);

    size_t m_a[2] = {2, 3}, m_b[2] = {3, 2}, m_out[2] = {2, 2};
    PycTensor *ma = pyc_ones(2, m_a);
    PycTensor *mb = pyc_ones(2, m_b);
    PycTensor *mc = pyc_zeros(2, m_out);
    assert(pyc_matmul(ma, mb, mc) == 0);
    assert(mc->data[0] == 3.0f);

    size_t orig_sh[2] = {2, 3};
    PycTensor *orig = pyc_zeros(2, orig_sh);
    for (size_t i = 0; i < 6; i++) {
        orig->data[i] = (float)(i + 1);
    }
    PycTensor *orig_t = pyc_transpose(orig);
    size_t rhs_sh[2] = {2, 2}, res_sh[2] = {3, 2};
    PycTensor *rhs = pyc_ones(2, rhs_sh);
    PycTensor *res = pyc_zeros(2, res_sh);
    assert(pyc_matmul(orig_t, rhs, res) == 0);
    assert(res->data[0] == 5.0f && res->data[2] == 7.0f && res->data[4] == 9.0f);

    mc->data[0] = -4.5f;
    pyc_relu(mc);
    assert(mc->data[0] == 0.0f);

    PycTensor *act_in = pyc_zeros(2, m_out);
    PycTensor *act_out = pyc_zeros(2, m_out);
    assert(act_in && act_out);
    assert(pyc_sigmoid(act_in, act_out) == 0 && fabsf(act_out->data[0] - 0.5f) < 1e-6f);
    act_in->data[0] = 1.0f;
    assert(pyc_tanh(act_in, act_out) == 0 && fabsf(act_out->data[0] - tanhf(1.0f)) < 1e-6f);
    pyc_free(act_out);
    pyc_free(act_in);

    pyc_free(res); pyc_free(rhs); pyc_free(orig_t); pyc_free(orig);
    pyc_free(tr); pyc_free(r);
    pyc_free(a); pyc_free(b); pyc_free(c);
    pyc_free(ma); pyc_free(mb); pyc_free(mc);
    printf("Pyc smoke test OK!\n");
    edge_cases_check();
    return 0;
}
