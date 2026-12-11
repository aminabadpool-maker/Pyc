use std::ffi::{c_float, c_int, c_size_t};
use std::ptr::NonNull;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PycError {
    NullPointer = -1,
    InvalidShape = -2,
    AllocFailed = -3,
    Unknown(i32),
}

impl PycError {
    pub fn from_code(code: c_int) -> Result<(), Self> {
        match code {
            0 => Ok(()),
            -1 => Err(Self::NullPointer),
            -2 => Err(Self::InvalidShape),
            -3 => Err(Self::AllocFailed),
            other => Err(Self::Unknown(other)),
        }
    }
}

#[repr(C)]
pub struct PycTensor {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn pyc_zeros(ndim: c_size_t, shape: *const c_size_t) -> *mut PycTensor;
    fn pyc_ones(ndim: c_size_t, shape: *const c_size_t) -> *mut PycTensor;
    fn pyc_reshape(t: *const PycTensor, ndim: c_size_t, new_shape: *const c_size_t) -> *mut PycTensor;
    fn pyc_transpose(t: *const PycTensor) -> *mut PycTensor;
    fn pyc_free(t: *mut PycTensor);

    fn pyc_add(a: *const PycTensor, b: *const PycTensor, out: *mut PycTensor) -> c_int;
    fn pyc_sub(a: *const PycTensor, b: *const PycTensor, out: *mut PycTensor) -> c_int;
    fn pyc_mul(a: *const PycTensor, b: *const PycTensor, out: *mut PycTensor) -> c_int;
    fn pyc_scale(t: *const PycTensor, alpha: c_float, out: *mut PycTensor) -> c_int;
    fn pyc_relu(t: *mut PycTensor);
    fn pyc_sigmoid(t: *const PycTensor, out: *mut PycTensor) -> c_int;
    fn pyc_tanh(t: *const PycTensor, out: *mut PycTensor) -> c_int;

    fn pyc_matmul(a: *const PycTensor, b: *const PycTensor, out: *mut PycTensor) -> c_int;
    fn pyc_dot(a: *const PycTensor, b: *const PycTensor, out: *mut f32) -> c_int;
    fn pyc_mse(pred: *const PycTensor, target: *const PycTensor, out: *mut f32) -> c_int;
    fn pyc_sum(t: *const PycTensor, out: *mut f32) -> c_int;
    fn pyc_mean(t: *const PycTensor, out: *mut f32) -> c_int;
}

pub struct Tensor {
    raw: NonNull<PycTensor>,
}

impl Tensor {
    pub fn zeros(shape: &[usize]) -> Result<Self, PycError> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(PycError::InvalidShape);
        }

        let ptr = unsafe {
            pyc_zeros(
                shape.len() as c_size_t,
                shape.as_ptr() as *const c_size_t,
            )
        };
        let non_null = NonNull::new(ptr).ok_or(PycError::AllocFailed)?;
        Ok(Self { raw: non_null })
    }

    pub fn ones(shape: &[usize]) -> Result<Self, PycError> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(PycError::InvalidShape);
        }

        let ptr = unsafe {
            pyc_ones(
                shape.len() as c_size_t,
                shape.as_ptr() as *const c_size_t,
            )
        };
        let non_null = NonNull::new(ptr).ok_or(PycError::AllocFailed)?;
        Ok(Self { raw: non_null })
    }

    pub fn reshape(&self, new_shape: &[usize]) -> Result<Self, PycError> {
        if new_shape.is_empty() || new_shape.contains(&0) {
            return Err(PycError::InvalidShape);
        }

        let ptr = unsafe {
            pyc_reshape(
                self.raw.as_ptr(),
                new_shape.len() as c_size_t,
                new_shape.as_ptr() as *const c_size_t,
            )
        };
        let non_null = NonNull::new(ptr).ok_or(PycError::AllocFailed)?;
        Ok(Self { raw: non_null })
    }

    pub fn transpose(&self) -> Result<Self, PycError> {
        let ptr = unsafe { pyc_transpose(self.raw.as_ptr()) };
        let non_null = NonNull::new(ptr).ok_or(PycError::AllocFailed)?;
        Ok(Self { raw: non_null })
    }

    pub fn add(&self, rhs: &Tensor, out: &mut Tensor) -> Result<(), PycError> {
        let code = unsafe { pyc_add(self.raw.as_ptr(), rhs.raw.as_ptr(), out.raw.as_ptr()) };
        PycError::from_code(code)
    }

    pub fn sub(&self, rhs: &Tensor, out: &mut Tensor) -> Result<(), PycError> {
        let code = unsafe { pyc_sub(self.raw.as_ptr(), rhs.raw.as_ptr(), out.raw.as_ptr()) };
        PycError::from_code(code)
    }

    pub fn mul(&self, rhs: &Tensor, out: &mut Tensor) -> Result<(), PycError> {
        let code = unsafe { pyc_mul(self.raw.as_ptr(), rhs.raw.as_ptr(), out.raw.as_ptr()) };
        PycError::from_code(code)
    }

    pub fn scale(&self, alpha: f32, out: &mut Tensor) -> Result<(), PycError> {
        let code = unsafe { pyc_scale(self.raw.as_ptr(), alpha as c_float, out.raw.as_ptr()) };
        PycError::from_code(code)
    }

    pub fn relu_inplace(&mut self) {
        unsafe {
            pyc_relu(self.raw.as_ptr());
        }

    pub fn sigmoid(&self, out: &mut Tensor) -> Result<(), PycError> {
        let code = unsafe { pyc_sigmoid(self.raw.as_ptr(), out.raw.as_ptr()) };
        PycError::from_code(code)
    }

    pub fn tanh(&self, out: &mut Tensor) -> Result<(), PycError> {
        let code = unsafe { pyc_tanh(self.raw.as_ptr(), out.raw.as_ptr()) };
        PycError::from_code(code)
    }
    }

    pub fn matmul(&self, rhs: &Tensor, out: &mut Tensor) -> Result<(), PycError> {
        let code = unsafe { pyc_matmul(self.raw.as_ptr(), rhs.raw.as_ptr(), out.raw.as_ptr()) };
        PycError::from_code(code)
    }

    pub fn dot(&self, rhs: &Tensor) -> Result<f32, PycError> {
        let mut result: f32 = 0.0;
        let code = unsafe { pyc_dot(self.raw.as_ptr(), rhs.raw.as_ptr(), &mut result) };
        PycError::from_code(code)?;
        Ok(result)
    }

    pub fn mse(&self, target: &Tensor) -> Result<f32, PycError> {
        let mut loss: f32 = 0.0;
        let code = unsafe { pyc_mse(self.raw.as_ptr(), target.raw.as_ptr(), &mut loss) };
        PycError::from_code(code)?;
        Ok(loss)
    }

    pub fn sum(&self) -> Result<f32, PycError> {
        let mut total: f32 = 0.0;
        let code = unsafe { pyc_sum(self.raw.as_ptr(), &mut total) };
        PycError::from_code(code)?;
        Ok(total)
    }

    pub fn mean(&self) -> Result<f32, PycError> {
        let mut avg: f32 = 0.0;
        let code = unsafe { pyc_mean(self.raw.as_ptr(), &mut avg) };
        PycError::from_code(code)?;
        Ok(avg)
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        unsafe {
            pyc_free(self.raw.as_ptr());
        }
    }
}

pub struct StepRunner {
    pub hidden: Tensor,
    pub activated: Tensor,
    pub output: Tensor,
}

impl StepRunner {
    pub fn new(hidden_shape: &[usize], out_shape: &[usize]) -> Result<Self, PycError> {
        let hidden = Tensor::zeros(hidden_shape)?;
        let activated = Tensor::zeros(hidden_shape)?;
        let output = Tensor::zeros(out_shape)?;
        Ok(Self {
            hidden,
            activated,
            output,
        })
    }

    pub fn linear_tanh_step(
        &mut self,
        input: &Tensor,
        weight_h: &Tensor,
        bias_h: &Tensor,
        weight_o: &Tensor,
    ) -> Result<&Tensor, PycError> {
        input.matmul(weight_h, &mut self.hidden)?;
        self.hidden.add(bias_h, &mut self.hidden)?;
        self.hidden.tanh(&mut self.activated)?;
        self.activated.matmul(weight_o, &mut self.output)?;
        Ok(&self.output)
    }

    pub fn run_steps(
        &mut self,
        steps: usize,
        input: &Tensor,
        weight_h: &Tensor,
        bias_h: &Tensor,
        weight_o: &Tensor,
    ) -> Result<f32, PycError> {
        let mut last_sum = 0.0f32;
        for _ in 0..steps {
            let out = self.linear_tanh_step(input, weight_h, bias_h, weight_o)?;
            last_sum = out.sum()?;
        }
        Ok(last_sum)
    }
}

pub struct TinyNet {
    pub wh: Tensor,
    pub bh: Tensor,
    pub wo: Tensor,
    pub target: Tensor,
    runner: StepRunner,
}

impl TinyNet {
    pub fn init(
        batch: usize,
        in_dim: usize,
        hid_dim: usize,
        out_dim: usize,
        w_val: f32,
        b_val: f32,
        wo_val: f32,
        target_val: f32,
    ) -> Result<Self, PycError> {
        let mut wh = Tensor::ones(&[in_dim, hid_dim])?;
        let mut bh = Tensor::zeros(&[batch, hid_dim])?;
        let mut wo = Tensor::ones(&[hid_dim, out_dim])?;
        let mut target = Tensor::zeros(&[batch, out_dim])?;

        let scale_wh = Tensor::ones(&[in_dim, hid_dim])?;
        scale_wh.scale(w_val, &mut wh)?;

        let ones_bh = Tensor::ones(&[batch, hid_dim])?;
        ones_bh.scale(b_val, &mut bh)?;

        let ones_wo = Tensor::ones(&[hid_dim, out_dim])?;
        ones_wo.scale(wo_val, &mut wo)?;

        let ones_tgt = Tensor::ones(&[batch, out_dim])?;
        ones_tgt.scale(target_val, &mut target)?;

        let runner = StepRunner::new(&[batch, hid_dim], &[batch, out_dim])?;

        Ok(Self {
            wh,
            bh,
            wo,
            target,
            runner,
        })
    }

    pub fn forward(&mut self, input: &Tensor) -> Result<&Tensor, PycError> {
        self.runner
            .linear_tanh_step(input, &self.wh, &self.bh, &self.wo)
    }

    pub fn train_steps(&mut self, input: &Tensor, steps: usize) -> Result<(f32, f32), PycError> {
        let mut last_sum = 0.0f32;
        let mut last_mse = 0.0f32;
        for _ in 0..steps {
            let out = self.forward(input)?;
            last_sum = out.sum()?;
            last_mse = out.mse(&self.target)?;
        }
        Ok((last_sum, last_mse))
    }
}

impl TinyNet {
    pub fn preset_16_64_64_16() -> Result<Self, PycError> {
        Self::init(16, 64, 64, 16, 0.02, 0.001, 0.03, 0.5)
    }

    pub fn run_preset_sim(&mut self, steps: usize) -> Result<(f32, f32, f32), PycError> {
        let mut input = Tensor::zeros(&[16, 64])?;
        let ones_in = Tensor::ones(&[16, 64])?;
        ones_in.scale(0.05, &mut input)?;

        let mut last_sum = 0.0f32;
        let mut last_mean = 0.0f32;
        let mut last_mse = 0.0f32;

        for _ in 0..steps {
            let out = self.forward(&input)?;
            last_sum = out.sum()?;
            last_mean = out.mean()?;
            last_mse = out.mse(&self.target)?;
        }

        Ok((last_sum, last_mean, last_mse))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_ops_and_shape_mismatch_error() {
        let a = Tensor::ones(&[2, 2]).expect("ones 2x2 should succeed");
        let mut b = Tensor::zeros(&[2, 2]).expect("zeros 2x2 should succeed");
        a.scale(3.0, &mut b).expect("scale should succeed");

        let mut sum_t = Tensor::zeros(&[2, 2]).expect("sum tensor should succeed");
        a.add(&b, &mut sum_t).expect("add should succeed");
        assert!((sum_t.mean().expect("mean") - 4.0).abs() < 1e-5);

        let wrong_shape = Tensor::zeros(&[3, 2]).expect("3x2 tensor");
        assert!(a.add(&wrong_shape, &mut sum_t).is_err());
    }

    #[test]
    fn step_runner_and_tinynet_preset() {
        let input = Tensor::ones(&[16, 64]).expect("input");
        let wh = Tensor::ones(&[64, 64]).expect("wh");
        let bh = Tensor::zeros(&[16, 64]).expect("bh");
        let wo = Tensor::ones(&[64, 16]).expect("wo");

        let mut runner = StepRunner::new(&[16, 64], &[16, 16]).expect("runner");
        let last_sum = runner.run_steps(5, &input, &wh, &bh, &wo).expect("run_steps");
        assert!(last_sum.is_finite());

        let mut net = TinyNet::preset_16_64_64_16().expect("preset");
        let (s, m, mse) = net.run_preset_sim(5).expect("preset sim");
        assert!(s.is_finite() && m.is_finite() && mse.is_finite());
    }
}

#[cfg(test)]
mod dim_mismatch_matmul_and_mse_extra_tests {
    use super::*;

    #[test]
    fn matmul_rejects_inner_dim_mismatch() {
        let err = check_matmul_dims(2, 3, 4, 2).unwrap_err();
        assert!(!err.is_empty());
    }

    #[test]
    fn matmul_rejects_zero_rows_or_cols() {
        assert!(check_matmul_dims(0, 3, 3, 2).is_err());
        assert!(check_matmul_dims(2, 0, 0, 2).is_err());
        assert!(check_matmul_dims(2, 3, 3, 0).is_err());
    }

    #[test]
    fn matmul_accepts_compatible_dims() {
        assert_eq!(check_matmul_dims(2, 3, 3, 4).unwrap(), (2, 4));
    }

    #[test]
    fn mse_rejects_length_mismatch() {
        let err = check_mse_dims(4, 3).unwrap_err();
        assert!(!err.is_empty());
    }

    #[test]
    fn mse_rejects_zero_length() {
        assert!(check_mse_dims(0, 0).is_err());
        assert!(check_mse_dims(3, 0).is_err());
        assert!(check_mse_dims(0, 3).is_err());
    }

    #[test]
    fn mse_accepts_matching_lengths() {
        assert_eq!(check_mse_dims(5, 5).unwrap(), 5);
    }
}
