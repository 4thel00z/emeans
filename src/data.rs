use burn_tensor::{Device, Int, Tensor, TensorData};

use crate::error::EmeansError;

/// Build an n x d tensor from a host buffer with one host-to-device copy.
pub fn tensor_from_slice(
    values: &[f32],
    d: usize,
    device: &Device,
) -> Result<Tensor<2>, EmeansError> {
    if d == 0 || values.len() % d != 0 {
        return Err(EmeansError::RaggedBuffer {
            len: values.len(),
            d,
        });
    }
    let n = values.len() / d;
    Ok(Tensor::from_data(
        TensorData::new(values.to_vec(), [n, d]),
        device,
    ))
}

pub fn int_tensor(values: Vec<i64>, device: &Device) -> Tensor<1, Int> {
    let len = values.len();
    Tensor::from_data(TensorData::new(values, [len]), device)
}

/// Read a float tensor of any rank back to the host as a flat vector.
pub fn read_floats<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>, EmeansError> {
    let data = tensor
        .try_into_data_as::<f32>()
        .map_err(|error| EmeansError::Device(error.to_string()))?;
    data.try_to_vec::<f32>()
        .map_err(|error| EmeansError::Device(format!("{error:?}")))
}

/// Read an integer tensor back to the host as a flat vector.
pub fn read_ints<const D: usize>(tensor: Tensor<D, Int>) -> Result<Vec<i64>, EmeansError> {
    let data = tensor
        .try_into_data_as::<i64>()
        .map_err(|error| EmeansError::Device(error.to_string()))?;
    data.try_to_vec::<i64>()
        .map_err(|error| EmeansError::Device(format!("{error:?}")))
}
