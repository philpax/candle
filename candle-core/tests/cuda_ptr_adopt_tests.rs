//! Tests for `Tensor::from_cuda_ptr_unsafe`, the zero-copy entry point for
//! adopting an externally-managed CUDA device pointer.

#![cfg(feature = "cuda")]

use candle_core::{cuda::cudarc, DType, Device, Result, Tensor};

/// Allocate a buffer through cudarc, populate it with known bytes, hand the
/// raw device pointer to `Tensor::from_cuda_ptr_unsafe`, and verify that
/// reading back through Candle returns the original values.
#[test]
fn from_cuda_ptr_unsafe_roundtrip_f32() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let cuda_device = match &device {
        Device::Cuda(d) => d.clone(),
        _ => unreachable!(),
    };
    let stream = cuda_device.cuda_stream();

    // Allocate 64 f32s on device and seed them with [0, 1, ..., 63] / 16.
    let host_src: Vec<f32> = (0..64).map(|i| i as f32 / 16.0).collect();
    let device_slice = stream
        .clone_htod(host_src.as_slice())
        .map_err(|e| candle_core::Error::Msg(format!("cudarc upload failed: {e:?}")))?;

    // Extract the raw device pointer. `leak()` releases cudarc's ownership so
    // the buffer is NOT freed at the end of this scope; the caller (this
    // test) is now responsible for its lifetime.
    let raw_ptr = device_slice.leak();

    // SAFETY: `raw_ptr` was just returned from a cudarc allocation on
    // `cuda_device`'s CUcontext; it holds 64 contiguous f32s; we hold it
    // alive for the rest of this test and free it explicitly below.
    let tensor = unsafe { Tensor::from_cuda_ptr_unsafe(raw_ptr, (8, 8), DType::F32, &device)? };

    // Tensor inherited the shape & dtype.
    assert_eq!(tensor.shape().dims(), &[8, 8]);
    assert_eq!(tensor.dtype(), DType::F32);

    // Reading back via Candle should yield the original values.
    let host_dst: Vec<f32> = tensor.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(host_dst, host_src);

    // Compute on the tensor — verifies that the storage is fully usable
    // inside Candle's normal op dispatch (not just to_vec1).
    let summed = tensor.sum_all()?.to_scalar::<f32>()?;
    let expected_sum: f32 = host_src.iter().sum();
    assert!(
        (summed - expected_sum).abs() < 1e-3,
        "summed = {summed}, expected = {expected_sum}"
    );

    // Drop the tensor — must NOT free `raw_ptr` (borrowed semantics).
    drop(tensor);

    // Re-adopt the same pointer and verify the values are still intact
    // (i.e. the drop did not free the underlying allocation).
    // SAFETY: same allocation, still alive.
    let tensor2 = unsafe { Tensor::from_cuda_ptr_unsafe(raw_ptr, (64,), DType::F32, &device)? };
    let host_dst2: Vec<f32> = tensor2.to_vec1::<f32>()?;
    assert_eq!(host_dst2, host_src);
    drop(tensor2);

    // Final cleanup: hand the pointer back to cudarc as an owning slice and
    // let its Drop free it.
    // SAFETY: `raw_ptr` is the original allocation; we drop it exactly once.
    let owning: cudarc::driver::CudaSlice<f32> = unsafe { stream.upgrade_device_ptr(raw_ptr, 64) };
    drop(owning);

    Ok(())
}

/// Passing a non-CUDA device must error rather than panic or UB.
#[test]
fn from_cuda_ptr_unsafe_rejects_cpu_device() {
    let device = Device::Cpu;
    let result = unsafe { Tensor::from_cuda_ptr_unsafe(0, (1,), DType::F32, &device) };
    assert!(result.is_err(), "expected error for non-CUDA device");
}
