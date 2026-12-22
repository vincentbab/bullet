//! FP16 weights for sparse matmuls (`SpMM`) that gather far more than their weights hold.
//!
//! The feature transformer forward gathers, for every position, `nnz` rows of its weights: with a
//! batch of 16384 that is gigabytes per step out of a few megabytes of weights, so the kernel is
//! bound by L1/L2 bandwidth. A prep kernel rounds the weights to FP16 just before the main kernel,
//! which gathers the copy, halving those bytes, and sums in FP32. The weights themselves, their
//! gradients and the optimiser stay FP32: only the forward sum sees weights rounded to FP16
//! (relative error 2^-11), below the 1/255 steps of a quantised network. `BULLET_F16_SPMM=0`
//! turns it off.

use std::fmt::Write;

use bullet_compiler::{
    ir::{IRError, NodeId},
    tensor::{DType, TType},
};

use crate::{
    kernel::KernelSrc,
    pointwise::operations::PointwiseOp,
    runtime::{DeviceProps, Dialect, Dim3},
};

use super::{KernelArgs, KernelWithPrep, PointwiseIR};

const PREP_THREADS: u32 = 256;
/// Bytes gathered per byte of weights converted below which the copy is not worth it.
const MIN_REUSE: usize = 8;

fn enabled() -> bool {
    std::env::var("BULLET_F16_SPMM").map_or(true, |v| v != "0")
}

/// A weights buffer that gets an FP16 copy.
struct HalfCopy {
    weights: NodeId,
    size: usize,
}

const HELPERS: &str = r#"__device__ __forceinline__ float hb_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short hb_f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
"#;

impl PointwiseIR {
    fn f16_spmm_plan(&self, props: &DeviceProps) -> Result<Option<Vec<HalfCopy>>, IRError> {
        if props.dialect() != Dialect::CudaHip || props.is_rocm() || !enabled() {
            return Ok(None);
        }

        let threads = self.size.get();
        // (weights, bytes gathered from them)
        let mut gathered: Vec<(NodeId, usize)> = Vec::new();

        for op in self.ir.operations() {
            if let PointwiseOp::SpMM { nnz, ty: DType::F32, p2size, .. } = *op.data() {
                let weights = op.inputs()[0];
                let bytes = (threads * nnz * 4) << p2size;
                match gathered.iter_mut().find(|(w, _)| *w == weights) {
                    Some((_, total)) => *total += bytes,
                    None => gathered.push((weights, bytes)),
                }
            }
        }

        let mut copies = Vec::new();

        for (weights, bytes) in gathered {
            // the weights must only be gathered from, and not be written by this kernel
            let only_gathered = self.ir.operations().all(|op| {
                matches!(op.data(), PointwiseOp::SpMM { .. } | PointwiseOp::Buffer(..))
                    || !op.inputs().contains(&weights)
            });

            let PointwiseOp::Buffer(DType::F32, size) = *self.ir.op(self.ir.parent_op(weights)?)?.data() else {
                continue;
            };
            let size = size.get();

            if only_gathered && !self.written_to.contains(&weights) && bytes >= MIN_REUSE * 6 * size {
                copies.push(HalfCopy { weights, size });
            }
        }

        Ok((!copies.is_empty()).then_some(copies))
    }

    /// Lowering with FP16 copies of the weights of large sparse matmuls, if this kernel has any.
    ///
    /// ### Safety
    ///
    /// Same invariants as [`PointwiseIR::lower`].
    pub(crate) unsafe fn lower_f16_spmm(
        &self,
        name: String,
        props: &DeviceProps,
    ) -> Result<Option<KernelWithPrep>, IRError> {
        let Some(copies) = self.f16_spmm_plan(props)? else { return Ok(None) };
        let fmt_err = |e: std::fmt::Error| IRError::from(format!("{e:?}"));

        let KernelArgs { mut inputs, outputs, mut arg_order, requires_zero } = self.kernel_args()?;

        let mut prep_inputs = Vec::new();
        let mut prep_types = Vec::new();
        let mut half_types = Vec::new();
        for copy in &copies {
            let pos = self.bufs.iter().position(|&b| b == copy.weights).unwrap();
            let (input, true) = arg_order[pos] else { return Err("Sparse weights are written to!".into()) };
            prep_inputs.push(input);
            prep_types.push(inputs[input]);
            half_types.push(TType::new(copy.size, DType::F16));
        }

        // prep kernel: one grid-stride loop per weights buffer, 4 values per step when possible
        let prep_name = format!("{name}_f16");
        let vec4 = copies.iter().all(|c| c.size.is_multiple_of(4));
        let units = copies.iter().map(|c| if vec4 { c.size / 4 } else { c.size }).max().unwrap();

        let params = (0..copies.len())
            .map(|k| format!("const float* hb_w{k}"))
            .chain((0..copies.len()).map(|k| format!("unsigned short* hb_h{k}")))
            .collect::<Vec<_>>()
            .join(", ");

        let mut prep = format!("{HELPERS}extern \"C\" __global__ void {prep_name}({params}) {{\n");
        writeln!(&mut prep, "    const int hb_stride = gridDim.x * blockDim.x;").map_err(fmt_err)?;
        for (k, copy) in copies.iter().enumerate() {
            if vec4 {
                write!(
                    &mut prep,
                    "    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < {n}; i += hb_stride) {{
        const float4 v = reinterpret_cast<const float4*>(hb_w{k})[i];
        const unsigned lo = hb_f32_to_f16(v.x) | ((unsigned)hb_f32_to_f16(v.y) << 16);
        const unsigned hi = hb_f32_to_f16(v.z) | ((unsigned)hb_f32_to_f16(v.w) << 16);
        reinterpret_cast<uint2*>(hb_h{k})[i] = make_uint2(lo, hi);
    }}
",
                    n = copy.size / 4,
                )
                .map_err(fmt_err)?;
            } else {
                write!(
                    &mut prep,
                    "    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < {n}; i += hb_stride) {{
        hb_h{k}[i] = hb_f32_to_f16(hb_w{k}[i]);
    }}
",
                    n = copy.size,
                )
                .map_err(fmt_err)?;
            }
        }
        writeln!(&mut prep, "}}").map_err(fmt_err)?;

        // main kernel: the gathers read the copies
        let body = self
            .body_code(props, |id, op| {
                let PointwiseOp::SpMM { nnz, rows, cols, stride, offset, ty: DType::F32, p2size } = *op else {
                    return None;
                };
                let weights = self.ir.op(id).ok()?.inputs()[0];
                let k = copies.iter().position(|c| c.weights == weights)?;
                Some(gather_code(k, nnz, rows, cols, stride, offset, p2size))
            })
            .map_err(fmt_err)?;

        let extra_params = (0..copies.len()).map(|k| format!("hb_h{k}")).collect::<Vec<_>>();
        let extra = extra_params.iter().map(|p| ("const unsigned short*", p.as_str())).collect::<Vec<_>>();
        let mut main = format!("{HELPERS}{}", self.signature(&name, props, &extra).map_err(fmt_err)?);

        for line in body.lines() {
            writeln!(&mut main, "    {line}").map_err(fmt_err)?;
        }
        writeln!(&mut main, "}}").map_err(fmt_err)?;

        let first = inputs.len();
        for (k, &ty) in half_types.iter().enumerate() {
            inputs.push(ty);
            arg_order.push((first + k, true));
        }

        let num_prep = prep_types.len();
        let prep_order = (0..num_prep).map(|i| (i, true)).chain((0..num_prep).map(|k| (k, false))).collect();
        let total = self.size.get();

        unsafe {
            Ok(Some(KernelWithPrep {
                prep: KernelSrc::new(
                    prep_types,
                    half_types,
                    prep_name,
                    prep,
                    prep_order,
                    Default::default(),
                    Dim3 { x: units.div_ceil(PREP_THREADS as usize).try_into().unwrap(), y: 1, z: 1 },
                    PREP_THREADS,
                    0,
                ),
                main: KernelSrc::new(
                    inputs,
                    outputs,
                    name,
                    main,
                    arg_order,
                    requires_zero,
                    Dim3 { x: total.div_ceil(256).try_into().unwrap(), y: 1, z: 1 },
                    256,
                    0,
                ),
                prep_inputs,
            }))
        }
    }
}

/// Same as the generic `SpMM` code, gathering from `hb_h{k}` instead of `IN1`.
fn gather_code(k: usize, nnz: usize, rows: usize, cols: usize, stride: usize, offset: usize, p2size: u8) -> String {
    let width = 1usize << p2size;
    assert!(rows.is_multiple_of(width) && offset.is_multiple_of(width) && stride.is_multiple_of(width));
    let (m, o, s) = (rows / width, offset / width, stride / width);

    let (ty, load) = match p2size {
        0 => ("float", format!("const float a = hb_f16_to_f32(hb_h{k}[j * {s} + UNIQ2]);\n        OUT1 += a;")),
        1 => (
            "float2",
            format!(
                "const unsigned raw = reinterpret_cast<const unsigned*>(hb_h{k})[j * {s} + UNIQ2];
        OUT1.x += hb_f16_to_f32(raw & 0xffff);
        OUT1.y += hb_f16_to_f32(raw >> 16);"
            ),
        ),
        _ => (
            "float4",
            format!(
                "const uint2 raw = reinterpret_cast<const uint2*>(hb_h{k})[j * {s} + UNIQ2];
        OUT1.x += hb_f16_to_f32(raw.x & 0xffff);
        OUT1.y += hb_f16_to_f32(raw.x >> 16);
        OUT1.z += hb_f16_to_f32(raw.y & 0xffff);
        OUT1.w += hb_f16_to_f32(raw.y >> 16);"
            ),
        ),
    };
    let zero = match p2size {
        0 => "0.0f",
        1 => "make_float2(0, 0)",
        _ => "make_float4(0, 0, 0, 0)",
    };

    format!(
        "{ty} OUT1 = {zero};
int UNIQ1 = IN3 / {m};
int UNIQ2 = {o} + IN3 % {m};
for (int i = 0; i < {nnz}; i++) {{
    const int j = IN2[{nnz} * UNIQ1 + i];
    if (j < 0 || j >= {cols}) break;
    {load}
}}"
    )
}

#[cfg(test)]
mod tests {
    use bullet_compiler::tensor::{
        DType, IRBuilder,
        operation::{SparseMatmul, SubGraph},
    };

    use crate::runtime::{DeviceProps, Dialect};

    fn fwd_subgraph(batch: usize, rows: usize, cols: usize) -> SubGraph {
        let nnz = 8;
        let matmul = SparseMatmul::new(DType::F32, batch, rows, cols, rows, 0, nnz).unwrap();

        let b = IRBuilder::default();
        let w = b.add_input(rows * cols, DType::F32);
        let i = b.add_input(batch * nnz, DType::I32);
        let out = b.add_op([w, i], matmul).unwrap()[0];
        let out = (out * out).unwrap();

        SubGraph::new(b.build([out]), vec![w.node(), i.node()], vec![out.node()]).unwrap()
    }

    fn uses_f16(batch: usize, rows: usize, cols: usize, props: &DeviceProps) -> bool {
        let ir = crate::pointwise::generate::generate(&fwd_subgraph(batch, rows, cols), props).unwrap().unwrap().0;
        unsafe { ir.lower_f16_spmm("kernel".to_string(), props) }.unwrap().is_some()
    }

    #[test]
    fn applies_only_when_gathers_outweigh_the_copy() {
        let cuda = DeviceProps::testing(Dialect::CudaHip, Some(32), false);
        assert!(uses_f16(1024, 64, 40, &cuda));
        assert!(!uses_f16(4, 64, 40, &cuda), "batch too small to pay for the copy");
        assert!(!uses_f16(1024, 64, 40, &DeviceProps::testing(Dialect::CudaHip, Some(64), true)), "ROCm");
        assert!(!uses_f16(1024, 64, 40, &DeviceProps::testing(Dialect::Msl, Some(32), false)), "Metal");
    }

    /// Full pipeline on the device against the CPU evaluation, with two index buffers,
    /// two offsets into the weights and indices that end early, to FP16 precision.
    #[cfg(feature = "cuda")]
    #[test]
    fn matches_cpu() {
        use std::collections::BTreeMap;

        use bullet_compiler::tensor::TValue;

        use crate::{
            buffer::Buffer,
            function::Function,
            runtime::{Device, cuda::Cuda},
        };

        let (batch, rows, cols, nnz) = (512, 64, 40, 6);
        let stride = 2 * rows;
        let fwd = |offset| SparseMatmul::new(DType::F32, batch, rows, cols, stride, offset, nnz).unwrap();

        let b = IRBuilder::default();
        let w = b.add_input(stride * cols, DType::F32);
        let i1 = b.add_input(batch * nnz, DType::I32);
        let i2 = b.add_input(batch * nnz, DType::I32);

        let a1 = b.add_op([w, i1], fwd(0)).unwrap()[0];
        let a2 = b.add_op([w, i1], fwd(rows)).unwrap()[0];
        let a3 = b.add_op([w, i2], fwd(0)).unwrap()[0];
        let out1 = (a1 * a2).unwrap();
        let out2 = (a3 * a3).unwrap();

        let mut ir = b.build([out1, out2]);
        ir.optimise().unwrap();

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let vw = TValue::F32((0..stride * cols).map(|_| (next() % 2001) as f32 / 4000.0 - 0.25).collect());
        let mut indices = || {
            TValue::I32(
                (0..batch * nnz)
                    .map(|_| match next() % 10 {
                        0 => -1,
                        1 => cols as i32,
                        _ => (next() % cols as u64) as i32,
                    })
                    .collect(),
            )
        };
        let (v1, v2) = (indices(), indices());

        let inputs = [(w.node(), vw), (i1.node(), v1), (i2.node(), v2)];
        let expected = ir.evaluate(inputs.clone()).unwrap().unwrap();

        let device = Device::<Cuda>::new(0).unwrap();
        let stream = device.new_stream().unwrap();
        let mut func = Function::new(device.clone(), ir).unwrap();
        func.prealloc().unwrap();

        let mut bufs = BTreeMap::new();
        for (id, value) in inputs {
            bufs.insert(id, Buffer::from_host(&device, &value).unwrap());
        }
        for &id in expected.keys() {
            bufs.insert(id, Buffer::zeroed(&device, DType::F32, expected[&id].size()).unwrap());
        }

        func.execute(stream, &bufs).unwrap().value().unwrap();

        let mut inexact = 0;
        for (id, value) in &expected {
            let (TValue::F32(want), TValue::F32(got)) = (value, bufs[id].to_host().unwrap()) else { panic!() };
            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                assert!((a - b).abs() <= 2e-3 * (1.0 + a.abs()), "{id:?}[{i}]: expected {a}, got {b}");
                inexact += usize::from(a != b);
            }
        }
        // the weights are not multiples of 2^-11, so FP16 rounding shows
        assert!(inexact > 0, "the FP16 path was not taken");
    }
}
