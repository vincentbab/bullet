//! Grid-stride lowering of kernels accumulating into small buffers.
//!
//! A reduction fused into a pointwise kernel (e.g. the bias gradient next to a `SelectPad`)
//! does one global `atomicAdd` per element, all of them landing on the few cache lines of a
//! small buffer: the kernel is then bound by the L2 atomic throughput of those lines rather than
//! by its memory traffic. Instead, a fixed grid walks the elements with a stride that is a
//! multiple of every such buffer's length, so a thread usually keeps adding to the same index:
//! it sums in registers while the index stays the same and only adds to memory when it changes
//! and at the end. The index is compared at run time, so any indexing stays correct.

use std::fmt::Write;

use bullet_compiler::{ir::IRError, tensor::DType};

use crate::{
    kernel::KernelSrc,
    pointwise::operations::{MemIO, PointwiseOp},
    runtime::{DeviceProps, Dialect, Dim3},
};

use super::{KernelArgs, PointwiseIR};

const THREADS: usize = 256;
/// Blocks of the grid, before rounding up to make the stride a multiple of the buffer lengths.
const BLOCKS: usize = 512;
/// Fewest elements per thread worth the loop.
const MIN_PER_THREAD: usize = 4;
/// Largest buffer accumulated into in registers: past it, indices rarely repeat per thread.
const MAX_BUF: usize = 1 << 16;

fn enabled() -> bool {
    std::env::var("BULLET_REDUCE_ATOMICS").map_or(true, |v| v != "0")
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl PointwiseIR {
    fn summable(io: MemIO) -> bool {
        io.p2size == 0 && io.buf_ty == DType::F32
    }

    /// Number of blocks of the grid-stride lowering, if it applies.
    fn reduce_atomics_blocks(&self, props: &DeviceProps) -> Result<Option<usize>, IRError> {
        if props.dialect() != Dialect::CudaHip || props.is_rocm() || !enabled() {
            return Ok(None);
        }

        let mut blocks_multiple = 1;
        let mut any = false;

        for op in self.ir.operations() {
            match *op.data() {
                PointwiseOp::SpMMT { .. } => return Ok(None),
                PointwiseOp::AtomicAdd(io) if Self::summable(io) => {
                    let buf = op.inputs()[0];
                    let PointwiseOp::Buffer(_, len) = *self.ir.op(self.ir.parent_op(buf)?)?.data() else {
                        return Err("Atomic add into a non-buffer!".into());
                    };

                    let len = len.get();
                    if len > MAX_BUF {
                        return Ok(None);
                    }

                    // blocks * THREADS must be a multiple of len
                    let need = len / gcd(len, THREADS);
                    blocks_multiple = blocks_multiple / gcd(blocks_multiple, need) * need;
                    any = true;
                }
                _ => {}
            }
        }

        let blocks = BLOCKS.div_ceil(blocks_multiple) * blocks_multiple;

        if !any || blocks * THREADS * MIN_PER_THREAD > self.size.get() {
            return Ok(None);
        }

        Ok(Some(blocks))
    }

    /// Grid-stride lowering, if this kernel accumulates into small buffers.
    ///
    /// ### Safety
    ///
    /// Same invariants as [`PointwiseIR::lower`].
    pub(crate) unsafe fn lower_reduce_atomics(
        &self,
        name: String,
        props: &DeviceProps,
    ) -> Result<Option<KernelSrc>, IRError> {
        let Some(blocks) = self.reduce_atomics_blocks(props)? else { return Ok(None) };
        let fmt_err = |e: std::fmt::Error| IRError::from(format!("{e:?}"));
        let size = self.size.get();

        let mut atomics = Vec::new();
        let body = self
            .body_code(props, |id, op| match *op {
                PointwiseOp::ThreadId => Some("const int OUT1 = ra_t;".to_string()),
                PointwiseOp::AtomicAdd(io) if Self::summable(io) => {
                    let k = atomics.len();
                    atomics.push(Self::var_name(self.ir.op(id).unwrap().inputs()[0]));
                    Some(format!(
                        "if (IN2 != ra_i{k}) {{ if (ra_i{k} >= 0) atomicAdd(IN1 + ra_i{k}, ra_v{k}); ra_i{k} = IN2; \
                         ra_v{k} = 0.0f; }} ra_v{k} += IN3;"
                    ))
                }
                _ => None,
            })
            .map_err(fmt_err)?;

        let mut src = self.signature(&name, props, &[]).map_err(fmt_err)?;

        for k in 0..atomics.len() {
            writeln!(&mut src, "    int ra_i{k} = -1;\n    float ra_v{k} = 0.0f;").map_err(fmt_err)?;
        }

        writeln!(
            &mut src,
            "    for (int ra_t = blockIdx.x * blockDim.x + threadIdx.x; ra_t < {size}; ra_t += {stride}) {{",
            stride = blocks * THREADS,
        )
        .map_err(fmt_err)?;

        for line in body.lines() {
            writeln!(&mut src, "        {line}").map_err(fmt_err)?;
        }

        writeln!(&mut src, "    }}").map_err(fmt_err)?;

        for (k, buf) in atomics.iter().enumerate() {
            writeln!(&mut src, "    if (ra_i{k} >= 0) atomicAdd({buf} + ra_i{k}, ra_v{k});").map_err(fmt_err)?;
        }

        writeln!(&mut src, "}}").map_err(fmt_err)?;

        let KernelArgs { inputs, outputs, arg_order, requires_zero } = self.kernel_args()?;

        unsafe {
            Ok(Some(KernelSrc::new(
                inputs,
                outputs,
                name,
                src,
                arg_order,
                requires_zero,
                Dim3 { x: blocks.try_into().unwrap(), y: 1, z: 1 },
                THREADS as u32,
                0,
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use bullet_compiler::tensor::{DType, IRBuilder, operation::SubGraph};

    use crate::runtime::{DeviceProps, Dialect};

    /// `g * x` written out, and summed over the batch.
    fn bias_subgraph(batch: usize, rows: usize) -> SubGraph {
        let b = IRBuilder::default();
        let g = b.add_input(batch * rows, DType::F32);
        let x = b.add_input(batch * rows, DType::F32);
        let prod = (g * x).unwrap();
        let bias = prod.reduce_sum([batch, rows], 0).unwrap();

        SubGraph::new(b.build([prod, bias]), vec![g.node(), x.node()], vec![prod.node(), bias.node()]).unwrap()
    }

    fn lowered(batch: usize, rows: usize, props: &DeviceProps) -> Option<String> {
        let ir = crate::pointwise::generate::generate(&bias_subgraph(batch, rows), props).unwrap().unwrap().0;
        unsafe { ir.lower_reduce_atomics("kernel".to_string(), props) }.unwrap().map(|k| k.source)
    }

    #[test]
    fn applies_only_to_large_kernels_on_cuda() {
        let cuda = DeviceProps::testing(Dialect::CudaHip, Some(32), false);
        let src = lowered(16384, 256, &cuda).expect("bias reduction");
        assert!(src.contains("ra_v0 += "), "{src}");
        assert!(lowered(1024, 256, &cuda).is_none(), "too small");
        assert!(lowered(16384, 256, &DeviceProps::testing(Dialect::CudaHip, Some(64), true)).is_none(), "ROCm");
        assert!(lowered(16384, 256, &DeviceProps::testing(Dialect::Msl, Some(32), false)).is_none(), "Metal");
    }

    /// Full pipeline on the device against the CPU evaluation, with a buffer length that does
    /// not divide the block size and a reduction whose index changes along the stride.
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

        for (batch, rows) in [(16384, 256), (9000, 384), (4096, 1000)] {
            let b = IRBuilder::default();
            let g = b.add_input(batch * rows, DType::F32);
            let x = b.add_input(batch * rows, DType::F32);
            let prod = (g * x).unwrap();
            let bias = prod.reduce_sum([batch, rows], 0).unwrap();
            let out = (prod + x).unwrap();

            let mut ir = b.build([out, bias]);
            ir.optimise().unwrap();

            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let mut ints = || TValue::F32((0..batch * rows).map(|_| (next() % 9) as f32 - 4.0).collect());
            let inputs = [(g.node(), ints()), (x.node(), ints())];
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

            for (id, value) in &expected {
                let (TValue::F32(want), TValue::F32(got)) = (value, bufs[id].to_host().unwrap()) else { panic!() };
                assert_eq!(want, &got, "{batch}x{rows} {id:?}");
            }
        }
    }
}
