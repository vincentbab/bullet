//! Gather-based lowering of kernels containing sparse matmul backwards (`SpMMT`).
//!
//! The default lowering does one global `atomicAdd` per (position, active feature, row), which
//! makes the feature transformer backward bound by L2 atomic throughput. Shared-memory float
//! atomics are no way out on most NVIDIA GPUs (they compile to CAS loops), so instead:
//!
//! - a prep kernel counting-sorts, for each chunk of `POSITIONS` positions, the
//!   (position, index buffer) pairs by feature;
//! - the main kernel, one block per (`ROWS` rows, chunk), evaluates the fused pointwise body
//!   for its positions and rows once, keeping each `SpMMT` gradient in shared memory, then
//!   walks the sorted pairs summing in registers, with one global atomic per
//!   (feature, row, offset) of the chunk.
//!
//! Every other op of the fused kernel is emitted as usual, except scalar F32 atomic adds (e.g. the
//! bias gradient reductions), which would otherwise hit the few cache lines of a small buffer
//! once per element, making the L2 slices holding them a hot spot whose load depended on where
//! the buffer happened to be placed (up to 20% slower kernels): each thread sums its additions
//! to the same index in registers, then the block sums the threads of each lane, so that a
//! block adds once per index instead of once per position.

use std::fmt::Write;

use bullet_compiler::{
    ir::{IRError, NodeId, OpId},
    tensor::{DType, TType},
};

use crate::{
    kernel::KernelSrc,
    pointwise::operations::{MemIO, PointwiseOp},
    runtime::{DeviceProps, Dialect, Dim3},
};

use super::{KernelArgs, KernelWithPrep, PointwiseIR};

/// Rows per block: one per lane of a warp.
const ROWS: usize = 32;
/// Positions per chunk.
const POSITIONS: usize = 64;
const THREADS: u32 = 512;
const PREP_THREADS: u32 = 256;
const MAX_STAGE_BYTES: usize = 48 * 1024;
/// Most counters of the prep kernel's counting sort, which live in shared memory: with more
/// features than that, features are binned by their low bits (see [`PointwiseIR::lower_sparse_bwd`]).
const MAX_BINS: usize = 8192;

struct Plan {
    weights: NodeId,
    rows: usize,
    cols: usize,
    nnz: usize,
    stride: usize,
    batch: usize,
    /// Distinct index buffers.
    indices: Vec<NodeId>,
    /// Distinct offsets into the weights gradient.
    offsets: Vec<usize>,
    /// Every `SpMMT`, by stage slot: (op, index buffer slot, offset slot).
    spmmts: Vec<(OpId, usize, usize)>,
}

/// Position of `x` in `list`, appending it if absent.
fn slot<T: PartialEq + Copy>(list: &mut Vec<T>, x: T) -> usize {
    list.iter().position(|&y| y == x).unwrap_or_else(|| {
        list.push(x);
        list.len() - 1
    })
}

fn enabled() -> bool {
    std::env::var("BULLET_SPARSE_BWD").map_or(true, |v| v != "0")
}

impl PointwiseIR {
    fn sparse_bwd_plan(&self, props: &DeviceProps) -> Result<Option<Plan>, IRError> {
        if props.dialect() != Dialect::CudaHip || props.is_rocm() || props.warp_size() != Some(32) || !enabled() {
            return Ok(None);
        }

        let mut shape = None;
        let mut indices = Vec::new();
        let mut offsets = Vec::new();
        let mut spmmts = Vec::new();

        let order = self.ir.topo_order_ops()?;

        for &id in &order {
            let op = self.ir.op(id)?;
            if let PointwiseOp::SpMMT { nnz, rows, cols, stride, offset, ty } = *op.data() {
                let [weights, index, tid, _] = op.inputs()[..] else { return Ok(None) };

                if ty != DType::F32 || tid != self.tid {
                    return Ok(None);
                }

                let this = (weights, rows, cols, nnz, stride);
                if *shape.get_or_insert(this) != this {
                    return Ok(None);
                }

                let p = slot(&mut indices, index);
                let d = slot(&mut offsets, offset);
                spmmts.push((id, p, d));
            }
        }

        let Some((weights, rows, cols, nnz, stride)) = shape else { return Ok(None) };

        // the gradient buffer must only be accumulated into by the sparse matmuls
        for &id in &order {
            let op = self.ir.op(id)?;
            if !matches!(op.data(), PointwiseOp::SpMMT { .. }) && op.inputs().contains(&weights) {
                return Ok(None);
            }
        }

        let size = self.size.get();
        let stage_bytes = POSITIONS * spmmts.len() * ROWS * 4;

        if !size.is_multiple_of(rows)
            || !rows.is_multiple_of(ROWS)
            || !(size / rows).is_multiple_of(POSITIONS)
            || stage_bytes > MAX_STAGE_BYTES
            || cols > 1 << (31 - Self::pair_bits(indices.len()))
        {
            return Ok(None);
        }

        Ok(Some(Plan { weights, rows, cols, nnz, stride, batch: size / rows, indices, offsets, spmmts }))
    }

    /// Bits of a sorted pair holding the (position, index buffer) slot, below the feature.
    fn pair_bits(num_idx: usize) -> u32 {
        (POSITIONS * num_idx).next_power_of_two().trailing_zeros()
    }

    /// Atomic adds summed in the block before reaching memory.
    fn reducible(io: MemIO) -> bool {
        io.p2size == 0 && io.buf_ty == DType::F32
    }

    /// Gather-based lowering, if this kernel has sparse matmul backwards that it applies to.
    ///
    /// ### Safety
    ///
    /// Same invariants as [`PointwiseIR::lower`].
    pub(crate) unsafe fn lower_sparse_bwd(
        &self,
        name: String,
        props: &DeviceProps,
    ) -> Result<Option<KernelWithPrep>, IRError> {
        let Some(plan) = self.sparse_bwd_plan(props)? else { return Ok(None) };
        let fmt_err = |e: std::fmt::Error| IRError::from(format!("{e:?}"));

        let Plan { weights, rows, cols, nnz, stride, batch, ref indices, ref offsets, ref spmmts } = plan;
        let slots = spmmts.len();
        let num_idx = indices.len();
        let chunks = batch / POSITIONS;
        let chunk_pairs = POSITIONS * nnz * num_idx;
        let pair_bits = Self::pair_bits(num_idx);
        // with more features than counters, the prep sort bins features by their low bits: the
        // features sharing a bin end up interleaved, which only costs the main kernel an extra atomic
        // each time the feature changes along the sorted pairs
        let bins = cols.min(MAX_BINS);
        let bin = if cols <= MAX_BINS { "sb_j".to_string() } else { format!("(sb_j & {})", MAX_BINS - 1) };
        // grid order: with row slices fastest, the blocks running at the same time (a few chunks) add
        // to every column of the weights gradient, which stays in L2 only if it is small; with chunks
        // fastest, they all add to one slice of `ROWS` columns (at most `cols * ROWS * 4` bytes, the
        // features of the batch touch fewer), so that a weights gradient much larger than L2 is read
        // and written back once instead of once per chunk touching it. Chunk-major costs little when
        // the gradient fits (<1% on a 4.7 MB gradient with a 48 MB L2): it is also the choice when
        // the L2 size is unknown.
        let chunk_major = props.l2_size().is_none_or(|l2| cols * stride * 4 > l2 / 2);
        let (row_block, chunk_block) = if chunk_major { ("y", "x") } else { ("x", "y") };

        let KernelArgs { mut inputs, outputs, mut arg_order, requires_zero } = self.kernel_args()?;

        let mut prep_inputs = Vec::new();
        let mut prep_types = Vec::new();
        for &index in indices {
            let pos = self.bufs.iter().position(|&b| b == index).unwrap();
            let (input, true) = arg_order[pos] else { return Err("Sparse indices are written to!".into()) };
            prep_inputs.push(input);
            prep_types.push(inputs[input]);
        }

        let pairs_ty = TType::new(batch * nnz * num_idx, DType::I32);
        let counts_ty = TType::new(chunks, DType::I32);

        // prep kernel
        let prep_name = format!("{name}_prep");
        let mut prep = String::new();
        let params = (0..num_idx).map(|p| format!("const int* sb_idx{p}")).collect::<Vec<_>>().join(", ");
        let select = (0..num_idx).rev().fold(String::new(), |acc, p| {
            if acc.is_empty() { format!("sb_idx{p}") } else { format!("sb_p == {p} ? sb_idx{p} : {acc}") }
        });
        let rows_loop = |body: &str| {
            format!(
                "\
    for (int sb_row = threadIdx.x; sb_row < {pr}; sb_row += blockDim.x) {{
        const int sb_p = sb_row % {num_idx};
        const int* sb_idx = {select};
        for (int sb_i = 0; sb_i < {nnz}; sb_i++) {{
            const int sb_j = sb_idx[(sb_b0 + sb_row / {num_idx}) * {nnz} + sb_i];
            if (sb_j < 0 || sb_j >= {cols}) break;
            {body}
        }}
    }}",
                pr = POSITIONS * num_idx,
            )
        };
        write!(
            &mut prep,
            "\
extern \"C\" __global__ void {prep_name}({params}, int* sb_pairs, int* sb_counts) {{
    __shared__ int sb_hist[{bins}];
    __shared__ int sb_total;
    const int sb_b0 = blockIdx.x * {POSITIONS};
    for (int sb_k = threadIdx.x; sb_k < {bins}; sb_k += blockDim.x) sb_hist[sb_k] = 0;
    __syncthreads();
{count}
    __syncthreads();
    if (threadIdx.x < 32) {{
        const int sb_per = ({bins} + 31) / 32;
        const int sb_lane = threadIdx.x;
        int sb_sum = 0;
        for (int sb_i = 0; sb_i < sb_per; sb_i++) {{
            const int sb_k = sb_lane * sb_per + sb_i;
            if (sb_k < {bins}) sb_sum += sb_hist[sb_k];
        }}
        int sb_incl = sb_sum;
        for (int sb_o = 1; sb_o < 32; sb_o <<= 1) {{
            const int sb_v = __shfl_up_sync(0xffffffff, sb_incl, sb_o);
            if (sb_lane >= sb_o) sb_incl += sb_v;
        }}
        int sb_run = sb_incl - sb_sum;
        for (int sb_i = 0; sb_i < sb_per; sb_i++) {{
            const int sb_k = sb_lane * sb_per + sb_i;
            if (sb_k < {bins}) {{
                const int sb_v = sb_hist[sb_k];
                sb_hist[sb_k] = sb_run;
                sb_run += sb_v;
            }}
        }}
        if (sb_lane == 31) sb_total = sb_incl;
    }}
    __syncthreads();
    int* sb_out = sb_pairs + blockIdx.x * {chunk_pairs};
{scatter}
    if (threadIdx.x == 0) sb_counts[blockIdx.x] = sb_total;
}}
",
            count = rows_loop(&format!("atomicAdd(&sb_hist[{bin}], 1);")),
            scatter = rows_loop(&format!("sb_out[atomicAdd(&sb_hist[{bin}], 1)] = (sb_j << {pair_bits}) | sb_row;")),
        )
        .map_err(fmt_err)?;

        // main kernel, phase 1: the fused body for each (position, row) of the block, with the
        // reducible atomic adds summed per thread while their index stays the same
        let reducible = self
            .ir
            .operations()
            .filter(|op| matches!(*op.data(), PointwiseOp::AtomicAdd(io) if Self::reducible(io)))
            .count();
        // the block sums go through the stage once phase 2 is done with it
        let reduce = POSITIONS * slots * ROWS >= reducible * 2 * THREADS as usize;
        let mut atomics = Vec::new();
        let body = self
            .body_code(props, |id, op| match op {
                PointwiseOp::ThreadId => Some(format!("const int OUT1 = (sb_b0 + sb_s) * {rows} + sb_r0 + sb_c;")),
                PointwiseOp::SpMMT { .. } => {
                    let k = spmmts.iter().position(|&(op, _, _)| op == id).unwrap();
                    Some(format!("sb_stage[(sb_s * {slots} + {k}) * {ROWS} + sb_c] = IN4;"))
                }
                &PointwiseOp::AtomicAdd(io) if reduce && Self::reducible(io) => {
                    let k = atomics.len();
                    atomics.push(Self::var_name(self.ir.op(id).unwrap().inputs()[0]));
                    Some(format!(
                        "if (IN2 != sb_ai{k}) {{ if (sb_ai{k} >= 0) atomicAdd(IN1 + sb_ai{k}, sb_av{k}); sb_ai{k} = IN2; \
                         sb_av{k} = 0.0f; }} sb_av{k} += IN3;"
                    ))
                }
                _ => None,
            })
            .map_err(fmt_err)?;

        let mut main = self
            .signature(&name, props, &[("const int*", "sb_pairs"), ("const int*", "sb_counts")])
            .map_err(fmt_err)?;

        for k in 0..atomics.len() {
            writeln!(&mut main, "    int sb_ai{k} = -1;\n    float sb_av{k} = 0.0f;").map_err(fmt_err)?;
        }

        write!(
            &mut main,
            "    __shared__ float sb_stage[{stage}];
    const int sb_chunk = blockIdx.{chunk_block};
    const int sb_r0 = blockIdx.{row_block} * {ROWS};
    const int sb_b0 = sb_chunk * {POSITIONS};
    for (int sb_k = threadIdx.x; sb_k < {POSITIONS} * {ROWS}; sb_k += blockDim.x) {{
        const int sb_s = sb_k / {ROWS};
        const int sb_c = sb_k % {ROWS};
",
            stage = POSITIONS * slots * ROWS,
        )
        .map_err(fmt_err)?;

        for line in body.lines() {
            writeln!(&mut main, "        {line}").map_err(fmt_err)?;
        }

        // phase 2: each warp sums a slice of the sorted pairs, lane = row
        let w = Self::var_name(weights);
        let accs = (0..offsets.len()).map(|d| format!("sb_acc{d} = 0.0f")).collect::<Vec<_>>().join(", ");
        let flush = offsets
            .iter()
            .enumerate()
            .map(|(d, off)| {
                format!(
                    "if (sb_acc{d} != 0.0f) atomicAdd({w} + sb_cur * {stride} + {off} + sb_r0 + sb_lane, sb_acc{d}); \
                     sb_acc{d} = 0.0f;"
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        let mut cases = String::new();
        for p in 0..num_idx {
            write!(&mut cases, "case {p}: ").map_err(fmt_err)?;
            for (k, &(_, sp, d)) in spmmts.iter().enumerate() {
                if sp == p {
                    write!(&mut cases, "sb_acc{d} += sb_src[{}]; ", k * ROWS).map_err(fmt_err)?;
                }
            }
            write!(&mut cases, "break; ").map_err(fmt_err)?;
        }

        // after phase 2, the threads of a lane, which all handled the same row, are summed by warp 0
        // for each atomic, with one add per distinct index (one when the index only depends on the
        // row), through the stage
        let mut block_sums = String::new();
        if !atomics.is_empty() {
            writeln!(&mut block_sums, "    __syncthreads();").map_err(fmt_err)?;
            for k in 0..atomics.len() {
                let (ri, rv) = (2 * k * THREADS as usize, (2 * k + 1) * THREADS as usize);
                write!(
                    &mut block_sums,
                    "    reinterpret_cast<int*>(sb_stage)[{ri} + threadIdx.x] = sb_ai{k};\n    sb_stage[{rv} + threadIdx.x] = sb_av{k};\n"
                )
                .map_err(fmt_err)?;
            }
            write!(&mut block_sums, "    __syncthreads();\n    if (threadIdx.x < 32) {{").map_err(fmt_err)?;
            for (k, buf) in atomics.iter().enumerate() {
                let (ri, rv) = (2 * k * THREADS as usize, (2 * k + 1) * THREADS as usize);
                write!(
                    &mut block_sums,
                    "
        {{
            const int* sb_ri = reinterpret_cast<const int*>(sb_stage) + {ri};
            const int sb_i = sb_ri[threadIdx.x];
            float sb_v = 0.0f;
            for (int sb_t = threadIdx.x; sb_t < blockDim.x; sb_t += 32) {{
                const int sb_j = sb_ri[sb_t];
                if (sb_j == sb_i) sb_v += sb_stage[{rv} + sb_t];
                else if (sb_j >= 0) atomicAdd({buf} + sb_j, sb_stage[{rv} + sb_t]);
            }}
            if (sb_i >= 0) atomicAdd({buf} + sb_i, sb_v);
        }}"
                )
                .map_err(fmt_err)?;
            }
            write!(&mut block_sums, "\n    }}\n").map_err(fmt_err)?;
        }

        write!(
            &mut main,
            "    }}
    __syncthreads();
    const int sb_lane = threadIdx.x & 31;
    const int sb_warp = threadIdx.x >> 5;
    const int sb_warps = blockDim.x >> 5;
    const int sb_n = sb_counts[sb_chunk];
    const int* sb_list = sb_pairs + sb_chunk * {chunk_pairs};
    const int sb_lo = sb_n * sb_warp / sb_warps;
    const int sb_hi = sb_n * (sb_warp + 1) / sb_warps;
    float {accs};
    int sb_cur = -1;
    for (int sb_base = sb_lo; sb_base < sb_hi; sb_base += 32) {{
        const int sb_mine = sb_base + sb_lane < sb_hi ? sb_list[sb_base + sb_lane] : 0;
        const int sb_m = min(32, sb_hi - sb_base);
        for (int sb_i = 0; sb_i < sb_m; sb_i++) {{
            const int sb_pr = __shfl_sync(0xffffffff, sb_mine, sb_i);
            const int sb_f = sb_pr >> {pair_bits};
            if (sb_f != sb_cur) {{
                if (sb_cur >= 0) {{ {flush} }}
                sb_cur = sb_f;
            }}
            const int sb_sp = sb_pr & {pair_mask};
            const float* sb_src = sb_stage + (sb_sp / {num_idx}) * {slot_stride} + sb_lane;
            switch (sb_sp % {num_idx}) {{ {cases}}}
        }}
    }}
    if (sb_cur >= 0) {{ {flush} }}
{block_sums}}}
",
            slot_stride = slots * ROWS,
            pair_mask = (1 << pair_bits) - 1,
        )
        .map_err(fmt_err)?;

        let extra = inputs.len();
        inputs.push(pairs_ty);
        inputs.push(counts_ty);
        arg_order.push((extra, true));
        arg_order.push((extra + 1, true));

        let num_prep = prep_types.len();
        let prep_order = (0..num_prep).map(|i| (i, true)).chain([(0, false), (1, false)]).collect();

        unsafe {
            Ok(Some(KernelWithPrep {
                prep: KernelSrc::new(
                    prep_types,
                    vec![pairs_ty, counts_ty],
                    prep_name,
                    prep,
                    prep_order,
                    Default::default(),
                    Dim3 { x: chunks.try_into().unwrap(), y: 1, z: 1 },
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
                    if chunk_major {
                        Dim3 { x: chunks.try_into().unwrap(), y: (rows / ROWS).try_into().unwrap(), z: 1 }
                    } else {
                        Dim3 { x: (rows / ROWS).try_into().unwrap(), y: chunks.try_into().unwrap(), z: 1 }
                    },
                    THREADS,
                    0,
                ),
                prep_inputs,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use bullet_compiler::tensor::{
        DType, IRBuilder,
        operation::{SparseMatmul, SparseMatmulBwdMulti, SubGraph},
    };

    use crate::runtime::{DeviceProps, Dialect};

    fn bwd_subgraph(batch: usize, rows: usize) -> SubGraph {
        let (cols, nnz) = (40, 6);
        let matmul = SparseMatmul::new(DType::F32, batch, rows, cols, rows, 0, nnz).unwrap();

        let b = IRBuilder::default();
        let g = b.add_input(batch * rows, DType::F32);
        let x = b.add_input(batch * rows, DType::F32);
        let i = b.add_input(batch * nnz, DType::I32);
        let grad = (g * x).unwrap();
        let out = b.add_op([grad, i], SparseMatmulBwdMulti::new(matmul.invert())).unwrap()[0];

        SubGraph::new(b.build([out]), vec![g.node(), x.node(), i.node()], vec![out.node()]).unwrap()
    }

    fn uses_gather(batch: usize, rows: usize, props: &DeviceProps) -> bool {
        let ir = crate::pointwise::generate::generate(&bwd_subgraph(batch, rows), props).unwrap().unwrap().0;
        unsafe { ir.lower_sparse_bwd("kernel".to_string(), props) }.unwrap().is_some()
    }

    #[test]
    fn applies_only_to_supported_shapes_and_devices() {
        let cuda = DeviceProps::testing(Dialect::CudaHip, Some(32), false);
        assert!(uses_gather(128, 64, &cuda));
        assert!(!uses_gather(128, 48, &cuda), "rows not a multiple of 32");
        assert!(!uses_gather(96, 64, &cuda), "batch not a multiple of 64");
        assert!(!uses_gather(128, 64, &DeviceProps::testing(Dialect::CudaHip, Some(64), true)), "ROCm");
        assert!(!uses_gather(128, 64, &DeviceProps::testing(Dialect::Msl, Some(32), false)), "Metal");
    }

    #[test]
    fn applies_to_large_feature_counts() {
        let cuda = DeviceProps::testing(Dialect::CudaHip, Some(32), false);
        let gathers = |cols| {
            let matmul = SparseMatmul::new(DType::F32, 128, 64, cols, 64, 0, 6).unwrap();
            let b = IRBuilder::default();
            let g = b.add_input(128 * 64, DType::F32);
            let i = b.add_input(128 * 6, DType::I32);
            let out = b.add_op([g, i], SparseMatmulBwdMulti::new(matmul.invert())).unwrap()[0];
            let sub = SubGraph::new(b.build([out]), vec![g.node(), i.node()], vec![out.node()]).unwrap();
            let ir = crate::pointwise::generate::generate(&sub, &cuda).unwrap().unwrap().0;
            unsafe { ir.lower_sparse_bwd("kernel".to_string(), &cuda) }.unwrap().is_some()
        };
        assert!(gathers(100_000));
        assert!(gathers(1 << 24), "64 slots leave 25 bits for the feature");
        assert!(!gathers((1 << 25) + 1), "feature does not fit in a sorted pair");
    }

    /// Full pipeline on the device against the CPU evaluation: two index buffers, two
    /// offsets, four sparse backwards summed into one gradient plus a bias reduction,
    /// with indices that end early (padding and out of range values).
    #[cfg(feature = "cuda")]
    #[test]
    fn matches_cpu() {
        check_against_cpu(40);
    }

    /// Same with more features than the prep sort has counters, many of them sharing a bin,
    /// and a weights gradient (51 MB) too large for the L2 of current GPUs: chunk-major blocks.
    #[cfg(feature = "cuda")]
    #[test]
    fn matches_cpu_binned_features() {
        check_against_cpu(100_000);
    }

    #[cfg(feature = "cuda")]
    fn check_against_cpu(cols: usize) {
        use std::collections::BTreeMap;

        use bullet_compiler::tensor::TValue;

        use crate::{
            buffer::Buffer,
            function::Function,
            runtime::{Device, cuda::Cuda},
        };

        let (batch, rows, nnz) = (192, 64, 6);
        let stride = 2 * rows;
        let bwd = |offset| SparseMatmul::new(DType::F32, batch, rows, cols, stride, offset, nnz).unwrap().invert();

        let b = IRBuilder::default();
        let ga = b.add_input(batch * rows, DType::F32);
        let gb = b.add_input(batch * rows, DType::F32);
        let x = b.add_input(batch * rows, DType::F32);
        let i1 = b.add_input(batch * nnz, DType::I32);
        let i2 = b.add_input(batch * nnz, DType::I32);

        let g1 = (ga * x).unwrap();
        let g2 = (gb * x).unwrap();
        let w1 = b.add_op([g1, i1], bwd(0)).unwrap()[0];
        let w2 = b.add_op([g2, i2], bwd(rows)).unwrap()[0];
        let w3 = b.add_op([g2, i1], bwd(rows)).unwrap()[0];
        let w4 = b.add_op([g1, i2], bwd(0)).unwrap()[0];
        let w = (((w1 + w2).unwrap() + w3).unwrap() + w4).unwrap();
        let bias = (g1 + g2).unwrap().reduce_sum([batch, rows], 0).unwrap();

        let mut ir = b.build([w, bias]);
        ir.optimise().unwrap();

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut floats = || TValue::F32((0..batch * rows).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect());
        let (va, vb, vx) = (floats(), floats(), floats());
        let mut indices = || {
            TValue::I32(
                (0..batch * nnz)
                    .map(|_| match next() % 10 {
                        0 => -1,
                        1 => cols as i32,
                        // features 8192 apart share a bin of the prep sort
                        2 | 3 if cols > super::MAX_BINS => {
                            ((next() % 4) as usize * super::MAX_BINS + (next() % 3) as usize) as i32
                        }
                        v => (v as i32 * 7 + (next() % cols as u64) as i32) % cols as i32,
                    })
                    .collect(),
            )
        };
        let (v1, v2) = (indices(), indices());

        let inputs = [(ga.node(), va), (gb.node(), vb), (x.node(), vx), (i1.node(), v1), (i2.node(), v2)];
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
            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "{id:?}[{i}]: expected {a}, got {b}");
            }
        }
    }
}
