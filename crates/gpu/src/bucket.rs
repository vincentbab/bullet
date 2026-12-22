//! Matmuls whose output is reduced by `select` to one of several buckets (output buckets).
//!
//! A layer with `n` output buckets of `r` outputs each is a dense matmul to `n * r` rows followed by
//! a `select` of the `r` rows of each position's bucket. Dense GEMMs read the whole input for all
//! `n * r` rows, and in the backward the gradient of the weights multiplies a `selectpad` (zeros
//! outside the bucket) by the input. Both are bound by reading the input (16384 x 768 floats per
//! half of an L1 at 1536), not by their arithmetic.
//!
//! [`BucketMatmuls`] rewrites these patterns, on CUDA, into kernels that only compute the selected
//! rows from positions grouped by bucket ([`BucketSort`]):
//!
//! - `select(matmul(w, x) + ...)` → `bucket_matmul(w, x) + select(...)`
//! - `matmul(selectpad(g), x^T)` → `bucket_matmul_grad_w(g, x)`
//! - `matmul(w^T, selectpad(g))` → `bucket_dot_matmul(pack(w), g)`, lowered as a pointwise op so
//!   that it fuses into its consumer (the feature transformer backward): the gradient of the input
//!   is never written out
//! - `select(matmul(w, x) + ...)` with too few inputs for the kernel (an L2) →
//!   `bucket_dot_matmul(pack(w), x) + select(...)`, which fuses with the rest of the sum
//!
//! (`BULLET_BUCKET_DOT=0` keeps the dense GEMMs for the last two)
//!
//! The point is less the arithmetic saved than what it allows: these kernels read `x` with any
//! dtype, so when they are its only readers `HalfIntermediates` stores it as F16, halving the bytes
//! written by its producer and read by both kernels, while the weights and gradients stay F32. The
//! dense GEMMs would have needed an F16 gradient for that. `BULLET_BUCKET_MM=0` turns it off.

use std::{collections::BTreeMap, sync::atomic::AtomicUsize};

use bullet_compiler::{
    ir::NodeId,
    tensor::{
        DType, IRTrace, OpType, TType, TValue, TensorIR, TensorOp, f16,
        operation::{CABinary, CABinaryOp, Matmul, MatrixLayout, Select, SelectPad},
        transform::{IRTransform, eliminate::EliminateUnusedOperations, modify::AddOperation},
    },
};

use crate::{
    kernel::KernelSrc,
    runtime::{DeviceProps, Dialect, Dim3},
};

/// Positions per block of the forward kernel.
const TILE: usize = 128;
/// Positions per block of the weight gradient kernel.
const TILE_W: usize = 128;
/// Threads of the forward kernel.
const THREADS: usize = 256;
/// Bucket indices a lane of the sort kernel loads at a time.
const SORT_BATCH: usize = 16;

fn enabled(props: &DeviceProps) -> bool {
    props.dialect() == Dialect::CudaHip
        && !props.is_rocm()
        && std::env::var("BULLET_BUCKET_MM").map_or(true, |v| v != "0")
}

/// Shapes the kernels handle: `rows` outputs per bucket, `k` inputs per position.
fn supported(k: usize, rows: usize, buckets: usize) -> bool {
    rows.is_power_of_two()
        && (2..=32).contains(&rows)
        && (1..=16).contains(&buckets)
        && k.is_multiple_of(128)
        && k <= 4096
        && forward_smem(k, rows).max(grad_w_smem(k, rows)) <= 99 * 1024
}

fn forward_smem(k: usize, rows: usize) -> usize {
    rows * (k + 4) * 4
}

fn grad_w_smem(k: usize, rows: usize) -> usize {
    (TILE_W * (rows + 1) * 4).max(rows * (k + 1) * 4)
}

/// Layout of the [`BucketSort`] output: tile counts, the two tile lists, then the permutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SortLayout {
    batch: usize,
    buckets: usize,
}

impl SortLayout {
    /// Upper bound on the number of tiles of `tile` positions with each tile in a single bucket.
    fn max_tiles(&self, tile: usize) -> usize {
        self.batch / tile + self.buckets
    }

    fn tiles(&self) -> usize {
        4
    }

    fn tiles_w(&self) -> usize {
        self.tiles() + 3 * self.max_tiles(TILE)
    }

    fn perm(&self) -> usize {
        self.tiles_w() + 3 * self.max_tiles(TILE_W)
    }

    fn size(&self) -> usize {
        self.perm() + self.batch
    }
}

/// Groups the positions of a batch by bucket: `[tiles, tiles_w, 0, 0, tile list, tile_w list, perm]`
/// where a tile is `(start in perm, count, bucket)`, positions keeping their order within a bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketSort {
    layout: SortLayout,
}

impl BucketSort {
    fn sort(&self, indices: &[i32]) -> Vec<i32> {
        let SortLayout { batch, buckets } = self.layout;
        let mut out = vec![0; self.layout.size()];
        let mut start = 0;
        let (mut tiles, mut tiles_w) = (0, 0);
        let mut perm = Vec::with_capacity(batch);

        for b in 0..buckets {
            let members = (0..batch).filter(|&p| indices[p].clamp(0, buckets as i32 - 1) as usize == b);
            perm.extend(members.map(|p| p as i32));
            let count = perm.len() - start;

            for (tile, list, n) in
                [(TILE, self.layout.tiles(), &mut tiles), (TILE_W, self.layout.tiles_w(), &mut tiles_w)]
            {
                for o in (0..count).step_by(tile) {
                    let at = list + 3 * *n;
                    out[at..at + 3].copy_from_slice(&[(start + o) as i32, tile.min(count - o) as i32, b as i32]);
                    *n += 1;
                }
            }

            start += count;
        }

        out[0] = tiles as i32;
        out[1] = tiles_w as i32;
        out[self.layout.perm()..].copy_from_slice(&perm);
        out
    }

    fn source(&self, name: &str) -> String {
        let SortLayout { batch, buckets } = self.layout;
        // each warp ranks a contiguous chunk with ballots, keeping positions in order within a bucket;
        // the bucket indices of a chunk are read SORT_BATCH loads per lane at a time
        let chunk = batch.div_ceil(32);
        format!(
            r#"extern "C" __global__ void __launch_bounds__(1024) {name}(const int* __restrict__ idx, int* __restrict__ out) {{
    __shared__ int cnt[32][{buckets}];
    __shared__ int base[{buckets}];
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
    const int lo = min({batch}, wp * {chunk}), hi = min({batch}, lo + {chunk});
    const unsigned lt = (1u << lane) - 1;
    int mine = 0;
    for (int b0 = lo; b0 < hi; b0 += 32 * {SORT_BATCH}) {{
        int bk[{SORT_BATCH}];
        #pragma unroll
        for (int it = 0; it < {SORT_BATCH}; it++) {{
            const int p = b0 + 32 * it + lane;
            bk[it] = p < hi ? min(max(idx[p], 0), {buckets} - 1) : -1;
        }}
        #pragma unroll
        for (int it = 0; it < {SORT_BATCH}; it++) {{
            #pragma unroll
            for (int bb = 0; bb < {buckets}; bb++) {{
                const unsigned m = __ballot_sync(0xffffffff, bk[it] == bb);
                if (lane == bb) mine += __popc(m);
            }}
        }}
    }}
    if (lane < {buckets}) cnt[wp][lane] = mine;
    __syncthreads();
    if (t < {buckets}) {{
        int s = 0;
        for (int i = 0; i < 32; i++) {{
            const int v = cnt[i][t];
            cnt[i][t] = s;
            s += v;
        }}
        base[t] = s;
    }}
    __syncthreads();
    if (t == 0) {{
        int s = 0, nf = 0, nw = 0;
        int* tf = out + {tiles};
        int* tw = out + {tiles_w};
        for (int b = 0; b < {buckets}; b++) {{
            const int n = base[b];
            for (int o = 0; o < n; o += {TILE}) {{
                tf[3 * nf] = s + o; tf[3 * nf + 1] = min({TILE}, n - o); tf[3 * nf + 2] = b; nf++;
            }}
            for (int o = 0; o < n; o += {TILE_W}) {{
                tw[3 * nw] = s + o; tw[3 * nw + 1] = min({TILE_W}, n - o); tw[3 * nw + 2] = b; nw++;
            }}
            base[b] = s;
            s += n;
        }}
        out[0] = nf;
        out[1] = nw;
    }}
    __syncthreads();
    int* perm = out + {perm};
    int off = lane < {buckets} ? base[lane] + cnt[wp][lane] : 0;
    for (int b0 = lo; b0 < hi; b0 += 32 * {SORT_BATCH}) {{
        int bk[{SORT_BATCH}];
        #pragma unroll
        for (int it = 0; it < {SORT_BATCH}; it++) {{
            const int p = b0 + 32 * it + lane;
            bk[it] = p < hi ? min(max(idx[p], 0), {buckets} - 1) : -1;
        }}
        #pragma unroll
        for (int it = 0; it < {SORT_BATCH}; it++) {{
            #pragma unroll
            for (int bb = 0; bb < {buckets}; bb++) {{
                const unsigned m = __ballot_sync(0xffffffff, bk[it] == bb);
                const int o = __shfl_sync(0xffffffff, off, bb);
                if (bk[it] == bb) perm[o + __popc(m & lt)] = b0 + 32 * it + lane;
                if (lane == bb) off += __popc(m);
            }}
        }}
    }}
}}
"#,
            tiles = self.layout.tiles(),
            tiles_w = self.layout.tiles_w(),
            perm = self.layout.perm(),
        )
    }
}

impl OpType for BucketSort {
    fn opname(&self) -> String {
        format!("gpu.bucket_sort<{}, {}>", self.layout.batch, self.layout.buckets)
    }

    fn inputs(&self) -> Vec<TType> {
        vec![TType::new(self.layout.batch, DType::I32)]
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.layout.size(), DType::I32)]
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let (TValue::I32(indices), TValue::I32(out)) = (inputs[0], &mut outputs[0]) else { return false };
        *out = self.sort(indices);
        true
    }
}

/// Shape shared by the forward and weight gradient ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BucketShape {
    batch: usize,
    k: usize,
    rows: usize,
    buckets: usize,
    /// dtype of the input `x`
    x: DType,
}

impl BucketShape {
    fn m(&self) -> usize {
        self.rows * self.buckets
    }

    fn layout(&self) -> SortLayout {
        SortLayout { batch: self.batch, buckets: self.buckets }
    }

    fn x_values(x: &TValue) -> Option<Vec<f32>> {
        match x {
            TValue::F32(x) => Some(x.clone()),
            TValue::F16(x) => Some(x.iter().map(|v| v.to_f32()).collect()),
            _ => None,
        }
    }

    fn bucket(&self, index: i32) -> usize {
        index.clamp(0, self.buckets as i32 - 1) as usize
    }

    fn x_type(&self) -> &'static str {
        if self.x == DType::F16 { "unsigned short" } else { "float" }
    }

    /// `load4(p)`: four consecutive elements of `x` as a `float4`.
    fn load4(&self) -> &'static str {
        if self.x == DType::F16 {
            r#"__device__ __forceinline__ float bk_h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ float4 load4(const unsigned short* p) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    return make_float4(bk_h2f((unsigned short)(v.x & 0xffff)), bk_h2f((unsigned short)(v.x >> 16)),
                       bk_h2f((unsigned short)(v.y & 0xffff)), bk_h2f((unsigned short)(v.y >> 16)));
}
"#
        } else {
            "__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }\n"
        }
    }
}

/// CUDA that sums each of the 32 values `a[]` of a warp over its 32 lanes, leaving the sum of value
/// `row` in `a[0]`: each round sends half of the remaining sums to the lane across bit `h`, the
/// lane's bit picking which half it keeps.
fn transpose_reduce() -> String {
    let mut code = String::from("        int row = 0;\n");
    let mut h = 16;
    while h >= 1 {
        code += &format!("        {{\n            const bool up = lane & {h};\n");
        for j in 0..h {
            code += &format!(
                "            {{ const float s = up ? a[{j}] : a[{}], k = up ? a[{}] : a[{j}]; a[{j}] = k + __shfl_xor_sync(0xffffffff, s, {h}); }}\n",
                j + h,
                j + h
            );
        }
        code += "            row = 2 * row + (up ? 1 : 0);\n        }\n";
        h /= 2;
    }
    code
}

/// `y(rows x batch) = w[bucket rows](rows x k) . x(k x batch)`, with `w` the `(rows * buckets) x k`
/// column-major weights and `x` column-major: the `select` of a dense matmul.
///
/// Inputs: `w`, `x`, bucket indices, [`BucketSort`] of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketMatmul {
    shape: BucketShape,
}

impl BucketMatmul {
    pub(crate) fn x_dtype(&self) -> DType {
        self.shape.x
    }

    pub(crate) fn with_x_dtype(&self, x: DType) -> Self {
        Self { shape: BucketShape { x, ..self.shape } }
    }

    /// Positions a warp computes at once, so that a lane holds 32 sums.
    fn positions(&self) -> usize {
        32 / self.shape.rows
    }

    /// Chunks of 128 inputs whose `x` a lane loads before the arithmetic.
    fn chunk(&self) -> usize {
        let (j, p) = (self.shape.k / 128, self.positions());
        (1..=j).rev().find(|&c| j.is_multiple_of(c) && p * c <= 12).unwrap_or(1)
    }

    fn source(&self, name: &str) -> String {
        let BucketShape { k, rows, .. } = self.shape;
        let (m, ld) = (self.shape.m(), k + 4);
        let xt = self.shape.x_type();
        let load4 = self.shape.load4();
        let layout = self.shape.layout();
        let (tiles, perm) = (layout.tiles(), layout.perm());
        let warps = THREADS / 32;
        let (p, j, ch) = (self.positions(), k / 128, self.chunk());
        let reduce = transpose_reduce();
        format!(
            r#"{load4}
extern "C" __global__ void __launch_bounds__({THREADS}) {name}(const float* __restrict__ w, const {xt}* __restrict__ x,
        const int* __restrict__ idx, const int* __restrict__ srt, float* __restrict__ y) {{
    extern __shared__ float wsm[];
    if (blockIdx.x >= srt[0]) return;
    const int* tile = srt + {tiles} + 3 * blockIdx.x;
    const int start = tile[0], count = tile[1], b = tile[2];
    const int* perm = srt + {perm};
    for (int i = threadIdx.x; i < {rows} * {k}; i += {THREADS}) {{
        const int r = i % {rows}, c = i / {rows};
        wsm[r * {ld} + c] = w[(size_t)c * {m} + b * {rows} + r];
    }}
    __syncthreads();
    const int lane = threadIdx.x & 31;
    // {p} positions at a time share each read of the weights; their {rows} sums each make 32 per lane
    for (int i0 = (threadIdx.x >> 5) * {p}; i0 < count; i0 += {warps} * {p}) {{
        int p[{p}];
        #pragma unroll
        for (int q = 0; q < {p}; q++) p[q] = i0 + q < count ? perm[start + i0 + q] : -1;
        float a[32];
        #pragma unroll
        for (int t = 0; t < 32; t++) a[t] = 0.0f;
        #pragma unroll 1
        for (int j0 = 0; j0 < {j}; j0 += {ch}) {{
            float4 v[{p}][{ch}];
            #pragma unroll
            for (int q = 0; q < {p}; q++) {{
                #pragma unroll
                for (int jj = 0; jj < {ch}; jj++)
                    v[q][jj] = p[q] >= 0 ? load4(x + (size_t)p[q] * {k} + 128 * (j0 + jj) + 4 * lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }}
            #pragma unroll
            for (int jj = 0; jj < {ch}; jj++) {{
                const int c = 128 * (j0 + jj) + 4 * lane;
                #pragma unroll
                for (int r = 0; r < {rows}; r++) {{
                    const float4 u = *reinterpret_cast<const float4*>(wsm + r * {ld} + c);
                    #pragma unroll
                    for (int q = 0; q < {p}; q++)
                        a[q * {rows} + r] += u.x * v[q][jj].x + u.y * v[q][jj].y + u.z * v[q][jj].z + u.w * v[q][jj].w;
                }}
            }}
        }}
{reduce}        int pq = -1;
        #pragma unroll
        for (int q = 0; q < {p}; q++) pq = q == row / {rows} ? p[q] : pq;
        if (pq >= 0) y[(size_t)pq * {rows} + row % {rows}] = a[0];
    }}
}}
"#
        )
    }
}

impl OpType for BucketMatmul {
    fn opname(&self) -> String {
        let BucketShape { batch, k, rows, buckets, x } = self.shape;
        format!("gpu.bucket_matmul<{batch}, {rows}x{buckets}, {k}, {x:?}>")
    }

    fn inputs(&self) -> Vec<TType> {
        let s = self.shape;
        vec![
            TType::new(s.m() * s.k, DType::F32),
            TType::new(s.k * s.batch, s.x),
            TType::new(s.batch, DType::I32),
            TType::new(s.layout().size(), DType::I32),
        ]
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.shape.rows * self.shape.batch, DType::F32)]
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let s = self.shape;
        let (TValue::F32(w), Some(x), TValue::I32(idx)) = (inputs[0], BucketShape::x_values(inputs[1]), inputs[2])
        else {
            return false;
        };
        let TValue::F32(y) = &mut outputs[0] else { return false };

        for p in 0..s.batch {
            let b = s.bucket(idx[p]);
            for r in 0..s.rows {
                y[p * s.rows + r] = (0..s.k).map(|c| w[c * s.m() + b * s.rows + r] * x[p * s.k + c]).sum();
            }
        }

        true
    }
}

/// `dw((rows * buckets) x k) = selectpad(g) . x^T`: each position's `rows` gradients `g` times its
/// inputs `x`, accumulated into the rows of its bucket.
///
/// Inputs: `g`, `x`, bucket indices, [`BucketSort`] of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketMatmulGradW {
    shape: BucketShape,
}

impl BucketMatmulGradW {
    pub(crate) fn x_dtype(&self) -> DType {
        self.shape.x
    }

    pub(crate) fn with_x_dtype(&self, x: DType) -> Self {
        Self { shape: BucketShape { x, ..self.shape } }
    }

    fn threads(&self) -> usize {
        self.shape.k / 4
    }

    fn smem(&self) -> usize {
        grad_w_smem(self.shape.k, self.shape.rows)
    }

    fn source(&self, name: &str) -> String {
        let BucketShape { k, rows, .. } = self.shape;
        let (m, ldr) = (self.shape.m(), k + 1);
        let xt = self.shape.x_type();
        let load4 = self.shape.load4();
        let layout = self.shape.layout();
        let (tiles_w, perm) = (layout.tiles_w(), layout.perm());
        let threads = self.threads();
        format!(
            r#"{load4}
extern "C" __global__ void __launch_bounds__({threads}) {name}(const float* __restrict__ g, const {xt}* __restrict__ x,
        const int* __restrict__ idx, const int* __restrict__ srt, float* __restrict__ dw) {{
    extern __shared__ float sm[];
    float* dsm = sm;
    int* psm = reinterpret_cast<int*>(sm + {TILE_W} * {rows});
    if (blockIdx.x >= srt[1]) return;
    const int* tile = srt + {tiles_w} + 3 * blockIdx.x;
    const int start = tile[0], count = tile[1], b = tile[2];
    const int* perm = srt + {perm};
    for (int i = threadIdx.x; i < count * {rows}; i += {threads}) {{
        const int p = perm[start + i / {rows}];
        dsm[i] = g[(size_t)p * {rows} + i % {rows}];
        if (i % {rows} == 0) psm[i / {rows}] = p;
    }}
    __syncthreads();
    const int c = 4 * threadIdx.x;
    float acc[{rows}][4];
    #pragma unroll
    for (int r = 0; r < {rows}; r++) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < count; i++) {{
        const float4 v = load4(x + (size_t)psm[i] * {k} + c);
        #pragma unroll
        for (int r = 0; r < {rows}; r++) {{
            const float d = dsm[i * {rows} + r];
            acc[r][0] += d * v.x;
            acc[r][1] += d * v.y;
            acc[r][2] += d * v.z;
            acc[r][3] += d * v.w;
        }}
    }}
    // stage the sums so that a warp's atomics hit consecutive rows of a column, not 32 columns
    __syncthreads();
    float* red = sm;
    #pragma unroll
    for (int r = 0; r < {rows}; r++) {{
        #pragma unroll
        for (int j = 0; j < 4; j++) red[r * {ldr} + c + j] = acc[r][j];
    }}
    __syncthreads();
    for (int i = threadIdx.x; i < {rows} * {k}; i += {threads}) {{
        const int cc = i / {rows}, r = i % {rows};
        atomicAdd(dw + (size_t)cc * {m} + b * {rows} + r, red[r * {ldr} + cc]);
    }}
}}
"#
        )
    }
}

impl OpType for BucketMatmulGradW {
    fn opname(&self) -> String {
        let BucketShape { batch, k, rows, buckets, x } = self.shape;
        format!("gpu.bucket_matmul_grad_w<{batch}, {rows}x{buckets}, {k}, {x:?}>")
    }

    fn inputs(&self) -> Vec<TType> {
        let s = self.shape;
        vec![
            TType::new(s.rows * s.batch, DType::F32),
            TType::new(s.k * s.batch, s.x),
            TType::new(s.batch, DType::I32),
            TType::new(s.layout().size(), DType::I32),
        ]
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.shape.m() * self.shape.k, DType::F32)]
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let s = self.shape;
        let (TValue::F32(g), Some(x), TValue::I32(idx)) = (inputs[0], BucketShape::x_values(inputs[1]), inputs[2])
        else {
            return false;
        };
        let TValue::F32(dw) = &mut outputs[0] else { return false };

        dw.iter_mut().for_each(|v| *v = 0.0);
        for p in 0..s.batch {
            let b = s.bucket(idx[p]);
            for c in 0..s.k {
                for r in 0..s.rows {
                    dw[c * s.m() + b * s.rows + r] += g[p * s.rows + r] * x[p * s.k + c];
                }
            }
        }

        true
    }
}

/// Layout of the weights [`BucketDotMatmul`] reads (`PointwiseOp::BucketDot`): for bucket `b`, each
/// group of `per` consecutive reduced indices `e` (`per = 16 / bytes` of `ty`: one 16-byte load) and
/// each output `o`, the `per` values together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DotLayout {
    buckets: usize,
    /// Reduced indices per output.
    red: usize,
    /// Outputs per position.
    out: usize,
    ty: DType,
}

impl DotLayout {
    fn per(&self) -> usize {
        16 / self.ty.bytes()
    }

    fn index(&self, b: usize, e: usize, o: usize) -> usize {
        let per = self.per();
        ((b * (self.red / per) + e / per) * self.out + o) * per + e % per
    }

    fn size(&self) -> usize {
        self.buckets * self.red * self.out
    }
}

/// An `m x k` column-major `w` (`m = buckets * rows`) packed into a [`DotLayout`], reducing over the
/// rows of a bucket for the input gradient (`transpose`), over the columns for the forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketPackW {
    layout: DotLayout,
    transpose: bool,
}

impl BucketPackW {
    fn new(k: usize, rows: usize, buckets: usize, ty: DType, transpose: bool) -> Self {
        let (red, out) = if transpose { (rows, k) } else { (k, rows) };
        Self { layout: DotLayout { buckets, red, out, ty }, transpose }
    }

    /// `(rows, k)`
    fn dims(&self) -> (usize, usize) {
        let DotLayout { red, out, .. } = self.layout;
        if self.transpose { (red, out) } else { (out, red) }
    }

    fn source(&self, name: &str) -> String {
        let DotLayout { buckets, red, out, ty } = self.layout;
        let per = self.layout.per();
        let (rows, _) = self.dims();
        let m = buckets * rows;
        let (r, c) = if self.transpose { ("e", "o") } else { ("o", "e") };
        let (out_ty, store) = if ty == DType::F16 {
            (
                "unsigned short",
                "unsigned short h;\n    asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(v));\n    wt[t] = h;",
            )
        } else {
            ("float", "wt[t] = v;")
        };
        format!(
            r#"extern "C" __global__ void {name}(const float* __restrict__ w, {out_ty}* __restrict__ wt) {{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= {total}) return;
    const int o = (t / {per}) % {out}, q = t / ({per} * {out});
    const int b = q / {groups}, e = (q % {groups}) * {per} + t % {per};
    const float v = w[{c} * {m} + b * {rows} + {r}];
    {store}
}}
"#,
            total = self.layout.size(),
            groups = red / per,
        )
    }
}

impl OpType for BucketPackW {
    fn opname(&self) -> String {
        let DotLayout { buckets, red, out, ty } = self.layout;
        format!("gpu.bucket_pack_w<{buckets}, {red}, {out}, {ty:?}, {}>", self.transpose)
    }

    fn inputs(&self) -> Vec<TType> {
        vec![TType::new(self.layout.size(), DType::F32)]
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.layout.size(), self.layout.ty)]
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let TValue::F32(w) = inputs[0] else { return false };
        let l = self.layout;
        let (rows, _) = self.dims();
        let m = l.buckets * rows;
        let mut packed = vec![0.0; l.size()];
        for b in 0..l.buckets {
            for e in 0..l.red {
                for o in 0..l.out {
                    let (r, c) = if self.transpose { (e, o) } else { (o, e) };
                    packed[l.index(b, e, o)] = w[c * m + b * rows + r];
                }
            }
        }
        *outputs[0] = match l.ty {
            DType::F16 => TValue::F16(packed.into_iter().map(f16::from_f32).collect()),
            _ => TValue::F32(packed),
        };
        true
    }
}

/// `y[p * out + o] = sum_e w(b, e, o) * x[p * red + e]` with `b` the bucket of `p` and `w` packed by
/// [`BucketPackW`]: `matmul(w^T, selectpad(g))` (input gradient), or `select(matmul(w, x))` for few
/// inputs. Lowered by the pointwise codegen (`PointwiseOp::BucketDot`), so it fuses into its
/// neighbours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketDotMatmul {
    batch: usize,
    layout: DotLayout,
}

impl BucketDotMatmul {
    /// `(batch, out, red, buckets)`
    pub(crate) fn dims(&self) -> (usize, usize, usize, usize) {
        let DotLayout { buckets, red, out, .. } = self.layout;
        (self.batch, out, red, buckets)
    }
}

impl OpType for BucketDotMatmul {
    fn opname(&self) -> String {
        let DotLayout { buckets, red, out, ty } = self.layout;
        format!("gpu.bucket_dot_matmul<{}, {buckets}, {red}, {out}, {ty:?}>", self.batch)
    }

    fn inputs(&self) -> Vec<TType> {
        let l = self.layout;
        vec![TType::new(l.size(), l.ty), TType::new(l.red * self.batch, DType::F32), TType::new(self.batch, DType::I32)]
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.layout.out * self.batch, DType::F32)]
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let l = self.layout;
        let (Some(w), TValue::F32(x), TValue::I32(idx)) = (BucketShape::x_values(inputs[0]), inputs[1], inputs[2])
        else {
            return false;
        };
        let TValue::F32(y) = &mut outputs[0] else { return false };

        for p in 0..self.batch {
            let b = idx[p].clamp(0, l.buckets as i32 - 1) as usize;
            for o in 0..l.out {
                let mut acc = 0.0;
                for e in 0..l.red {
                    acc += w[l.index(b, e, o)] * x[p * l.red + e];
                }
                y[p * l.out + o] = acc;
            }
        }

        true
    }
}

/// Weights type for [`BucketDotMatmul`] reducing over `red`: F16 (a 16-byte load holds 8 values
/// instead of 4) rounds the weights like the TF32 GEMM it replaces, so only when that is allowed.
fn dot_type(red: usize) -> Option<DType> {
    let tf32 = std::env::var("BULLET_TF32").map_or(true, |v| v != "0");
    if tf32 && red.is_multiple_of(8) {
        Some(DType::F16)
    } else {
        red.is_multiple_of(4).then_some(DType::F32)
    }
}

/// `BULLET_BUCKET_DOT=0` keeps the dense GEMMs that [`BucketDotMatmul`] replaces.
fn dot_enabled() -> bool {
    std::env::var("BULLET_BUCKET_DOT").map_or(true, |v| v != "0")
}

/// Shapes [`BucketDotMatmul`] handles.
fn dot_supported(rows: usize, buckets: usize) -> bool {
    rows.is_power_of_two() && rows <= 32 && (1..=16).contains(&buckets)
}

/// Most inputs for which a forward goes through [`BucketDotMatmul`] (each output sums them all in one
/// thread) when they are too few for [`BucketMatmul`].
const DOT_MAX_K: usize = 64;

/// Rewrites selected dense matmuls into bucket kernels, see the module docs.
#[derive(Clone, Debug)]
pub struct BucketMatmuls(pub DeviceProps);

/// The summands of `node` through additions that nothing else reads.
fn summands(ir: &TensorIR, node: NodeId, out: &mut Vec<NodeId>) -> Result<(), IRTrace> {
    if let Some(add) = ir.parent_op::<CABinaryOp>(node)?
        && add.op() == CABinary::Add
        && ir.get_node(node)?.children() == 1
    {
        let inputs = ir.get_op(ir.get_parent_op(node)?)?.inputs().to_vec();
        for input in inputs {
            summands(ir, input, out)?;
        }
    } else {
        out.push(node);
    }

    Ok(())
}

impl BucketMatmuls {
    fn sort_for(
        ir: &mut TensorIR,
        sorts: &mut BTreeMap<NodeId, NodeId>,
        idx: NodeId,
        layout: SortLayout,
    ) -> Result<NodeId, IRTrace> {
        if let Some(&sort) = sorts.get(&idx) {
            return Ok(sort);
        }

        let sort = ir.add_op([idx], Ok::<_, IRTrace>(BucketSort { layout }))?[0];
        sorts.insert(idx, sort);
        Ok(sort)
    }

    /// `select(matmul(w, x) + ...)` → `bucket_matmul(w, x) + select(...)`
    fn forward(ir: &mut TensorIR, sorts: &mut BTreeMap<NodeId, NodeId>) -> Result<(), IRTrace> {
        let dot = dot_enabled();
        for op in ir.operations() {
            let Some(&select) = op.data().downcast::<Select>() else { continue };
            let [input, idx] = op.inputs()[..] else { continue };
            let (batch, m, buckets) = (select.batch.get(), select.inner.get(), select.divisor.get());
            if select.dtype != DType::F32 || ir.get_node(input)?.children() != 1 {
                continue;
            }
            let rows = m / buckets;

            let mut terms = Vec::new();
            summands(ir, input, &mut terms)?;

            // (w, x, k, weights type if through a dot) of each summand that is a suitable matmul
            let mut matmuls = Vec::new();
            for &term in &terms {
                let found = match ir.parent_op::<Matmul>(term)? {
                    Some(&mm) if ir.get_node(term)?.children() == 1 => {
                        let k = mm.lhs.cols.get();
                        let lhs = MatrixLayout { rows: m.into(), cols: k.into(), col_mjr: true };
                        let rhs = MatrixLayout { rows: k.into(), cols: batch.into(), col_mjr: true };
                        let fits = mm.dtype == DType::F32 && mm.batch.get() == 1 && mm.lhs == lhs && mm.rhs == rhs;
                        let [w, x] = ir.get_op(ir.get_parent_op(term)?)?.inputs()[..] else { unreachable!() };
                        if !fits {
                            None
                        } else if supported(k, rows, buckets) {
                            Some((w, x, k, None))
                        } else if dot && k <= DOT_MAX_K && dot_supported(rows, buckets) {
                            dot_type(k).map(|ty| (w, x, k, Some(ty)))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                matmuls.push(found);
            }

            if matmuls.iter().all(Option::is_none) {
                continue;
            }

            let sort = if matmuls.iter().any(|f| matches!(f, Some((.., None)))) {
                Some(Self::sort_for(ir, sorts, idx, SortLayout { batch, buckets })?)
            } else {
                None
            };

            let mut sum = None;
            for (&term, found) in terms.iter().zip(matmuls) {
                let node = match found {
                    Some((w, x, k, None)) => {
                        let shape = BucketShape { batch, k, rows, buckets, x: DType::F32 };
                        ir.add_op([w, x, idx, sort.unwrap()], Ok::<_, IRTrace>(BucketMatmul { shape }))?[0]
                    }
                    Some((w, x, k, Some(ty))) => {
                        let pack = BucketPackW::new(k, rows, buckets, ty, false);
                        let packed = ir.add_op([w], Ok::<_, IRTrace>(pack))?[0];
                        ir.add_op([packed, x, idx], Ok::<_, IRTrace>(BucketDotMatmul { batch, layout: pack.layout }))?
                            [0]
                    }
                    None => ir.add_op([term, idx], Ok::<_, IRTrace>(select))?[0],
                };
                sum = Some(match sum {
                    Some(acc) => ir.add_binary(acc, node, CABinary::Add)?,
                    None => node,
                });
            }

            ir.swap_outputs(sum.unwrap(), op.outputs()[0])?;
            ir.remove_op(op.id())?;
        }

        Ok(())
    }

    /// `matmul(selectpad(g), x^T)` → `bucket_matmul_grad_w(g, x)`
    fn grad_w(ir: &mut TensorIR, sorts: &mut BTreeMap<NodeId, NodeId>) -> Result<(), IRTrace> {
        for op in ir.operations() {
            let Some(&mm) = op.data().downcast::<Matmul>() else { continue };
            let [lhs, x] = op.inputs()[..] else { continue };
            let Some(&pad) = ir.parent_op::<SelectPad>(lhs)? else { continue };
            let (batch, m, buckets) = (pad.batch.get(), pad.inner.get(), pad.divisor.get());
            let (rows, k) = (m / buckets, mm.rhs.cols.get());

            let lhs_layout = MatrixLayout { rows: m.into(), cols: batch.into(), col_mjr: true };
            let rhs_layout = MatrixLayout { rows: batch.into(), cols: k.into(), col_mjr: false };
            if pad.dtype != DType::F32
                || mm.dtype != DType::F32
                || mm.batch.get() != 1
                || mm.lhs != lhs_layout
                || mm.rhs != rhs_layout
                || !supported(k, rows, buckets)
            {
                continue;
            }

            let [g, idx] = ir.get_op(ir.get_parent_op(lhs)?)?.inputs()[..] else { continue };
            let sort = Self::sort_for(ir, sorts, idx, SortLayout { batch, buckets })?;
            let shape = BucketShape { batch, k, rows, buckets, x: DType::F32 };
            ir.replace_operation(op.id(), [g, x, idx, sort], BucketMatmulGradW { shape })?;
        }

        Ok(())
    }
}

impl BucketMatmuls {
    /// `matmul(w^T, selectpad(g))` → `bucket_dot_matmul(pack(w), g)`
    fn grad_x(ir: &mut TensorIR) -> Result<(), IRTrace> {
        if !dot_enabled() {
            return Ok(());
        }

        for op in ir.operations() {
            let Some(&mm) = op.data().downcast::<Matmul>() else { continue };
            let [w, rhs] = op.inputs()[..] else { continue };
            let Some(&pad) = ir.parent_op::<SelectPad>(rhs)? else { continue };
            let (batch, m, buckets) = (pad.batch.get(), pad.inner.get(), pad.divisor.get());
            let (rows, k) = (m / buckets, mm.lhs.rows.get());

            let lhs_layout = MatrixLayout { rows: k.into(), cols: m.into(), col_mjr: false };
            let rhs_layout = MatrixLayout { rows: m.into(), cols: batch.into(), col_mjr: true };
            if pad.dtype != DType::F32
                || mm.dtype != DType::F32
                || mm.batch.get() != 1
                || mm.lhs != lhs_layout
                || mm.rhs != rhs_layout
                // no shared memory nor tiling over `k`: any `k`, e.g. the 16 inputs of an L2
                || !dot_supported(rows, buckets)
            {
                continue;
            }
            let Some(ty) = dot_type(rows) else { continue };

            let [g, idx] = ir.get_op(ir.get_parent_op(rhs)?)?.inputs()[..] else { continue };
            let pack = BucketPackW::new(k, rows, buckets, ty, true);
            let wt = ir.add_op([w], Ok::<_, IRTrace>(pack))?[0];
            ir.replace_operation(op.id(), [wt, g, idx], BucketDotMatmul { batch, layout: pack.layout })?;
        }

        Ok(())
    }
}

impl IRTransform for BucketMatmuls {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        if !enabled(&self.0) {
            return Ok(());
        }

        let mut sorts = BTreeMap::new();
        Self::forward(ir, &mut sorts)?;
        Self::grad_w(ir, &mut sorts)?;
        Self::grad_x(ir)?;
        ir.transform(EliminateUnusedOperations)
    }
}

/// Lowers the bucket ops to kernels.
#[derive(Clone, Debug)]
pub struct CodegenBuckets;

impl IRTransform for CodegenBuckets {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let name = |kind: &str| format!("bucket_{kind}{}", COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        let grid = |blocks: usize| Dim3 { x: blocks as u32, y: 1, z: 1 };

        for op in ir.operations() {
            let data = op.data();
            let args = (0..op.inputs().len()).map(|i| (i, true)).chain([(0, false)]).collect::<Vec<_>>();

            // SAFETY: each kernel only touches its input and output buffers within their types
            let src = if let Some(sort) = data.downcast::<BucketSort>() {
                let name = name("sort");
                unsafe {
                    KernelSrc::new(
                        data.inputs(),
                        data.outputs(),
                        name.clone(),
                        sort.source(&name),
                        args,
                        Default::default(),
                        grid(1),
                        1024,
                        0,
                    )
                }
            } else if let Some(fwd) = data.downcast::<BucketMatmul>() {
                let name = name("fwd");
                let BucketShape { k, rows, .. } = fwd.shape;
                let blocks = fwd.shape.layout().max_tiles(TILE);
                let smem = forward_smem(k, rows) as u32;
                unsafe {
                    KernelSrc::new(
                        data.inputs(),
                        data.outputs(),
                        name.clone(),
                        fwd.source(&name),
                        args,
                        Default::default(),
                        grid(blocks),
                        THREADS as u32,
                        smem,
                    )
                }
            } else if let Some(tr) = data.downcast::<BucketPackW>() {
                let name = name("pack_w");
                unsafe {
                    KernelSrc::new(
                        data.inputs(),
                        data.outputs(),
                        name.clone(),
                        tr.source(&name),
                        args,
                        Default::default(),
                        grid(tr.layout.size().div_ceil(256)),
                        256,
                        0,
                    )
                }
            } else if let Some(grad) = data.downcast::<BucketMatmulGradW>() {
                let name = name("grad_w");
                let blocks = grad.shape.layout().max_tiles(TILE_W);
                unsafe {
                    KernelSrc::new(
                        data.inputs(),
                        data.outputs(),
                        name.clone(),
                        grad.source(&name),
                        args,
                        [0].into(),
                        grid(blocks),
                        grad.threads() as u32,
                        grad.smem() as u32,
                    )
                }
            } else {
                continue;
            };

            ir.replace_op(op.id(), AddOperation::new(op.inputs(), Ok(TensorOp::new(src))))?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use bullet_compiler::tensor::TValue;
    use std::collections::BTreeMap;

    use super::*;
    use crate::runtime::DeviceProps;

    struct Case {
        batch: usize,
        k: usize,
        rows: usize,
        buckets: usize,
    }

    /// Forward `select(matmul(w, x1) + matmul(w2, x2) + broadcast(bias))`, weight gradients
    /// `matmul(selectpad(g), x1^T)`, `matmul(selectpad(g), x2^T)` and input gradients
    /// `matmul(w1^T, selectpad(g))`, `matmul(w2^T, selectpad(g))`, like an L1 on two halves.
    fn build(c: &Case) -> (TensorIR, BTreeMap<NodeId, TValue>) {
        let Case { batch, k, rows, buckets } = *c;
        let m = rows * buckets;
        let mut ir = TensorIR::default();
        let w1 = ir.add_input(TType::new(m * k, DType::F32));
        let w2 = ir.add_input(TType::new(m * k, DType::F32));
        let x1 = ir.add_input(TType::new(k * batch, DType::F32));
        let x2 = ir.add_input(TType::new(k * batch, DType::F32));
        let bias = ir.add_input(TType::new(m, DType::F32));
        let idx = ir.add_input(TType::new(batch, DType::I32));
        let g = ir.add_input(TType::new(rows * batch, DType::F32));

        let lhs = MatrixLayout { rows: m.into(), cols: k.into(), col_mjr: true };
        let rhs = MatrixLayout { rows: k.into(), cols: batch.into(), col_mjr: true };
        let mm1 = ir.add_op([w1, x1], Matmul::new(DType::F32, 1, lhs, rhs)).unwrap()[0];
        let mm2 = ir.add_op([w2, x2], Matmul::new(DType::F32, 1, lhs, rhs)).unwrap()[0];
        let b = ir.add_broadcast(bias, [m], 0, batch).unwrap();
        let sum = ir.add_binary(mm1, mm2, CABinary::Add).unwrap();
        let sum = ir.add_binary(sum, b, CABinary::Add).unwrap();
        let select = Select { dtype: DType::F32, batch: batch.into(), inner: m.into(), divisor: buckets.into() };
        let y = ir.add_op([sum, idx], Ok::<_, IRTrace>(select)).unwrap()[0];

        let pad = SelectPad { dtype: DType::F32, batch: batch.into(), inner: m.into(), divisor: buckets.into() };
        let gp = ir.add_op([g, idx], Ok::<_, IRTrace>(pad)).unwrap()[0];
        let glhs = MatrixLayout { rows: m.into(), cols: batch.into(), col_mjr: true };
        let grhs = MatrixLayout { rows: batch.into(), cols: k.into(), col_mjr: false };
        let dw1 = ir.add_op([gp, x1], Matmul::new(DType::F32, 1, glhs, grhs)).unwrap()[0];
        let dw2 = ir.add_op([gp, x2], Matmul::new(DType::F32, 1, glhs, grhs)).unwrap()[0];
        let xlhs = MatrixLayout { rows: k.into(), cols: m.into(), col_mjr: false };
        let dx1 = ir.add_op([w1, gp], Matmul::new(DType::F32, 1, xlhs, glhs)).unwrap()[0];
        let dx2 = ir.add_op([w2, gp], Matmul::new(DType::F32, 1, xlhs, glhs)).unwrap()[0];
        // consumed like the feature transformer backward does
        let dx = ir.add_binary(dx1, x1, CABinary::Mul).unwrap();
        let dx = ir.add_binary(dx, dx2, CABinary::Add).unwrap();

        for out in [y, dw1, dw2, dx] {
            ir.register_output(out);
        }

        // small integers: exact sums in any order, so CPU and GPU agree exactly
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n) as i64
        };
        let mut ints =
            |n: usize, range: u64| TValue::F32((0..n).map(|_| (next(range) - range as i64 / 2) as f32).collect());
        let inputs = BTreeMap::from([
            (w1, ints(m * k, 7)),
            (w2, ints(m * k, 7)),
            (x1, ints(k * batch, 5)),
            (x2, ints(k * batch, 5)),
            (bias, ints(m, 9)),
            (g, ints(rows * batch, 5)),
            // skewed buckets, some empty
            (idx, TValue::I32((0..batch).map(|_| [0, 1, 1, 2, 2, 2, 3][next(7) as usize] % buckets as i32).collect())),
        ]);

        (ir, inputs)
    }

    fn count<T: OpType>(ir: &TensorIR) -> usize {
        ir.operations().iter().filter(|op| op.data().downcast::<T>().is_some()).count()
    }

    #[test]
    fn rewrite_matches_dense() {
        let case = Case { batch: 300, k: 256, rows: 16, buckets: 4 };
        let (mut ir, inputs) = build(&case);
        let expected = ir.evaluate(inputs.clone()).unwrap().unwrap();

        let cuda = DeviceProps::testing(Dialect::CudaHip, Some(32), false);
        ir.transform(BucketMatmuls(cuda)).unwrap();
        ir.check_valid().unwrap();
        assert_eq!(count::<BucketMatmul>(&ir), 2);
        assert_eq!(count::<BucketMatmulGradW>(&ir), 2);
        assert_eq!(count::<BucketDotMatmul>(&ir), 2);
        assert_eq!(count::<BucketPackW>(&ir), 2);
        assert_eq!(count::<BucketSort>(&ir), 1);
        assert_eq!(count::<Matmul>(&ir), 0);

        assert_eq!(ir.evaluate(inputs).unwrap().unwrap(), expected);
    }

    /// Inputs too few for the forward and weight gradient kernels (an L2): the forward and the input
    /// gradients through dots, the weight gradients stay dense.
    #[test]
    fn small_layers_go_through_dots() {
        let case = Case { batch: 300, k: 16, rows: 32, buckets: 8 };
        let (mut ir, inputs) = build(&case);
        let expected = ir.evaluate(inputs.clone()).unwrap().unwrap();

        ir.transform(BucketMatmuls(DeviceProps::testing(Dialect::CudaHip, Some(32), false))).unwrap();
        ir.check_valid().unwrap();
        assert_eq!(count::<BucketDotMatmul>(&ir), 4);
        assert_eq!(count::<BucketSort>(&ir), 0);
        assert_eq!(count::<Matmul>(&ir), 2);

        assert_eq!(ir.evaluate(inputs).unwrap().unwrap(), expected);
    }

    #[test]
    fn leaves_unsupported_shapes_and_devices() {
        for (case, props) in [
            (Case { batch: 64, k: 256, rows: 12, buckets: 4 }, DeviceProps::testing(Dialect::CudaHip, Some(32), false)),
            (
                Case { batch: 64, k: 256, rows: 16, buckets: 20 },
                DeviceProps::testing(Dialect::CudaHip, Some(32), false),
            ),
            (Case { batch: 64, k: 256, rows: 16, buckets: 4 }, DeviceProps::testing(Dialect::CudaHip, Some(64), true)),
            (Case { batch: 64, k: 256, rows: 16, buckets: 4 }, DeviceProps::testing(Dialect::Msl, Some(32), false)),
        ] {
            let (mut ir, _) = build(&case);
            ir.transform(BucketMatmuls(props)).unwrap();
            assert_eq!(count::<Matmul>(&ir), 6);
        }
    }

    #[test]
    fn sort_groups_by_bucket_in_order() {
        let sort = BucketSort { layout: SortLayout { batch: 300, buckets: 3 } };
        let idx = (0..300).map(|p| [2, 0, 0, 1][p % 4]).collect::<Vec<i32>>();
        let out = sort.sort(&idx);
        let perm = &out[sort.layout.perm()..];
        let idx = &idx;
        let expect = [0, 1, 2].iter().flat_map(|&b| (0..300).filter(move |&p| idx[p] == b)).collect::<Vec<_>>();
        assert_eq!(perm, expect.iter().map(|&p| p as i32).collect::<Vec<_>>());
        // 150 / 75 / 75 positions: 2 + 1 + 1 tiles of 128
        assert_eq!(out[0], 4);
        assert_eq!(&out[4..10], &[0, 128, 0, 128, 22, 0]);
    }

    /// Full pipeline on the device against the CPU, including the sort kernel.
    #[cfg(feature = "cuda")]
    #[test]
    fn matches_cpu() {
        use crate::{
            buffer::Buffer,
            function::Function,
            runtime::{Device, cuda::Cuda},
        };

        let device = Device::<Cuda>::new(0).unwrap();
        let stream = device.new_stream().unwrap();

        for case in [
            Case { batch: 1000, k: 256, rows: 16, buckets: 8 },
            Case { batch: 777, k: 384, rows: 32, buckets: 3 },
            Case { batch: 513, k: 768, rows: 8, buckets: 16 },
            // several index loads per lane in the sort
            Case { batch: 20000, k: 128, rows: 2, buckets: 16 },
            // forward and input gradients through dots, dense weight gradients
            Case { batch: 1000, k: 16, rows: 32, buckets: 8 },
        ] {
            let (ir, inputs) = build(&case);
            let expected = ir.evaluate(inputs.clone()).unwrap().unwrap();

            let mut func = Function::new(device.clone(), ir).unwrap();
            func.prealloc().unwrap();

            let mut bufs = BTreeMap::new();
            for (id, value) in inputs {
                bufs.insert(id, Buffer::from_host(&device, &value).unwrap());
            }
            for (&id, value) in &expected {
                bufs.insert(id, Buffer::zeroed(&device, DType::F32, value.size()).unwrap());
            }

            func.execute(stream.clone(), &bufs).unwrap().value().unwrap();

            for (id, value) in &expected {
                assert_eq!(&bufs[id].to_host().unwrap(), value, "{id:?} rows {}", case.rows);
            }
        }
    }
}
