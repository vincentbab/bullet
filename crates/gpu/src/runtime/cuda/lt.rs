//! cuBLAS state of one [`crate::runtime::Blas`] on CUDA.
//!
//! GEMMs go through cuBLASLt, with the algorithm of its first heuristic choice picked once per
//! shape: for the long-reduction GEMMs of weight gradients (e.g. 128x512 summed over a batch of
//! 16384) it is several times faster than what `cublasSgemm` picks. The computation stays FP32;
//! only the summation order can differ. `cublasSgemm` remains the fallback when cuBLASLt has no
//! algorithm for a shape, for batched GEMMs, and for everything with `BULLET_CUBLASLT=0`.
//!
//! By default cuBLASLt may round the inputs to TF32 (10-bit mantissa) on the tensor cores,
//! accumulating in FP32; `BULLET_TF32=0` keeps full FP32 inputs.

#![allow(non_camel_case_types)]

use std::{
    collections::{HashMap, hash_map::Entry},
    ffi::{c_int, c_void},
    ptr,
    sync::{
        Mutex,
        atomic::{AtomicPtr, Ordering},
    },
};

use super::{CudaError, CudaResult, error, raw::*};
use crate::runtime::bindings::GemmConfig;

const WORKSPACE_BYTES: usize = 32 << 20;

const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_COMPUTE_32F_FAST_TF32: c_int = 77;
const CUDA_R_32F: c_int = 0;
const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
/// `CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_{A,B,C,D}_BYTES`
const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT: [c_int; 4] = [5, 6, 7, 8];

type cublasLtHandle = *mut Opaque;
type cublasLtMatmulDesc = *mut Opaque;
type cublasLtMatrixLayout = *mut Opaque;
type cublasLtMatmulPreference = *mut Opaque;

#[repr(C)]
#[derive(Clone, Copy)]
struct cublasLtMatmulAlgo {
    data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct cublasLtMatmulHeuristicResult {
    algo: cublasLtMatmulAlgo,
    workspace_size: usize,
    state: cublasStatus,
    waves_count: f32,
    reserved: [c_int; 4],
}

unsafe extern "C" {
    fn cublasLtCreate(handle: *mut cublasLtHandle) -> cublasStatus;
    fn cublasLtDestroy(handle: cublasLtHandle) -> cublasStatus;
    fn cublasLtMatmulDescCreate(desc: *mut cublasLtMatmulDesc, compute: c_int, scale: c_int) -> cublasStatus;
    fn cublasLtMatmulDescDestroy(desc: cublasLtMatmulDesc) -> cublasStatus;
    fn cublasLtMatmulDescSetAttribute(
        desc: cublasLtMatmulDesc,
        attr: c_int,
        buf: *const c_void,
        size: usize,
    ) -> cublasStatus;
    fn cublasLtMatrixLayoutCreate(
        layout: *mut cublasLtMatrixLayout,
        ty: c_int,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> cublasStatus;
    fn cublasLtMatrixLayoutDestroy(layout: cublasLtMatrixLayout) -> cublasStatus;
    fn cublasLtMatmulPreferenceCreate(pref: *mut cublasLtMatmulPreference) -> cublasStatus;
    fn cublasLtMatmulPreferenceDestroy(pref: cublasLtMatmulPreference) -> cublasStatus;
    fn cublasLtMatmulPreferenceSetAttribute(
        pref: cublasLtMatmulPreference,
        attr: c_int,
        buf: *const c_void,
        size: usize,
    ) -> cublasStatus;
    #[allow(clippy::too_many_arguments)]
    fn cublasLtMatmulAlgoGetHeuristic(
        handle: cublasLtHandle,
        desc: cublasLtMatmulDesc,
        a: cublasLtMatrixLayout,
        b: cublasLtMatrixLayout,
        c: cublasLtMatrixLayout,
        d: cublasLtMatrixLayout,
        pref: cublasLtMatmulPreference,
        requested: c_int,
        results: *mut cublasLtMatmulHeuristicResult,
        returned: *mut c_int,
    ) -> cublasStatus;
    #[allow(clippy::too_many_arguments)]
    fn cublasLtMatmul(
        handle: cublasLtHandle,
        desc: cublasLtMatmulDesc,
        alpha: *const c_void,
        a: *const c_void,
        a_desc: cublasLtMatrixLayout,
        b: *const c_void,
        b_desc: cublasLtMatrixLayout,
        beta: *const c_void,
        c: *const c_void,
        c_desc: cublasLtMatrixLayout,
        d: *mut c_void,
        d_desc: cublasLtMatrixLayout,
        algo: *const cublasLtMatmulAlgo,
        workspace: *mut c_void,
        workspace_size: usize,
        stream: CUstream,
    ) -> cublasStatus;
}

/// What a plan depends on: the shape and layouts, whether C is read, and the alignment of the
/// pointers, which restricts the algorithms that may be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PlanKey {
    row_mjr_a: bool,
    row_mjr_b: bool,
    m: c_int,
    n: c_int,
    k: c_int,
    beta_zero: bool,
    align: [u32; 3],
}

/// Descriptors and algorithm for one GEMM shape.
struct Plan {
    desc: cublasLtMatmulDesc,
    layouts: [cublasLtMatrixLayout; 3],
    algo: cublasLtMatmulAlgo,
}

impl Drop for Plan {
    fn drop(&mut self) {
        unsafe {
            for &layout in &self.layouts {
                if !layout.is_null() {
                    cublasLtMatrixLayoutDestroy(layout);
                }
            }

            if !self.desc.is_null() {
                cublasLtMatmulDescDestroy(self.desc);
            }
        }
    }
}

struct Lt {
    handle: cublasLtHandle,
    workspace: CUdeviceptr,
    /// `None` when cuBLASLt offers no algorithm for the shape.
    plans: Mutex<HashMap<PlanKey, Option<Plan>>>,
}

pub struct CudaBlas {
    pub(super) handle: cublasHandle,
    lt: Option<Lt>,
    stream: AtomicPtr<Opaque>,
}

fn enabled() -> bool {
    std::env::var("BULLET_CUBLASLT").map_or(true, |v| v != "0")
}

fn compute_type() -> c_int {
    if std::env::var("BULLET_TF32").map_or(true, |v| v != "0") {
        CUBLAS_COMPUTE_32F_FAST_TF32
    } else {
        CUBLAS_COMPUTE_32F
    }
}

/// Largest power of two dividing `ptr`, capped at the 256 bytes cuBLASLt assumes by default.
fn alignment(ptr: CUdeviceptr) -> u32 {
    1 << ptr.trailing_zeros().min(8)
}

impl CudaBlas {
    /// ### Safety
    ///
    /// Call with the context of the device the handle is for current.
    pub unsafe fn create() -> Result<*mut Self, CudaError> {
        unsafe {
            let mut handle = cublasHandle::default();
            error::blas(cublasCreate_v2(&mut handle))?;

            let lt = if enabled() {
                let mut lt = ptr::null_mut();
                error::blas(cublasLtCreate(&mut lt))?;

                let mut workspace = CUdeviceptr::default();
                if let Err(e) = error::driver(cuMemAlloc_v2(&mut workspace, WORKSPACE_BYTES)) {
                    cublasLtDestroy(lt);
                    cublasDestroy_v2(handle);
                    return Err(e);
                }

                Some(Lt { handle: lt, workspace, plans: Mutex::default() })
            } else {
                None
            };

            Ok(Box::into_raw(Box::new(Self { handle, lt, stream: AtomicPtr::new(ptr::null_mut()) })))
        }
    }

    /// ### Safety
    ///
    /// `this` comes from [`CudaBlas::create`], is not used afterwards, and the context of its
    /// device is current.
    pub unsafe fn destroy(this: *mut Self) -> CudaResult {
        unsafe {
            let this = Box::from_raw(this);

            if let Some(lt) = this.lt {
                drop(lt.plans);
                error::driver(cuMemFree_v2(lt.workspace))?;
                error::blas(cublasLtDestroy(lt.handle))?;
            }

            error::blas(cublasDestroy_v2(this.handle))
        }
    }

    /// ### Safety
    ///
    /// `stream` is a valid stream of the handle's device.
    pub unsafe fn set_stream(&self, stream: CUstream) -> CudaResult {
        self.stream.store(stream, Ordering::Relaxed);

        unsafe {
            error::blas(cublasSetStream_v2(self.handle, stream))?;

            // setting the stream resets cuBLAS to its own workspace pool, which allocates and so
            // cannot be captured into a graph; GEMMs of one handle run one after another on its
            // stream, so cuBLAS and cuBLASLt can share the workspace
            if let Some(lt) = &self.lt {
                error::blas(cublasSetWorkspace_v2(self.handle, lt.workspace as *mut c_void, WORKSPACE_BYTES))?;
            }

            Ok(())
        }
    }

    /// Queue the GEMM through cuBLASLt on the handle's stream, returning whether it did: if not,
    /// the caller must use `cublasSgemm` instead.
    ///
    /// ### Safety
    ///
    /// Same as `cublasSgemm` with column-major C and leading dimensions as tight as possible.
    /// The workspace is shared by every GEMM of this handle, so its GEMMs must not run
    /// concurrently on different streams.
    pub unsafe fn lt_gemm(
        &self,
        cfg: GemmConfig,
        a: CUdeviceptr,
        b: CUdeviceptr,
        c: CUdeviceptr,
    ) -> Result<bool, CudaError> {
        let Some(lt) = &self.lt else { return Ok(false) };

        let key = PlanKey {
            row_mjr_a: cfg.row_mjr_a,
            row_mjr_b: cfg.row_mjr_b,
            m: cfg.m,
            n: cfg.n,
            k: cfg.k,
            beta_zero: cfg.beta == 0.0,
            align: [alignment(a), alignment(b), alignment(c)],
        };

        let mut plans = lt.plans.lock().unwrap();
        let plan = match plans.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(unsafe { Self::plan(lt.handle, key)? }),
        };

        let Some(plan) = plan else { return Ok(false) };
        let [la, lb, lc] = plan.layouts;

        unsafe {
            error::blas(cublasLtMatmul(
                lt.handle,
                plan.desc,
                (&raw const cfg.alpha).cast(),
                a as *const c_void,
                la,
                b as *const c_void,
                lb,
                (&raw const cfg.beta).cast(),
                c as *const c_void,
                lc,
                c as *mut c_void,
                lc,
                &plan.algo,
                lt.workspace as *mut c_void,
                WORKSPACE_BYTES,
                self.stream.load(Ordering::Relaxed),
            ))?;
        }

        Ok(true)
    }

    unsafe fn plan(handle: cublasLtHandle, key: PlanKey) -> Result<Option<Plan>, CudaError> {
        let PlanKey { row_mjr_a, row_mjr_b, m, n, k, align, .. } = key;
        let mut plan =
            Plan { desc: ptr::null_mut(), layouts: [ptr::null_mut(); 3], algo: cublasLtMatmulAlgo { data: [0; 8] } };

        unsafe {
            error::blas(cublasLtMatmulDescCreate(&mut plan.desc, compute_type(), CUDA_R_32F))?;

            let set = |attr, op: cublasOperation| {
                let op = op as i32;
                error::blas(cublasLtMatmulDescSetAttribute(plan.desc, attr, (&raw const op).cast(), size_of::<i32>()))
            };
            set(CUBLASLT_MATMUL_DESC_TRANSA, row_mjr_a.into())?;
            set(CUBLASLT_MATMUL_DESC_TRANSB, row_mjr_b.into())?;

            // stored (rows, cols), column-major, as cublasSgemm sees them
            let stored = |transposed: bool, rows: c_int, cols: c_int| {
                if transposed { (cols, rows) } else { (rows, cols) }
            };
            let dims = [stored(row_mjr_a, m, k), stored(row_mjr_b, k, n), (m, n)];

            for (layout, (rows, cols)) in plan.layouts.iter_mut().zip(dims) {
                error::blas(cublasLtMatrixLayoutCreate(layout, CUDA_R_32F, rows as u64, cols as u64, rows.into()))?;
            }

            let mut pref = ptr::null_mut();
            error::blas(cublasLtMatmulPreferenceCreate(&mut pref))?;

            let mut result = std::mem::zeroed::<cublasLtMatmulHeuristicResult>();
            let mut returned = 0;

            let status = (|| {
                let workspace = WORKSPACE_BYTES as u64;
                error::blas(cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&raw const workspace).cast(),
                    size_of::<u64>(),
                ))?;

                // C is also D
                for (attr, bytes) in
                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT.into_iter().zip([align[0], align[1], align[2], align[2]])
                {
                    error::blas(cublasLtMatmulPreferenceSetAttribute(
                        pref,
                        attr,
                        (&raw const bytes).cast(),
                        size_of::<u32>(),
                    ))?;
                }

                // an unsupported shape is reported as an error status, and is handled by falling back
                let _ = cublasLtMatmulAlgoGetHeuristic(
                    handle,
                    plan.desc,
                    plan.layouts[0],
                    plan.layouts[1],
                    plan.layouts[2],
                    plan.layouts[2],
                    pref,
                    1,
                    &mut result,
                    &mut returned,
                );

                Ok::<_, CudaError>(())
            })();

            cublasLtMatmulPreferenceDestroy(pref);
            status?;

            if returned < 1 || result.state != 0 {
                return Ok(None);
            }

            plan.algo = result.algo;
        }

        Ok(Some(plan))
    }
}
