//! Portable C99 CPU and Apple Metal GPU host runtime for Laminate (`.lam` / `.lay`) kernels.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

use serde::Deserialize;

pub mod ffi {
    use std::ffi::{c_char, c_void};

    pub const LAM_RUST_ABI_VERSION: u32 = 1;

    #[repr(C)]
    pub struct LamRustBundleDesc {
        pub abi_version: u32,
        pub struct_size: u32,
        pub bundle_name: *const c_char,
        pub manifest_json: *const c_char,
        pub metal_source: *const c_char,

        pub call_c: Option<
            unsafe extern "C" fn(
                kernel_index: u32,
                dims: *const i32,
                in_bufs: *const *const c_void,
                in_vals: *const *const c_void,
                out_bufs: *const *mut c_void,
                out_vals: *const *mut c_void,
                fault_bits: *mut u32,
            ) -> i32,
        >,

        pub call_c_fwd: Option<
            unsafe extern "C" fn(
                kernel_index: u32,
                dims: *const i32,
                in_bufs: *const *const c_void,
                in_vals: *const *const c_void,
                out_bufs: *const *mut c_void,
                out_vals: *const *mut c_void,
                cpu_tape_out: *mut *mut c_void,
                fault_bits: *mut u32,
            ) -> i32,
        >,

        pub call_c_bwd: Option<
            unsafe extern "C" fn(
                kernel_index: u32,
                cpu_tape: *mut c_void,
                cot_bufs: *const *const c_void,
                cot_vals: *const *const c_void,
                grad_bufs: *const *mut c_void,
                grad_vals: *const *mut c_void,
                fault_bits: *mut u32,
            ) -> i32,
        >,

        pub destroy_c_tape: Option<unsafe extern "C" fn(kernel_index: u32, cpu_tape: *mut c_void)>,

        pub create_metal_scratch: Option<unsafe extern "C" fn(mtl_device: *mut c_void) -> *mut c_void>,
        pub destroy_metal_scratch: Option<unsafe extern "C" fn(scratch: *mut c_void)>,

        pub encode_metal: Option<
            unsafe extern "C" fn(
                kernel_index: u32,
                mtl_device: *mut c_void,
                mtl_queue: *mut c_void,
                cb_io: *mut *mut c_void,
                enc_io: *mut *mut c_void,
                host_mtl_buf: *mut c_void,
                host_offset: usize,
                fault_mtl_buf: *mut c_void,
                scratch: *mut c_void,
                psos: *const *const c_void,
                dims: *const i32,
                in_bufs: *const *const c_void,
                in_vals: *const *const c_void,
                out_bufs: *const *mut c_void,
                out_vals: *const *mut c_void,
            ) -> i32,
        >,

        pub encode_metal_fwd: Option<
            unsafe extern "C" fn(
                kernel_index: u32,
                mtl_device: *mut c_void,
                mtl_queue: *mut c_void,
                cb_io: *mut *mut c_void,
                enc_io: *mut *mut c_void,
                host_mtl_buf: *mut c_void,
                host_offset: usize,
                fault_mtl_buf: *mut c_void,
                scratch: *mut c_void,
                psos: *const *const c_void,
                dims: *const i32,
                in_bufs: *const *const c_void,
                in_vals: *const *const c_void,
                out_bufs: *const *mut c_void,
                out_vals: *const *mut c_void,
                metal_tape_out: *mut *mut c_void,
            ) -> i32,
        >,

        pub encode_metal_bwd: Option<
            unsafe extern "C" fn(
                kernel_index: u32,
                mtl_device: *mut c_void,
                mtl_queue: *mut c_void,
                cb_io: *mut *mut c_void,
                enc_io: *mut *mut c_void,
                host_mtl_buf: *mut c_void,
                host_offset: usize,
                fault_mtl_buf: *mut c_void,
                scratch: *mut c_void,
                psos: *const *const c_void,
                metal_tape: *mut c_void,
                cot_bufs: *const *const c_void,
                cot_vals: *const *const c_void,
                grad_bufs: *const *mut c_void,
                grad_vals: *const *mut c_void,
            ) -> i32,
        >,

        pub destroy_metal_tape: Option<unsafe extern "C" fn(kernel_index: u32, metal_tape: *mut c_void)>,

        pub metal_preamble: *const c_char,
        pub metal_chunk_count: u32,
        pub metal_chunks: *const *const c_char,
        pub stage_chunk_indices: *const i32,
    }
}

#[cfg(target_os = "macos")]
mod metal_ffi {
    use super::ffi::LamRustBundleDesc;
    use std::ffi::{c_char, c_void};

    #[repr(C)]
    pub struct LamRtMetalDevice {
        _priv: [u8; 0],
    }
    #[repr(C)]
    pub struct LamRtMetalBuf {
        _priv: [u8; 0],
    }
    #[repr(C)]
    pub struct LamRtMetalBundle {
        _priv: [u8; 0],
    }

    unsafe extern "C" {
        pub fn lam_rt_metal_device_create(err_buf: *mut c_char, err_cap: usize) -> *mut LamRtMetalDevice;
        pub fn lam_rt_metal_device_name(d: *const LamRtMetalDevice) -> *const c_char;
        pub fn lam_rt_metal_device_destroy(d: *mut LamRtMetalDevice);

        pub fn lam_rt_metal_buf_alloc(d: *mut LamRtMetalDevice, byte_len: usize) -> *mut LamRtMetalBuf;
        pub fn lam_rt_metal_buf_host_ptr(mb: *const LamRtMetalBuf) -> *mut c_void;
        pub fn lam_rt_metal_buf_id(mb: *const LamRtMetalBuf) -> *mut c_void;
        pub fn lam_rt_metal_buf_free(mb: *mut LamRtMetalBuf);

        pub fn lam_rt_metal_bundle_create(
            d: *mut LamRtMetalDevice,
            desc: *const LamRustBundleDesc,
            n_stages: i32,
            stage_names: *const *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut LamRtMetalBundle;
        pub fn lam_rt_metal_ensure_psos(
            mb: *mut LamRtMetalBundle,
            pso_indices: *const i32,
            count: i32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
        pub fn lam_rt_metal_bundle_destroy(mb: *mut LamRtMetalBundle);

        pub fn lam_rt_metal_call_primal(
            mb: *mut LamRtMetalBundle,
            kernel_index: u32,
            dims: *const i32,
            in_mtl_bufs: *const *const c_void,
            in_vals: *const *const c_void,
            out_mtl_bufs: *const *mut c_void,
            host_bytes: usize,
            n_out_vals: i32,
            out_vals: *const *mut c_void,
            out_val_offsets: *const usize,
            out_val_bytes: *const usize,
            fault_bits: *mut u32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn lam_rt_metal_call_fwd(
            mb: *mut LamRtMetalBundle,
            kernel_index: u32,
            dims: *const i32,
            in_mtl_bufs: *const *const c_void,
            in_vals: *const *const c_void,
            out_mtl_bufs: *const *mut c_void,
            fwd_host_bytes: usize,
            n_primal_vals: i32,
            primal_vals: *const *mut c_void,
            primal_val_offsets: *const usize,
            primal_val_bytes: *const usize,
            metal_tape_out: *mut *mut c_void,
            fault_bits: *mut u32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;

        pub fn lam_rt_metal_call_bwd(
            mb: *mut LamRtMetalBundle,
            kernel_index: u32,
            metal_tape: *mut c_void,
            cot_mtl_bufs: *const *const c_void,
            cot_vals: *const *const c_void,
            grad_mtl_bufs: *const *mut c_void,
            bwd_host_bytes: usize,
            n_grad_vals: i32,
            grad_vals: *const *mut c_void,
            grad_val_offsets: *const usize,
            grad_val_bytes: *const usize,
            fault_bits: *mut u32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> i32;
    }
}

/// Marker trait for plain-old-data value types valid for all zeroed bit patterns in unified CPU/GPU memory.
///
/// # Safety
/// Implementors must have `#[repr(C)]` or primitive layout with no uninitialized padding hazards on zeroing,
/// no pointers/references, and no `Drop` glue.
pub unsafe trait PodValue: Copy + Send + Sync + 'static {}

unsafe impl PodValue for u8 {}
unsafe impl PodValue for i8 {}
unsafe impl PodValue for u16 {}
unsafe impl PodValue for i16 {}
unsafe impl PodValue for u32 {}
unsafe impl PodValue for i32 {}
unsafe impl PodValue for u64 {}
unsafe impl PodValue for i64 {}
unsafe impl PodValue for f32 {}
unsafe impl PodValue for f64 {}
unsafe impl<T: PodValue, const N: usize> PodValue for [T; N] {}

/// ABI-safe 1-byte boolean matching Laminate's `Bool` (`uint8_t` / Metal `uchar`).
#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct LamBool(pub u8);

unsafe impl PodValue for LamBool {}

impl LamBool {
    pub const FALSE: Self = Self(0);
    pub const TRUE: Self = Self(1);

    #[inline]
    pub const fn as_bool(self) -> bool {
        self.0 != 0
    }
}

impl From<bool> for LamBool {
    #[inline]
    fn from(v: bool) -> Self {
        Self(u8::from(v))
    }
}

impl From<LamBool> for bool {
    #[inline]
    fn from(v: LamBool) -> Self {
        v.0 != 0
    }
}

impl fmt::Debug for LamBool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.as_bool(), f)
    }
}

/// Laminate numerical fault bitmask (`DIV_ZERO`, `DOMAIN`, `NONFINITE`, `OOB`, `NOCONVERGE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FaultBits(pub u32);

impl FaultBits {
    pub const DIV_ZERO: u32 = 1 << 0;
    pub const DOMAIN: u32 = 1 << 1;
    pub const NONFINITE: u32 = 1 << 2;
    pub const OOB: u32 = 1 << 3;
    pub const NOCONVERGE: u32 = 1 << 4;

    #[inline]
    pub const fn is_ok(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Display for FaultBits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 0 {
            return write!(f, "OK (0x0)");
        }
        let mut names = Vec::new();
        if self.0 & Self::DIV_ZERO != 0 {
            names.push("DIV_ZERO");
        }
        if self.0 & Self::DOMAIN != 0 {
            names.push("DOMAIN");
        }
        if self.0 & Self::NONFINITE != 0 {
            names.push("NONFINITE");
        }
        if self.0 & Self::OOB != 0 {
            names.push("OOB");
        }
        if self.0 & Self::NOCONVERGE != 0 {
            names.push("NOCONVERGE");
        }
        write!(f, "{} (0x{:x})", names.join(" | "), self.0)
    }
}

#[derive(Debug)]
pub enum LamError {
    InvalidDimension {
        name: &'static str,
        value: usize,
    },
    BufferLengthMismatch {
        kernel: &'static str,
        param: &'static str,
        expected: usize,
        actual: usize,
    },
    KernelFault {
        kernel: String,
        bits: FaultBits,
    },
    BackendUnavailable(String),
    RuntimeFailure {
        kernel: String,
        code: i32,
        detail: String,
    },
    AllocationFailed {
        bytes: usize,
    },
    ReinterpretMismatch {
        src_bytes: usize,
        dst_elem_bytes: usize,
    },
}

impl fmt::Display for LamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension { name, value } => {
                write!(f, "dimension `{name}` = {value} exceeds i32::MAX")
            }
            Self::BufferLengthMismatch {
                kernel,
                param,
                expected,
                actual,
            } => write!(
                f,
                "{kernel}: buffer `{param}` expected {expected} elements, got {actual}"
            ),
            Self::KernelFault { kernel, bits } => {
                write!(f, "{kernel} flagged numerical fault: {bits}")
            }
            Self::BackendUnavailable(msg) => write!(f, "backend unavailable: {msg}"),
            Self::RuntimeFailure {
                kernel,
                code,
                detail,
            } => {
                if detail.is_empty() {
                    write!(f, "{kernel} failed with status code {code}")
                } else {
                    write!(f, "{kernel} failed (code={code}): {detail}")
                }
            }
            Self::AllocationFailed { bytes } => {
                write!(f, "failed allocating {bytes}-byte device buffer")
            }
            Self::ReinterpretMismatch {
                src_bytes,
                dst_elem_bytes,
            } => write!(
                f,
                "cannot reinterpret {src_bytes}-byte buffer into {dst_elem_bytes}-byte elements"
            ),
        }
    }
}

impl std::error::Error for LamError {}

/// Requested execution backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    /// Prefer Apple Metal GPU on macOS when available, otherwise portable C99 CPU.
    #[default]
    Auto,
    /// Require Apple Metal GPU.
    Metal,
    /// Portable C99 multi-threaded CPU execution.
    Cpu,
}

/// Active execution backend bound to a [`Runtime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveBackend {
    Metal,
    Cpu,
}

impl fmt::Display for ActiveBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metal => write!(f, "metal"),
            Self::Cpu => write!(f, "cpu"),
        }
    }
}

struct RuntimeInner {
    active: ActiveBackend,
    device_name: String,
    #[cfg(target_os = "macos")]
    metal_dev: Option<NonNull<metal_ffi::LamRtMetalDevice>>,
}

unsafe impl Send for RuntimeInner {}
unsafe impl Sync for RuntimeInner {}

impl Drop for RuntimeInner {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(dev) = self.metal_dev.take() {
            unsafe { metal_ffi::lam_rt_metal_device_destroy(dev.as_ptr()) };
        }
    }
}

/// Shared execution context owning the active GPU/CPU device and buffer allocator.
#[derive(Clone)]
pub struct Runtime {
    inner: Arc<RuntimeInner>,
}

impl Runtime {
    pub fn new(backend: Backend) -> Result<Self, LamError> {
        match backend {
            Backend::Cpu => Ok(Self {
                inner: Arc::new(RuntimeInner {
                    active: ActiveBackend::Cpu,
                    device_name: "C99 CPU".to_string(),
                    #[cfg(target_os = "macos")]
                    metal_dev: None,
                }),
            }),
            Backend::Metal => Self::init_metal_required(),
            Backend::Auto => match Self::init_metal_required() {
                Ok(rt) => Ok(rt),
                Err(_) => Self::new(Backend::Cpu),
            },
        }
    }

    fn init_metal_required() -> Result<Self, LamError> {
        #[cfg(target_os = "macos")]
        {
            let mut err_buf = [0 as c_char; 512];
            let ptr = unsafe {
                metal_ffi::lam_rt_metal_device_create(err_buf.as_mut_ptr(), err_buf.len())
            };
            if let Some(nn) = NonNull::new(ptr) {
                let name = unsafe {
                    CStr::from_ptr(metal_ffi::lam_rt_metal_device_name(nn.as_ptr()))
                        .to_string_lossy()
                        .into_owned()
                };
                return Ok(Self {
                    inner: Arc::new(RuntimeInner {
                        active: ActiveBackend::Metal,
                        device_name: name,
                        metal_dev: Some(nn),
                    }),
                });
            }
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            Err(LamError::BackendUnavailable(if msg.is_empty() {
                "Metal GPU unavailable".to_string()
            } else {
                msg
            }))
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err(LamError::BackendUnavailable(
                "Apple Metal backend is only available on macOS".to_string(),
            ))
        }
    }

    #[inline]
    pub fn backend(&self) -> ActiveBackend {
        self.inner.active
    }

    #[inline]
    pub fn device_name(&self) -> &str {
        &self.inner.device_name
    }

    pub fn alloc_raw(&self, byte_len: usize, align: usize) -> Result<RawBuffer, LamError> {
        let alloc_bytes = byte_len.max(16);
        let align = align.max(64);
        #[cfg(target_os = "macos")]
        if let Some(dev) = self.inner.metal_dev {
            let mb = unsafe { metal_ffi::lam_rt_metal_buf_alloc(dev.as_ptr(), alloc_bytes) };
            let nn = NonNull::new(mb).ok_or(LamError::AllocationFailed { bytes: byte_len })?;
            let host_ptr =
                NonNull::new(unsafe { metal_ffi::lam_rt_metal_buf_host_ptr(nn.as_ptr()) as *mut u8 })
                    .ok_or(LamError::AllocationFailed { bytes: byte_len })?;
            return Ok(RawBuffer {
                _rt: self.inner.clone(),
                byte_len,
                host_ptr,
                storage: BufferStorage::Metal(nn),
            });
        }

        let layout = Layout::from_size_align(alloc_bytes, align)
            .map_err(|_| LamError::AllocationFailed { bytes: byte_len })?;
        let ptr = unsafe { alloc_zeroed(layout) };
        let host_ptr = NonNull::new(ptr).ok_or(LamError::AllocationFailed { bytes: byte_len })?;
        Ok(RawBuffer {
            _rt: self.inner.clone(),
            byte_len,
            host_ptr,
            storage: BufferStorage::Host { layout },
        })
    }

    pub fn alloc_zeroed<T: PodValue>(&self, len: usize) -> Result<Buffer<T>, LamError> {
        let elem = std::mem::size_of::<T>();
        let byte_len = elem
            .checked_mul(len)
            .ok_or(LamError::AllocationFailed { bytes: usize::MAX })?;
        let raw = self.alloc_raw(byte_len, std::mem::align_of::<T>())?;
        Ok(Buffer {
            raw,
            len,
            _marker: PhantomData,
        })
    }

    pub fn buffer_from_slice<T: PodValue>(&self, data: &[T]) -> Result<Buffer<T>, LamError> {
        let mut buf = self.alloc_zeroed::<T>(data.len())?;
        if !data.is_empty() && std::mem::size_of::<T>() > 0 {
            buf.as_mut_slice().copy_from_slice(data);
        }
        Ok(buf)
    }

    /// Loads a statically linked `-target rust` bundle descriptor into this [`Runtime`].
    ///
    /// # Safety
    /// `desc` must point to a valid, `'static` [`ffi::LamRustBundleDesc`] emitted by `lam compile -target rust`.
    pub unsafe fn load_static_bundle(
        &self,
        desc: *const ffi::LamRustBundleDesc,
    ) -> Result<LoadedBundle, LamError> {
        if desc.is_null() {
            return Err(LamError::RuntimeFailure {
                kernel: "<bundle>".to_string(),
                code: -1,
                detail: "null LamRustBundleDesc pointer".to_string(),
            });
        }
        let d = unsafe { &*desc };
        if d.abi_version != ffi::LAM_RUST_ABI_VERSION
            || (d.struct_size as usize) < std::mem::size_of::<ffi::LamRustBundleDesc>()
        {
            return Err(LamError::RuntimeFailure {
                kernel: "<bundle>".to_string(),
                code: -1,
                detail: format!(
                    "LamRustBundleDesc ABI mismatch (version={}, size={})",
                    d.abi_version, d.struct_size
                ),
            });
        }
        let manifest_str = unsafe { CStr::from_ptr(d.manifest_json) }
            .to_str()
            .map_err(|e| LamError::RuntimeFailure {
                kernel: "<bundle>".to_string(),
                code: -1,
                detail: format!("invalid UTF-8 manifest_json: {e}"),
            })?;
        let mf: ManifestDoc =
            serde_json::from_str(manifest_str).map_err(|e| LamError::RuntimeFailure {
                kernel: "<bundle>".to_string(),
                code: -1,
                detail: format!("malformed manifest_json: {e}"),
            })?;

        let stage_idx_map: HashMap<&str, i32> = mf
            .all_stage_names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i as i32))
            .collect();
        let all_indices: Vec<i32> = (0..(mf.all_stage_names.len() as i32)).collect();
        let krylov_indices: Vec<i32> = mf
            .all_stage_names
            .iter()
            .enumerate()
            .filter(|(_, s)| s.starts_with("lam_krylov_"))
            .map(|(i, _)| i as i32)
            .collect();
        let mut kernels = vec![KernelMeta::default(); mf.kernel_order.len()];
        for (qual, km) in mf.kernels {
            let idx = km.index;
            if idx < kernels.len() {
                kernels[idx] = km.into_meta(qual, &stage_idx_map, &all_indices, &krylov_indices);
            }
        }
        let dummy = self.alloc_zeroed::<u8>(16)?;
        Ok(LoadedBundle {
            inner: Arc::new(BundleInner {
                rt: self.clone(),
                desc,
                bundle_name: mf.bundle_name,
                stage_names: mf.all_stage_names,
                kernels,
                dummy,
                #[cfg(target_os = "macos")]
                metal_bundle: OnceLock::new(),
            }),
        })
    }
}

enum BufferStorage {
    Host {
        layout: Layout,
    },
    #[cfg(target_os = "macos")]
    Metal(NonNull<metal_ffi::LamRtMetalBuf>),
}

/// Untyped unified/device buffer backing [`Buffer<T>`].
pub struct RawBuffer {
    _rt: Arc<RuntimeInner>,
    byte_len: usize,
    host_ptr: NonNull<u8>,
    storage: BufferStorage,
}

unsafe impl Send for RawBuffer {}
unsafe impl Sync for RawBuffer {}

impl RawBuffer {
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub fn host_ptr(&self) -> *const c_void {
        self.host_ptr.as_ptr() as *const c_void
    }

    #[inline]
    pub fn host_mut_ptr(&mut self) -> *mut c_void {
        self.host_ptr.as_ptr() as *mut c_void
    }

    #[cfg(target_os = "macos")]
    #[inline]
    fn metal_id(&self) -> *mut c_void {
        match self.storage {
            BufferStorage::Metal(nn) => unsafe { metal_ffi::lam_rt_metal_buf_id(nn.as_ptr()) },
            BufferStorage::Host { .. } => std::ptr::null_mut(),
        }
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        match self.storage {
            BufferStorage::Host { layout } => unsafe {
                dealloc(self.host_ptr.as_ptr(), layout);
            },
            #[cfg(target_os = "macos")]
            BufferStorage::Metal(nn) => unsafe {
                metal_ffi::lam_rt_metal_buf_free(nn.as_ptr());
            },
        }
    }
}

/// Strongly-typed resident GPU/CPU buffer (`MTLResourceStorageModeShared` unified memory on Apple Silicon).
pub struct Buffer<T: PodValue> {
    raw: RawBuffer,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: PodValue> Buffer<T> {
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.raw.byte_len()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 || std::mem::size_of::<T>() == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.raw.host_ptr.as_ptr() as *const T, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 || std::mem::size_of::<T>() == 0 {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.raw.host_ptr.as_ptr() as *mut T, self.len) }
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<T> {
        self.as_slice().to_vec()
    }

    /// Zero-copy element-type reinterpretation (e.g. `Buffer<HullTriF32>` -> `Buffer<MeshTri_F32>` or `Buffer<f32>`).
    pub fn reinterpret<U: PodValue>(self) -> Result<Buffer<U>, LamError> {
        let dst_elem = std::mem::size_of::<U>();
        if dst_elem == 0 || self.raw.byte_len() % dst_elem != 0 {
            return Err(LamError::ReinterpretMismatch {
                src_bytes: self.raw.byte_len(),
                dst_elem_bytes: dst_elem,
            });
        }
        let new_len = self.raw.byte_len() / dst_elem;
        Ok(Buffer {
            raw: self.raw,
            len: new_len,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub fn raw(&self) -> &RawBuffer {
        &self.raw
    }

    #[inline]
    pub fn raw_mut(&mut self) -> &mut RawBuffer {
        &mut self.raw
    }
}

impl<T: PodValue> Deref for Buffer<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: PodValue> DerefMut for Buffer<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: PodValue + fmt::Debug> fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let preview = &self.as_slice()[..self.len.min(8)];
        write!(f, "Buffer<{}>(len={}, preview={preview:?})", std::any::type_name::<T>(), self.len)
    }
}

// --- Manifest metadata used internally for Metal host-slab scalar readback ---

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ManifestDoc {
    bundle_name: String,
    all_stage_names: Vec<String>,
    kernel_order: Vec<String>,
    kernels: HashMap<String, ManifestKernelDoc>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ManifestParamDoc {
    kind: String,
    metal_size: usize,
    #[serde(default)]
    host_offset: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ManifestGradDoc {
    fwd_host_bytes: usize,
    #[serde(default)]
    fwd_host_sync: bool,
    bwd_host_bytes: usize,
    #[serde(default)]
    bwd_host_sync: bool,
    #[serde(default)]
    fwd_pso_names: Vec<String>,
    #[serde(default)]
    bwd_pso_names: Vec<String>,
    primal_outputs: Vec<ManifestParamDoc>,
    grad_outputs: Vec<ManifestParamDoc>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ManifestKernelDoc {
    index: usize,
    #[serde(default)]
    host_sync: bool,
    host_bytes: usize,
    #[serde(default)]
    pso_names: Vec<String>,
    outputs: Vec<ManifestParamDoc>,
    grad: Option<ManifestGradDoc>,
}

impl ManifestKernelDoc {
    fn into_meta(
        self,
        qual: String,
        stage_idx_map: &HashMap<&str, i32>,
        all_indices: &[i32],
        krylov_indices: &[i32],
    ) -> KernelMeta {
        let map_names = |names: &[String], fallback_all: bool, add_krylov: bool| -> Vec<i32> {
            if names.is_empty() && fallback_all {
                return all_indices.to_vec();
            }
            let mut out: Vec<i32> = names
                .iter()
                .filter_map(|n| stage_idx_map.get(n.as_str()).copied())
                .collect();
            if add_krylov {
                for &ki in krylov_indices {
                    if !out.contains(&ki) {
                        out.push(ki);
                    }
                }
            }
            out
        };
        let primal_psos = map_names(&self.pso_names, false, self.host_sync);
        let collect_vals = |params: &[ManifestParamDoc]| -> (Vec<usize>, Vec<usize>) {
            let mut offs = Vec::new();
            let mut szs = Vec::new();
            for p in params {
                if p.kind == "val" {
                    offs.push(p.host_offset);
                    szs.push(p.metal_size);
                }
            }
            (offs, szs)
        };
        let (out_val_offsets, out_val_bytes) = collect_vals(&self.outputs);
        let mut host_bytes = self.host_bytes;
        for (&o, &b) in out_val_offsets.iter().zip(out_val_bytes.iter()) {
            host_bytes = host_bytes.max(o + b);
        }
        let (mut fwd_host_bytes, mut bwd_host_bytes) = (16, 16);
        let (mut primal_val_offsets, mut primal_val_bytes) = (Vec::new(), Vec::new());
        let (mut grad_val_offsets, mut grad_val_bytes) = (Vec::new(), Vec::new());
        let (mut fwd_psos, mut bwd_psos) = (Vec::new(), Vec::new());
        if let Some(g) = self.grad {
            let (po, pb) = collect_vals(&g.primal_outputs);
            let (go, gb) = collect_vals(&g.grad_outputs);
            fwd_host_bytes = g.fwd_host_bytes;
            for (&o, &b) in po.iter().zip(pb.iter()) {
                fwd_host_bytes = fwd_host_bytes.max(o + b);
            }
            bwd_host_bytes = g.bwd_host_bytes;
            for (&o, &b) in go.iter().zip(gb.iter()) {
                bwd_host_bytes = bwd_host_bytes.max(o + b);
            }
            primal_val_offsets = po;
            primal_val_bytes = pb;
            grad_val_offsets = go;
            grad_val_bytes = gb;
            fwd_psos = map_names(&g.fwd_pso_names, true, g.fwd_host_sync);
            bwd_psos = map_names(&g.bwd_pso_names, true, g.bwd_host_sync);
        }
        KernelMeta {
            qualified_name: qual,
            primal_psos,
            fwd_psos,
            bwd_psos,
            host_bytes,
            out_val_offsets,
            out_val_bytes,
            fwd_host_bytes,
            primal_val_offsets,
            primal_val_bytes,
            bwd_host_bytes,
            grad_val_offsets,
            grad_val_bytes,
        }
    }
}

#[derive(Clone, Default)]
struct KernelMeta {
    qualified_name: String,
    #[allow(dead_code)]
    primal_psos: Vec<i32>,
    #[allow(dead_code)]
    fwd_psos: Vec<i32>,
    #[allow(dead_code)]
    bwd_psos: Vec<i32>,
    host_bytes: usize,
    out_val_offsets: Vec<usize>,
    out_val_bytes: Vec<usize>,
    fwd_host_bytes: usize,
    primal_val_offsets: Vec<usize>,
    primal_val_bytes: Vec<usize>,
    bwd_host_bytes: usize,
    grad_val_offsets: Vec<usize>,
    grad_val_bytes: Vec<usize>,
}

#[cfg(target_os = "macos")]
struct MetalBundleGuard(NonNull<metal_ffi::LamRtMetalBundle>);

#[cfg(target_os = "macos")]
unsafe impl Send for MetalBundleGuard {}

#[cfg(target_os = "macos")]
impl Drop for MetalBundleGuard {
    fn drop(&mut self) {
        unsafe { metal_ffi::lam_rt_metal_bundle_destroy(self.0.as_ptr()) };
    }
}

struct BundleInner {
    rt: Runtime,
    desc: *const ffi::LamRustBundleDesc,
    bundle_name: String,
    #[allow(dead_code)]
    stage_names: Vec<String>,
    kernels: Vec<KernelMeta>,
    dummy: Buffer<u8>,
    #[cfg(target_os = "macos")]
    metal_bundle: OnceLock<Result<Mutex<MetalBundleGuard>, String>>,
}

unsafe impl Send for BundleInner {}
unsafe impl Sync for BundleInner {}

#[derive(Clone)]
pub struct LoadedBundle {
    inner: Arc<BundleInner>,
}

impl LoadedBundle {
    #[inline]
    pub fn runtime(&self) -> &Runtime {
        &self.inner.rt
    }

    #[inline]
    pub fn bundle_name(&self) -> &str {
        &self.inner.bundle_name
    }

    #[inline]
    pub fn dummy_buffer(&self) -> &Buffer<u8> {
        &self.inner.dummy
    }

    #[cfg(target_os = "macos")]
    fn ensure_metal_bundle(&self) -> Result<&Mutex<MetalBundleGuard>, LamError> {
        let res = self.inner.metal_bundle.get_or_init(|| {
            let dev = self
                .inner
                .rt
                .inner
                .metal_dev
                .ok_or_else(|| "Runtime is not using Metal backend".to_string())?;
            let c_strings: Vec<CString> = self
                .inner
                .stage_names
                .iter()
                .map(|s| CString::new(s.as_str()).unwrap())
                .collect();
            let c_ptrs: Vec<*const c_char> = c_strings.iter().map(|s| s.as_ptr()).collect();
            let mut err_buf = [0 as c_char; 1024];
            let ptr = unsafe {
                metal_ffi::lam_rt_metal_bundle_create(
                    dev.as_ptr(),
                    self.inner.desc,
                    c_ptrs.len() as i32,
                    if c_ptrs.is_empty() {
                        std::ptr::null()
                    } else {
                        c_ptrs.as_ptr()
                    },
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if let Some(nn) = NonNull::new(ptr) {
                Ok(Mutex::new(MetalBundleGuard(nn)))
            } else {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                Err(msg)
            }
        });
        match res {
            Ok(mtx) => Ok(mtx),
            Err(msg) => Err(LamError::RuntimeFailure {
                kernel: self.inner.bundle_name.clone(),
                code: -1,
                detail: msg.clone(),
            }),
        }
    }

    /// Dispatches a primal kernel on the active backend (`Metal` or `Cpu`) and checks `fault_bits`.
    ///
    /// # Safety
    /// Caller must supply valid buffer & value pointer slices matching the kernel's manifest signature.
    pub unsafe fn call_primal(
        &self,
        kernel_idx: u32,
        dims: &[i32],
        in_bufs: &[&RawBuffer],
        in_vals: &[*const u8],
        out_bufs: &mut [&mut RawBuffer],
        out_vals: &[*mut u8],
    ) -> Result<(), LamError> {
        let km = &self.inner.kernels[kernel_idx as usize];
        let dims_ptr = if dims.is_empty() {
            [0i32].as_ptr()
        } else {
            dims.as_ptr()
        };
        let in_val_ptrs: Vec<*const c_void> = in_vals.iter().map(|&p| p as *const c_void).collect();
        let out_val_ptrs: Vec<*mut c_void> = out_vals.iter().map(|&p| p as *mut c_void).collect();
        let mut flt: u32 = 0;

        match self.inner.rt.backend() {
            ActiveBackend::Metal => {
                #[cfg(target_os = "macos")]
                {
                    let mtx = self.ensure_metal_bundle()?;
                    let guard = mtx.lock().unwrap();
                    let mut err_buf = [0 as c_char; 512];
                    if !km.primal_psos.is_empty() {
                        let prc = unsafe {
                            metal_ffi::lam_rt_metal_ensure_psos(
                                guard.0.as_ptr(),
                                km.primal_psos.as_ptr(),
                                km.primal_psos.len() as i32,
                                err_buf.as_mut_ptr(),
                                err_buf.len(),
                            )
                        };
                        if prc != 0 {
                            let detail = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                                .to_string_lossy()
                                .into_owned();
                            return Err(LamError::RuntimeFailure {
                                kernel: km.qualified_name.clone(),
                                code: prc,
                                detail,
                            });
                        }
                    }
                    let in_mtl: Vec<*const c_void> =
                        in_bufs.iter().map(|b| b.metal_id() as *const c_void).collect();
                    let out_mtl: Vec<*mut c_void> =
                        out_bufs.iter().map(|b| b.metal_id()).collect();
                    let rc = unsafe {
                        metal_ffi::lam_rt_metal_call_primal(
                            guard.0.as_ptr(),
                            kernel_idx,
                            dims_ptr,
                            in_mtl.as_ptr(),
                            in_val_ptrs.as_ptr(),
                            out_mtl.as_ptr(),
                            km.host_bytes,
                            out_val_ptrs.len() as i32,
                            out_val_ptrs.as_ptr(),
                            km.out_val_offsets.as_ptr(),
                            km.out_val_bytes.as_ptr(),
                            &mut flt,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    };
                    if rc != 0 {
                        let detail = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                            .to_string_lossy()
                            .into_owned();
                        return Err(LamError::RuntimeFailure {
                            kernel: km.qualified_name.clone(),
                            code: rc,
                            detail,
                        });
                    }
                }
                #[cfg(not(target_os = "macos"))]
                unreachable!()
            }
            ActiveBackend::Cpu => {
                let d = unsafe { &*self.inner.desc };
                let call_c = d.call_c.ok_or_else(|| LamError::RuntimeFailure {
                    kernel: km.qualified_name.clone(),
                    code: -1,
                    detail: "bundle has no call_c entry point".to_string(),
                })?;
                let in_c: Vec<*const c_void> = in_bufs.iter().map(|b| b.host_ptr()).collect();
                let out_c: Vec<*mut c_void> = out_bufs.iter_mut().map(|b| b.host_mut_ptr()).collect();
                let rc = unsafe {
                    call_c(
                        kernel_idx,
                        dims_ptr,
                        in_c.as_ptr(),
                        in_val_ptrs.as_ptr(),
                        out_c.as_ptr(),
                        out_val_ptrs.as_ptr(),
                        &mut flt,
                    )
                };
                if rc != 0 {
                    return Err(LamError::RuntimeFailure {
                        kernel: km.qualified_name.clone(),
                        code: rc,
                        detail: String::new(),
                    });
                }
            }
        }

        if flt != 0 {
            return Err(LamError::KernelFault {
                kernel: km.qualified_name.clone(),
                bits: FaultBits(flt),
            });
        }
        Ok(())
    }

    /// Runs the forward pass of an `@grad` kernel and returns an RAII [`RawTape`].
    ///
    /// # Safety
    /// Caller must supply valid buffer & value pointer slices matching the kernel's `.fwd` signature.
    pub unsafe fn call_fwd(
        &self,
        kernel_idx: u32,
        dims: &[i32],
        in_bufs: &[&RawBuffer],
        in_vals: &[*const u8],
        out_bufs: &mut [&mut RawBuffer],
        out_vals: &[*mut u8],
    ) -> Result<RawTape, LamError> {
        let km = &self.inner.kernels[kernel_idx as usize];
        let dims_ptr = if dims.is_empty() {
            [0i32].as_ptr()
        } else {
            dims.as_ptr()
        };
        let in_val_ptrs: Vec<*const c_void> = in_vals.iter().map(|&p| p as *const c_void).collect();
        let out_val_ptrs: Vec<*mut c_void> = out_vals.iter().map(|&p| p as *mut c_void).collect();
        let mut flt: u32 = 0;
        let mut tape_ptr: *mut c_void = std::ptr::null_mut();

        let is_metal = match self.inner.rt.backend() {
            ActiveBackend::Metal => {
                #[cfg(target_os = "macos")]
                {
                    let mtx = self.ensure_metal_bundle()?;
                    let guard = mtx.lock().unwrap();
                    let mut err_buf = [0 as c_char; 512];
                    if !km.fwd_psos.is_empty() {
                        let prc = unsafe {
                            metal_ffi::lam_rt_metal_ensure_psos(
                                guard.0.as_ptr(),
                                km.fwd_psos.as_ptr(),
                                km.fwd_psos.len() as i32,
                                err_buf.as_mut_ptr(),
                                err_buf.len(),
                            )
                        };
                        if prc != 0 {
                            let detail = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                                .to_string_lossy()
                                .into_owned();
                            return Err(LamError::RuntimeFailure {
                                kernel: format!("{}.fwd", km.qualified_name),
                                code: prc,
                                detail,
                            });
                        }
                    }
                    let in_mtl: Vec<*const c_void> =
                        in_bufs.iter().map(|b| b.metal_id() as *const c_void).collect();
                    let out_mtl: Vec<*mut c_void> =
                        out_bufs.iter().map(|b| b.metal_id()).collect();
                    let rc = unsafe {
                        metal_ffi::lam_rt_metal_call_fwd(
                            guard.0.as_ptr(),
                            kernel_idx,
                            dims_ptr,
                            in_mtl.as_ptr(),
                            in_val_ptrs.as_ptr(),
                            out_mtl.as_ptr(),
                            km.fwd_host_bytes,
                            out_val_ptrs.len() as i32,
                            out_val_ptrs.as_ptr(),
                            km.primal_val_offsets.as_ptr(),
                            km.primal_val_bytes.as_ptr(),
                            &mut tape_ptr,
                            &mut flt,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    };
                    if rc != 0 {
                        let detail = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                            .to_string_lossy()
                            .into_owned();
                        return Err(LamError::RuntimeFailure {
                            kernel: format!("{}.fwd", km.qualified_name),
                            code: rc,
                            detail,
                        });
                    }
                    true
                }
                #[cfg(not(target_os = "macos"))]
                unreachable!()
            }
            ActiveBackend::Cpu => {
                let d = unsafe { &*self.inner.desc };
                let call_c_fwd = d.call_c_fwd.ok_or_else(|| LamError::RuntimeFailure {
                    kernel: format!("{}.fwd", km.qualified_name),
                    code: -1,
                    detail: "bundle has no call_c_fwd entry point".to_string(),
                })?;
                let in_c: Vec<*const c_void> = in_bufs.iter().map(|b| b.host_ptr()).collect();
                let out_c: Vec<*mut c_void> = out_bufs.iter_mut().map(|b| b.host_mut_ptr()).collect();
                let rc = unsafe {
                    call_c_fwd(
                        kernel_idx,
                        dims_ptr,
                        in_c.as_ptr(),
                        in_val_ptrs.as_ptr(),
                        out_c.as_ptr(),
                        out_val_ptrs.as_ptr(),
                        &mut tape_ptr,
                        &mut flt,
                    )
                };
                if rc != 0 {
                    return Err(LamError::RuntimeFailure {
                        kernel: format!("{}.fwd", km.qualified_name),
                        code: rc,
                        detail: String::new(),
                    });
                }
                false
            }
        };

        let raw_tape = RawTape {
            bundle: self.inner.clone(),
            kernel_idx,
            ptr: tape_ptr,
            is_metal,
        };
        if flt != 0 {
            return Err(LamError::KernelFault {
                kernel: format!("{}.fwd", km.qualified_name),
                bits: FaultBits(flt),
            });
        }
        Ok(raw_tape)
    }

    /// Runs the backward VJP pass against a [`RawTape`] produced by [`Self::call_fwd`].
    ///
    /// # Safety
    /// Caller must supply valid cotangent & gradient pointer slices matching the kernel's `.bwd` signature.
    pub unsafe fn call_bwd(
        &self,
        kernel_idx: u32,
        tape: &RawTape,
        cot_bufs: &[&RawBuffer],
        cot_vals: &[*const u8],
        grad_bufs: &mut [&mut RawBuffer],
        grad_vals: &[*mut u8],
    ) -> Result<(), LamError> {
        let km = &self.inner.kernels[kernel_idx as usize];
        let cot_val_ptrs: Vec<*const c_void> = cot_vals.iter().map(|&p| p as *const c_void).collect();
        let grad_val_ptrs: Vec<*mut c_void> = grad_vals.iter().map(|&p| p as *mut c_void).collect();
        let mut flt: u32 = 0;

        if tape.is_metal {
            #[cfg(target_os = "macos")]
            {
                let mtx = self.ensure_metal_bundle()?;
                let guard = mtx.lock().unwrap();
                let mut err_buf = [0 as c_char; 512];
                if !km.bwd_psos.is_empty() {
                    let prc = unsafe {
                        metal_ffi::lam_rt_metal_ensure_psos(
                            guard.0.as_ptr(),
                            km.bwd_psos.as_ptr(),
                            km.bwd_psos.len() as i32,
                            err_buf.as_mut_ptr(),
                            err_buf.len(),
                        )
                    };
                    if prc != 0 {
                        let detail = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                            .to_string_lossy()
                            .into_owned();
                        return Err(LamError::RuntimeFailure {
                            kernel: format!("{}.bwd", km.qualified_name),
                            code: prc,
                            detail,
                        });
                    }
                }
                let cot_mtl: Vec<*const c_void> =
                    cot_bufs.iter().map(|b| b.metal_id() as *const c_void).collect();
                let grad_mtl: Vec<*mut c_void> =
                    grad_bufs.iter().map(|b| b.metal_id()).collect();
                let rc = unsafe {
                    metal_ffi::lam_rt_metal_call_bwd(
                        guard.0.as_ptr(),
                        kernel_idx,
                        tape.ptr,
                        cot_mtl.as_ptr(),
                        cot_val_ptrs.as_ptr(),
                        grad_mtl.as_ptr(),
                        km.bwd_host_bytes,
                        grad_val_ptrs.len() as i32,
                        grad_val_ptrs.as_ptr(),
                        km.grad_val_offsets.as_ptr(),
                        km.grad_val_bytes.as_ptr(),
                        &mut flt,
                        err_buf.as_mut_ptr(),
                        err_buf.len(),
                    )
                };
                if rc != 0 {
                    let detail = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    return Err(LamError::RuntimeFailure {
                        kernel: format!("{}.bwd", km.qualified_name),
                        code: rc,
                        detail,
                    });
                }
            }
            #[cfg(not(target_os = "macos"))]
            unreachable!()
        } else {
            let d = unsafe { &*self.inner.desc };
            let call_c_bwd = d.call_c_bwd.ok_or_else(|| LamError::RuntimeFailure {
                kernel: format!("{}.bwd", km.qualified_name),
                code: -1,
                detail: "bundle has no call_c_bwd entry point".to_string(),
            })?;
            let cot_c: Vec<*const c_void> = cot_bufs.iter().map(|b| b.host_ptr()).collect();
            let grad_c: Vec<*mut c_void> = grad_bufs.iter_mut().map(|b| b.host_mut_ptr()).collect();
            let rc = unsafe {
                call_c_bwd(
                    kernel_idx,
                    tape.ptr,
                    cot_c.as_ptr(),
                    cot_val_ptrs.as_ptr(),
                    grad_c.as_ptr(),
                    grad_val_ptrs.as_ptr(),
                    &mut flt,
                )
            };
            if rc != 0 {
                return Err(LamError::RuntimeFailure {
                    kernel: format!("{}.bwd", km.qualified_name),
                    code: rc,
                    detail: String::new(),
                });
            }
        }

        if flt != 0 {
            return Err(LamError::KernelFault {
                kernel: format!("{}.bwd", km.qualified_name),
                bits: FaultBits(flt),
            });
        }
        Ok(())
    }
}

/// RAII `@grad` reverse-mode tape handle automatically destroyed on drop.
pub struct RawTape {
    bundle: Arc<BundleInner>,
    kernel_idx: u32,
    ptr: *mut c_void,
    is_metal: bool,
}

unsafe impl Send for RawTape {}
unsafe impl Sync for RawTape {}

impl Drop for RawTape {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let d = unsafe { &*self.bundle.desc };
        if self.is_metal {
            if let Some(destroy) = d.destroy_metal_tape {
                unsafe { destroy(self.kernel_idx, self.ptr) };
            }
        } else if let Some(destroy) = d.destroy_c_tape {
            unsafe { destroy(self.kernel_idx, self.ptr) };
        }
        self.ptr = std::ptr::null_mut();
    }
}
