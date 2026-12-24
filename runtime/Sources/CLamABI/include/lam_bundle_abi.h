#ifndef LAM_BUNDLE_ABI_H
#define LAM_BUNDLE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LAM_BUNDLE_ABI_VERSION 1u

// Status codes returned by LamBundleDesc entry points.
enum {
    LAM_WEB_OK                  = 0,
    LAM_WEB_ERR_BAD_KERNEL      = 1,
    LAM_WEB_ERR_NO_GRAD         = 2,
    LAM_WEB_ERR_ALLOC           = 3,
    LAM_WEB_ERR_UNSUPPORTED     = 4,
    LAM_WEB_ERR_INVALID_ARG     = 5,
};

typedef struct LamBundleDesc {
    // Fixed prefix: host verifies abi_version and struct_size before reading further fields.
    uint32_t    abi_version;
    uint32_t    struct_size;
    const char* manifest_json;

    // Instance-scoped GPU scratch pool (shared sequentially across dispatches; holds offTableBuf + storageModePrivate scratch).
    void*       (*create_scratch)(void* mtl_device);
    void        (*destroy_scratch)(void* scratch);

    // Encodes all Metal compute stages for `kernel_index` into caller's MTLCommandBuffer/Encoder.
    // - `host_mtl_buf` + `host_offset` (16-byte aligned) is a caller-owned uniform slab (distinct per encode in a batch/multi-viewport CB).
    //   If `host_mtl_buf == NULL`, the registry falls back to `scratch`'s internal default host buffer at offset 0.
    // - `scratch` is a shared `storageModePrivate` GPU scratch pool reused sequentially across dispatches.
    // - `cb_io` / `enc_io` transfer retained (+1) ObjC ownership across the C boundary (`__bridge_retained` / `Unmanaged.passRetained`):
    //   on entry, any non-NULL `*cb_io` / `*enc_io` is consumed; on return, non-NULL `*cb_io` / `*enc_io` must be released by the caller.
    // - `hostSync` kernels commit and wait internally, and may replace `*cb_io` / `*enc_io`.
    // - `in_bufs` / `out_bufs` are `id<MTLBuffer>` (bridged void*); `in_vals` are pointers to Metal-packed input structs/scalars.
    //   Scalar/struct outputs reside in `host_mtl_buf` at `host_offset + output.hostOffset` once the command buffer completes.
    int32_t     (*encode_metal)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals
    );

    // Synchronous C99 execution (for `{ backend: "c" }`).
    // - `in_bufs` / `out_bufs` point to raw host memory in Metal buffer layout (F32=4B float, F64=8B double);
    //   F32-bearing buffers are converted automatically at the C boundary.
    // - `in_vals` / `out_vals` point to values packed with manifest C99 offsets (`cOffset`/`cSize`).
    int32_t     (*call_c)(
        uint32_t kernel_index,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        uint32_t* fault_bits
    );

    // Split-tape @grad: `encode_fwd` creates an opaque tape (`*tape_out`); `encode_bwd` may run many times;
    // the host frees it with `destroy_tape` after all in-flight GPU work completes.
    int32_t     (*encode_fwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        void** tape_out
    );

    int32_t     (*encode_bwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        void* tape,
        const void* const* cot_bufs, const void* const* cot_vals,
        void* const* grad_bufs, void* const* grad_vals
    );

    void        (*destroy_tape)(uint32_t kernel_index, void* tape);
} LamBundleDesc;

// Exported symbol for both statically linked bundles and dynamically loaded `.lamplugin` dylibs.
const LamBundleDesc* lam_bundle_descriptor(void);

#ifdef __cplusplus
}
#endif

#endif // LAM_BUNDLE_ABI_H
