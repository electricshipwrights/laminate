#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct LamRustBundleDesc {
    uint32_t    abi_version;
    uint32_t    struct_size;
    const char* bundle_name;
    const char* manifest_json;
    const char* metal_source;

    int32_t (*call_c)(
        uint32_t kernel_index,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        uint32_t* fault_bits
    );

    int32_t (*call_c_fwd)(
        uint32_t kernel_index,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        void** cpu_tape_out,
        uint32_t* fault_bits
    );

    int32_t (*call_c_bwd)(
        uint32_t kernel_index,
        void* cpu_tape,
        const void* const* cot_bufs, const void* const* cot_vals,
        void* const* grad_bufs, void* const* grad_vals,
        uint32_t* fault_bits
    );

    void (*destroy_c_tape)(uint32_t kernel_index, void* cpu_tape);

    void* (*create_metal_scratch)(void* mtl_device);
    void  (*destroy_metal_scratch)(void* scratch);

    int32_t (*encode_metal)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals
    );

    int32_t (*encode_metal_fwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        void** metal_tape_out
    );

    int32_t (*encode_metal_bwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        void* metal_tape,
        const void* const* cot_bufs, const void* const* cot_vals,
        void* const* grad_bufs, void* const* grad_vals
    );

    void (*destroy_metal_tape)(uint32_t kernel_index, void* metal_tape);

    const char*        metal_preamble;
    uint32_t           metal_chunk_count;
    const char* const* metal_chunks;
    const int32_t*     stage_chunk_indices;
} LamRustBundleDesc;

typedef struct LamRtMetalDevice {
    void* dev;   // retained id<MTLDevice>
    void* queue; // retained id<MTLCommandQueue>
    char  name[128];
} LamRtMetalDevice;

typedef struct LamRtMetalBuf {
    void* buf; // retained id<MTLBuffer> (MTLResourceStorageModeShared)
} LamRtMetalBuf;

typedef struct LamRtMetalBundle {
    LamRtMetalDevice*        rt_dev;
    const LamRustBundleDesc* desc;
    void*                    lib;        // retained fallback id<MTLLibrary> (when metal_chunks is NULL)
    uint32_t                 n_chunks;
    void**                   chunk_libs; // array of lazily retained per-chunk id<MTLLibrary>
    void*                    archive;    // retained id<MTLBinaryArchive> (optional disk PSO cache)
    void*                    archive_url;// retained NSURL* (optional disk PSO cache path)
    int                      archive_on_disk;
    void*                    scratch;    // bundle-owned scratch
    void*                    host_buf;   // retained id<MTLBuffer> (reusable host uniform slab)
    size_t                   host_cap;
    void*                    fault_buf;  // retained id<MTLBuffer> (16B shared)
    int32_t                  n_psos;
    char**                   stage_names;
    void**                   psos;       // array of lazily retained id<MTLComputePipelineState>
} LamRtMetalBundle;

static uint64_t fnv1a_64_str(uint64_t h, const char* s) {
    if (!s) return h;
    while (*s) {
        h ^= (uint64_t)(unsigned char)(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

static void write_err(char* err_buf, size_t err_cap, const char* msg) {
    if (err_buf && err_cap > 0) {
        snprintf(err_buf, err_cap, "%s", msg ? msg : "");
    }
}

LamRtMetalDevice* lam_rt_metal_device_create(char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            write_err(err_buf, err_cap, "MTLCreateSystemDefaultDevice() returned nil");
            return NULL;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            write_err(err_buf, err_cap, "newCommandQueue returned nil");
            return NULL;
        }
        LamRtMetalDevice* d = (LamRtMetalDevice*)calloc(1, sizeof(LamRtMetalDevice));
        if (!d) {
            write_err(err_buf, err_cap, "calloc(LamRtMetalDevice) failed");
            return NULL;
        }
        const char* nm = [[dev name] UTF8String];
        if (nm) {
            snprintf(d->name, sizeof(d->name), "%s", nm);
        } else {
            snprintf(d->name, sizeof(d->name), "Apple Metal GPU");
        }
        d->dev = (__bridge_retained void*)dev;
        d->queue = (__bridge_retained void*)q;
        return d;
    }
}

const char* lam_rt_metal_device_name(const LamRtMetalDevice* d) {
    return d ? d->name : "";
}

void lam_rt_metal_device_destroy(LamRtMetalDevice* d) {
    if (!d) return;
    @autoreleasepool {
        if (d->queue) { id obj = (__bridge_transfer id)d->queue; (void)obj; d->queue = NULL; }
        if (d->dev)   { id obj = (__bridge_transfer id)d->dev;   (void)obj; d->dev = NULL; }
        free(d);
    }
}

LamRtMetalBuf* lam_rt_metal_buf_alloc(LamRtMetalDevice* d, size_t byte_len) {
    if (!d || !d->dev) return NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)d->dev;
        size_t alloc_len = byte_len >= 16 ? byte_len : 16;
        id<MTLBuffer> b = [dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        memset([b contents], 0, alloc_len);
        LamRtMetalBuf* mb = (LamRtMetalBuf*)calloc(1, sizeof(LamRtMetalBuf));
        if (!mb) return NULL;
        mb->buf = (__bridge_retained void*)b;
        return mb;
    }
}

void* lam_rt_metal_buf_host_ptr(const LamRtMetalBuf* mb) {
    if (!mb || !mb->buf) return NULL;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)mb->buf;
    return [b contents];
}

void* lam_rt_metal_buf_id(const LamRtMetalBuf* mb) {
    return mb ? mb->buf : NULL;
}

void lam_rt_metal_buf_free(LamRtMetalBuf* mb) {
    if (!mb) return;
    @autoreleasepool {
        if (mb->buf) { id obj = (__bridge_transfer id)mb->buf; (void)obj; mb->buf = NULL; }
        free(mb);
    }
}

static MTLCompileOptions* make_safe_metal_options(void) {
    MTLCompileOptions* opts = [MTLCompileOptions new];
    // Strictly preserve df64 Dekker/FMA precision and IEEE fault semantics on Apple GPUs.
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
#else
    opts.fastMathEnabled = NO;
#endif
    return opts;
}

LamRtMetalBundle* lam_rt_metal_bundle_create(
    LamRtMetalDevice* d,
    const LamRustBundleDesc* desc,
    int32_t n_stages,
    const char* const* stage_names,
    char* err_buf,
    size_t err_cap
) {
    int has_chunks = (desc && desc->metal_preamble && desc->metal_chunks && desc->stage_chunk_indices);
    if (!d || !desc || (!desc->metal_source && !has_chunks) || !desc->encode_metal || !desc->create_metal_scratch) {
        write_err(err_buf, err_cap, "Bundle lacks Metal shader or dispatch entry points");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)d->dev;
        id<MTLLibrary> fallbackLib = nil;
        if (!has_chunks) {
            NSString* src = [NSString stringWithUTF8String:desc->metal_source];
            if (!src) {
                write_err(err_buf, err_cap, "Invalid UTF-8 in bundle metal_source");
                return NULL;
            }
            NSError* err = nil;
            fallbackLib = [dev newLibraryWithSource:src options:make_safe_metal_options() error:&err];
            if (!fallbackLib) {
                if (err && err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap, "Metal shader compile failed: %s", [[err localizedDescription] UTF8String]);
                } else {
                    write_err(err_buf, err_cap, "Metal shader compile failed");
                }
                return NULL;
            }
        }

        LamRtMetalBundle* mb = (LamRtMetalBundle*)calloc(1, sizeof(LamRtMetalBundle));
        if (!mb) {
            write_err(err_buf, err_cap, "calloc(LamRtMetalBundle) failed");
            return NULL;
        }
        mb->rt_dev = d;
        mb->desc = desc;
        mb->n_psos = n_stages;
        mb->psos = (void**)calloc((size_t)(n_stages > 0 ? n_stages : 1), sizeof(void*));
        mb->stage_names = (char**)calloc((size_t)(n_stages > 0 ? n_stages : 1), sizeof(char*));
        if (has_chunks && desc->metal_chunk_count > 0) {
            mb->n_chunks = desc->metal_chunk_count;
            mb->chunk_libs = (void**)calloc(desc->metal_chunk_count, sizeof(void*));
        }
        if (!mb->psos || !mb->stage_names || (mb->n_chunks > 0 && !mb->chunk_libs)) {
            free(mb->chunk_libs); free(mb->psos); free(mb->stage_names); free(mb);
            write_err(err_buf, err_cap, "calloc(psos/stage_names/chunk_libs) failed");
            return NULL;
        }
        for (int32_t i = 0; i < n_stages; i++) {
            mb->stage_names[i] = strdup(stage_names[i] ? stage_names[i] : "");
        }

        // Best-effort persistent MTLBinaryArchive in ~/Library/Caches/lamx/ so CLI invocations reuse compiled GPU PSOs.
        if (@available(macOS 11.0, *)) {
            uint64_t h = 14695981039346656037ULL;
            h = fnv1a_64_str(h, d->name);
            if (has_chunks) {
                h = fnv1a_64_str(h, desc->metal_preamble);
                for (uint32_t ci = 0; ci < desc->metal_chunk_count; ci++) {
                    h = fnv1a_64_str(h, desc->metal_chunks[ci]);
                }
            } else {
                h = fnv1a_64_str(h, desc->metal_source);
            }
            NSArray<NSURL*>* caches = [[NSFileManager defaultManager] URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask];
            if (caches.count > 0) {
                NSURL* dir = [caches[0] URLByAppendingPathComponent:@"lamx" isDirectory:YES];
                [[NSFileManager defaultManager] createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil];
                NSString* bname = desc->bundle_name ? [NSString stringWithUTF8String:desc->bundle_name] : @"bundle";
                NSString* fname = [NSString stringWithFormat:@"pso-%@-%016llx.bin", bname, (unsigned long long)h];
                NSURL* fileURL = [dir URLByAppendingPathComponent:fname];
                BOOL exists = [[NSFileManager defaultManager] fileExistsAtPath:[fileURL path]];
                MTLBinaryArchiveDescriptor* ad = [MTLBinaryArchiveDescriptor new];
                if (exists) {
                    ad.url = fileURL;
                }
                id<MTLBinaryArchive> arch = [dev newBinaryArchiveWithDescriptor:ad error:nil];
                if (!arch && exists) {
                    ad.url = nil;
                    arch = [dev newBinaryArchiveWithDescriptor:ad error:nil];
                    exists = NO;
                }
                if (arch) {
                    mb->archive = (__bridge_retained void*)arch;
                    mb->archive_url = (__bridge_retained void*)fileURL;
                    mb->archive_on_disk = exists ? 1 : 0;
                }
            }
        }

        void* scratch = desc->create_metal_scratch(d->dev);
        if (!scratch) {
            for (int32_t k = 0; k < n_stages; k++) free(mb->stage_names[k]);
            if (mb->archive) { id o = (__bridge_transfer id)mb->archive; (void)o; }
            if (mb->archive_url) { id o = (__bridge_transfer id)mb->archive_url; (void)o; }
            free(mb->chunk_libs); free(mb->stage_names); free(mb->psos); free(mb);
            write_err(err_buf, err_cap, "create_metal_scratch() returned NULL");
            return NULL;
        }
        id<MTLBuffer> hostBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> faultBuf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (!hostBuf || !faultBuf) {
            desc->destroy_metal_scratch(scratch);
            for (int32_t k = 0; k < n_stages; k++) free(mb->stage_names[k]);
            if (mb->archive) { id o = (__bridge_transfer id)mb->archive; (void)o; }
            if (mb->archive_url) { id o = (__bridge_transfer id)mb->archive_url; (void)o; }
            free(mb->chunk_libs); free(mb->stage_names); free(mb->psos); free(mb);
            write_err(err_buf, err_cap, "Failed allocating host/fault MTLBuffers");
            return NULL;
        }
        if (fallbackLib) {
            mb->lib = (__bridge_retained void*)fallbackLib;
        }
        mb->scratch = scratch;
        mb->host_buf = (__bridge_retained void*)hostBuf;
        mb->host_cap = 4096;
        mb->fault_buf = (__bridge_retained void*)faultBuf;
        return mb;
    }
}

static id<MTLLibrary> ensure_stage_library(
    LamRtMetalBundle* mb,
    int32_t stage_idx,
    char* err_buf,
    size_t err_cap
) {
    if (mb->lib) {
        return (__bridge id<MTLLibrary>)mb->lib;
    }
    const LamRustBundleDesc* desc = mb->desc;
    if (!mb->chunk_libs || !desc->stage_chunk_indices || stage_idx < 0 || stage_idx >= mb->n_psos) {
        write_err(err_buf, err_cap, "Invalid Metal stage chunk index");
        return nil;
    }
    int32_t cidx = desc->stage_chunk_indices[stage_idx];
    if (cidx < 0 || (uint32_t)cidx >= mb->n_chunks) {
        write_err(err_buf, err_cap, "Out-of-range Metal chunk index");
        return nil;
    }
    if (mb->chunk_libs[cidx]) {
        return (__bridge id<MTLLibrary>)mb->chunk_libs[cidx];
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mb->rt_dev->dev;
    NSString* pre = [NSString stringWithUTF8String:desc->metal_preamble];
    NSString* body = [NSString stringWithUTF8String:desc->metal_chunks[cidx]];
    if (!pre || !body) {
        write_err(err_buf, err_cap, "Invalid UTF-8 in Metal chunk source");
        return nil;
    }
    NSString* miniSrc = [NSString stringWithFormat:@"%@\n%@\n", pre, body];
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:miniSrc options:make_safe_metal_options() error:&err];
    if (!lib) {
        if (err && err_buf && err_cap > 0) {
            snprintf(err_buf, err_cap, "Metal chunk %d compile failed: %s", cidx, [[err localizedDescription] UTF8String]);
        } else {
            write_err(err_buf, err_cap, "Metal chunk compile failed");
        }
        return nil;
    }
    mb->chunk_libs[cidx] = (__bridge_retained void*)lib;
    return lib;
}

int32_t lam_rt_metal_ensure_psos(
    LamRtMetalBundle* mb,
    const int32_t* pso_indices,
    int32_t count,
    char* err_buf,
    size_t err_cap
) {
    if (!mb) {
        write_err(err_buf, err_cap, "Metal bundle not initialized");
        return -1;
    }
    if (count <= 0 || !pso_indices) return 0;

    // Fast path: all required PSOs for this kernel are already built in memory!
    int need_any = 0;
    for (int32_t i = 0; i < count; i++) {
        int32_t idx = pso_indices[i];
        if (idx >= 0 && idx < mb->n_psos && !mb->psos[idx]) {
            need_any = 1;
            break;
        }
    }
    if (!need_any) return 0;

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mb->rt_dev->dev;
        BOOL archiveDirty = NO;

        for (int32_t i = 0; i < count; i++) {
            int32_t idx = pso_indices[i];
            if (idx < 0 || idx >= mb->n_psos || mb->psos[idx]) continue;

            id<MTLLibrary> lib = ensure_stage_library(mb, idx, err_buf, err_cap);
            if (!lib) {
                return -2;
            }
            NSString* fnName = [NSString stringWithUTF8String:mb->stage_names[idx]];
            id<MTLFunction> f = [lib newFunctionWithName:fnName];
            if (!f) {
                if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "Missing Metal stage function: %s", mb->stage_names[idx]);
                return -2;
            }

            NSError* err = nil;
            id<MTLComputePipelineState> pso = nil;
            if (@available(macOS 11.0, *)) {
                if (mb->archive) {
                    id<MTLBinaryArchive> arch = (__bridge id<MTLBinaryArchive>)mb->archive;
                    MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
                    pd.computeFunction = f;
                    if (mb->archive_on_disk) {
                        pd.binaryArchives = @[arch];
                        pso = [dev newComputePipelineStateWithDescriptor:pd
                                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                              reflection:nil
                                                                   error:nil];
                    }
                    if (!pso) {
                        pd.binaryArchives = nil;
                        pso = [dev newComputePipelineStateWithDescriptor:pd
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&err];
                        if (pso && [arch addComputePipelineFunctionsWithDescriptor:pd error:nil]) {
                            archiveDirty = YES;
                        }
                    }
                }
            }
            if (!pso) {
                pso = [dev newComputePipelineStateWithFunction:f error:&err];
            }
            if (!pso) {
                if (err && err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap, "PSO build failed (%s): %s", mb->stage_names[idx], [[err localizedDescription] UTF8String]);
                } else {
                    write_err(err_buf, err_cap, "PSO build failed");
                }
                return -3;
            }
            mb->psos[idx] = (__bridge_retained void*)pso;
        }

        if (@available(macOS 11.0, *)) {
            if (archiveDirty && mb->archive && mb->archive_url) {
                id<MTLBinaryArchive> arch = (__bridge id<MTLBinaryArchive>)mb->archive;
                NSURL* url = (__bridge NSURL*)mb->archive_url;
                if ([arch serializeToURL:url error:nil]) {
                    mb->archive_on_disk = 1;
                }
            }
        }
        return 0;
    }
}

void lam_rt_metal_bundle_destroy(LamRtMetalBundle* mb) {
    if (!mb) return;
    @autoreleasepool {
        if (mb->scratch && mb->desc && mb->desc->destroy_metal_scratch) {
            mb->desc->destroy_metal_scratch(mb->scratch);
            mb->scratch = NULL;
        }
        if (mb->psos) {
            for (int32_t i = 0; i < mb->n_psos; i++) {
                if (mb->psos[i]) { id o = (__bridge_transfer id)mb->psos[i]; (void)o; }
            }
            free(mb->psos);
            mb->psos = NULL;
        }
        if (mb->stage_names) {
            for (int32_t i = 0; i < mb->n_psos; i++) free(mb->stage_names[i]);
            free(mb->stage_names);
            mb->stage_names = NULL;
        }
        if (mb->chunk_libs) {
            for (uint32_t ci = 0; ci < mb->n_chunks; ci++) {
                if (mb->chunk_libs[ci]) { id o = (__bridge_transfer id)mb->chunk_libs[ci]; (void)o; }
            }
            free(mb->chunk_libs);
            mb->chunk_libs = NULL;
        }
        if (mb->archive)     { id o = (__bridge_transfer id)mb->archive;     (void)o; mb->archive = NULL; }
        if (mb->archive_url) { id o = (__bridge_transfer id)mb->archive_url; (void)o; mb->archive_url = NULL; }
        if (mb->host_buf)    { id o = (__bridge_transfer id)mb->host_buf;    (void)o; mb->host_buf = NULL; }
        if (mb->fault_buf)   { id o = (__bridge_transfer id)mb->fault_buf;   (void)o; mb->fault_buf = NULL; }
        if (mb->lib)         { id o = (__bridge_transfer id)mb->lib;         (void)o; mb->lib = NULL; }
        free(mb);
    }
}

static id<MTLBuffer> ensure_bundle_host_buf(LamRtMetalBundle* mb, size_t needed) {
    size_t req = needed >= 16 ? ((needed + 15u) & ~((size_t)15u)) : 16u;
    if (req <= mb->host_cap && mb->host_buf) {
        return (__bridge id<MTLBuffer>)mb->host_buf;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mb->rt_dev->dev;
    id<MTLBuffer> nb = [dev newBufferWithLength:req options:MTLResourceStorageModeShared];
    if (!nb) return nil;
    if (mb->host_buf) { id old = (__bridge_transfer id)mb->host_buf; (void)old; }
    mb->host_buf = (__bridge_retained void*)nb;
    mb->host_cap = req;
    return nb;
}

static int finish_cb_and_copy_vals(
    void* cb_io,
    void* enc_io,
    id<MTLBuffer> hostBuf,
    size_t hostCap,
    id<MTLBuffer> faultBuf,
    int32_t rc,
    int32_t n_out_vals,
    void* const* out_vals,
    const size_t* out_val_offsets,
    const size_t* out_val_bytes,
    uint32_t* fault_bits,
    char* err_buf,
    size_t err_cap
) {
    id<MTLComputeCommandEncoder> enc = enc_io ? (__bridge_transfer id<MTLComputeCommandEncoder>)enc_io : nil;
    id<MTLCommandBuffer> cb = cb_io ? (__bridge_transfer id<MTLCommandBuffer>)cb_io : nil;
    if (enc) {
        [enc endEncoding];
        enc = nil;
    }
    if (rc == 0 && cb) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSError* cbErr = cb.error;
            if (cbErr && err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "Metal command buffer failed (status=%ld): %s",
                         (long)cb.status, [[cbErr localizedDescription] UTF8String]);
            } else {
                write_err(err_buf, err_cap, "Metal command buffer failed");
            }
            rc = -3;
        }
    }
    cb = nil;
    if (fault_bits) {
        *fault_bits = *(const uint32_t*)[faultBuf contents];
    }
    if (rc == 0 && n_out_vals > 0 && out_vals) {
        const uint8_t* hostPtr = (const uint8_t*)[hostBuf contents];
        for (int32_t i = 0; i < n_out_vals; i++) {
            size_t nb = out_val_bytes ? out_val_bytes[i] : 0;
            size_t off = out_val_offsets ? out_val_offsets[i] : 0;
            if (nb > 0 && out_vals[i]) {
                if (off + nb <= hostCap) {
                    memcpy(out_vals[i], hostPtr + off, nb);
                } else {
                    write_err(err_buf, err_cap, "out_val offset+size exceeds host_buf capacity");
                    rc = -4;
                    break;
                }
            }
        }
    }
    return rc;
}

int32_t lam_rt_metal_call_primal(
    LamRtMetalBundle* mb,
    uint32_t kernel_index,
    const int32_t* dims,
    const void* const* in_mtl_bufs,
    const void* const* in_vals,
    void* const* out_mtl_bufs,
    size_t host_bytes,
    int32_t n_out_vals,
    void* const* out_vals,
    const size_t* out_val_offsets,
    const size_t* out_val_bytes,
    uint32_t* fault_bits,
    char* err_buf,
    size_t err_cap
) {
    if (!mb || !mb->desc || !mb->desc->encode_metal) {
        write_err(err_buf, err_cap, "Metal bundle not initialized");
        return -1;
    }
    @autoreleasepool {
        id<MTLBuffer> hostBuf = ensure_bundle_host_buf(mb, host_bytes);
        if (!hostBuf) {
            write_err(err_buf, err_cap, "Failed growing Metal host slab");
            return -2;
        }
        id<MTLBuffer> faultBuf = (__bridge id<MTLBuffer>)mb->fault_buf;
        *(uint32_t*)[faultBuf contents] = 0u;

        void* cb_io = NULL;
        void* enc_io = NULL;
        int32_t rc = mb->desc->encode_metal(
            kernel_index,
            mb->rt_dev->dev, mb->rt_dev->queue, &cb_io, &enc_io,
            (__bridge void*)hostBuf, 0,
            mb->fault_buf, mb->scratch, (const void* const*)mb->psos,
            dims,
            in_mtl_bufs, in_vals,
            out_mtl_bufs, out_vals
        );
        return finish_cb_and_copy_vals(
            cb_io, enc_io, hostBuf, mb->host_cap, faultBuf, rc,
            n_out_vals, out_vals, out_val_offsets, out_val_bytes,
            fault_bits, err_buf, err_cap
        );
    }
}

int32_t lam_rt_metal_call_fwd(
    LamRtMetalBundle* mb,
    uint32_t kernel_index,
    const int32_t* dims,
    const void* const* in_mtl_bufs,
    const void* const* in_vals,
    void* const* out_mtl_bufs,
    size_t fwd_host_bytes,
    int32_t n_primal_vals,
    void* const* primal_vals,
    const size_t* primal_val_offsets,
    const size_t* primal_val_bytes,
    void** metal_tape_out,
    uint32_t* fault_bits,
    char* err_buf,
    size_t err_cap
) {
    if (!mb || !mb->desc || !mb->desc->encode_metal_fwd || !metal_tape_out) {
        write_err(err_buf, err_cap, "Metal @grad fwd unavailable");
        return -1;
    }
    @autoreleasepool {
        *metal_tape_out = NULL;
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mb->rt_dev->dev;
        size_t allocBytes = fwd_host_bytes >= 16 ? ((fwd_host_bytes + 15u) & ~((size_t)15u)) : 16u;
        // Allocate a dedicated fwdHostBuf per tape so scalar tape leaves stay intact across multiple live tapes!
        id<MTLBuffer> fwdHostBuf = [dev newBufferWithLength:allocBytes options:MTLResourceStorageModeShared];
        if (!fwdHostBuf) {
            write_err(err_buf, err_cap, "Failed allocating fwdHostBuf");
            return -2;
        }
        memset([fwdHostBuf contents], 0, allocBytes);
        id<MTLBuffer> faultBuf = (__bridge id<MTLBuffer>)mb->fault_buf;
        *(uint32_t*)[faultBuf contents] = 0u;

        void* cb_io = NULL;
        void* enc_io = NULL;
        void* tape = NULL;
        int32_t rc = mb->desc->encode_metal_fwd(
            kernel_index,
            mb->rt_dev->dev, mb->rt_dev->queue, &cb_io, &enc_io,
            (__bridge void*)fwdHostBuf, 0,
            mb->fault_buf, mb->scratch, (const void* const*)mb->psos,
            dims,
            in_mtl_bufs, in_vals,
            out_mtl_bufs, primal_vals,
            &tape
        );
        rc = finish_cb_and_copy_vals(
            cb_io, enc_io, fwdHostBuf, allocBytes, faultBuf, rc,
            n_primal_vals, primal_vals, primal_val_offsets, primal_val_bytes,
            fault_bits, err_buf, err_cap
        );
        if (rc != 0) {
            if (tape && mb->desc->destroy_metal_tape) {
                mb->desc->destroy_metal_tape(kernel_index, tape);
            }
            return rc;
        }
        *metal_tape_out = tape;
        return 0;
    }
}

int32_t lam_rt_metal_call_bwd(
    LamRtMetalBundle* mb,
    uint32_t kernel_index,
    void* metal_tape,
    const void* const* cot_mtl_bufs,
    const void* const* cot_vals,
    void* const* grad_mtl_bufs,
    size_t bwd_host_bytes,
    int32_t n_grad_vals,
    void* const* grad_vals,
    const size_t* grad_val_offsets,
    const size_t* grad_val_bytes,
    uint32_t* fault_bits,
    char* err_buf,
    size_t err_cap
) {
    if (!mb || !mb->desc || !mb->desc->encode_metal_bwd || !metal_tape) {
        write_err(err_buf, err_cap, "Metal @grad bwd unavailable");
        return -1;
    }
    @autoreleasepool {
        id<MTLBuffer> hostBuf = ensure_bundle_host_buf(mb, bwd_host_bytes);
        if (!hostBuf) {
            write_err(err_buf, err_cap, "Failed growing Metal bwd host slab");
            return -2;
        }
        id<MTLBuffer> faultBuf = (__bridge id<MTLBuffer>)mb->fault_buf;
        *(uint32_t*)[faultBuf contents] = 0u;

        void* cb_io = NULL;
        void* enc_io = NULL;
        int32_t rc = mb->desc->encode_metal_bwd(
            kernel_index,
            mb->rt_dev->dev, mb->rt_dev->queue, &cb_io, &enc_io,
            (__bridge void*)hostBuf, 0,
            mb->fault_buf, mb->scratch, (const void* const*)mb->psos,
            metal_tape,
            cot_mtl_bufs, cot_vals,
            grad_mtl_bufs, grad_vals
        );
        return finish_cb_and_copy_vals(
            cb_io, enc_io, hostBuf, mb->host_cap, faultBuf, rc,
            n_grad_vals, grad_vals, grad_val_offsets, grad_val_bytes,
            fault_bits, err_buf, err_cap
        );
    }
}
#endif // __APPLE__
