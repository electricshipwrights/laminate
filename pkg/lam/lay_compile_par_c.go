package lam

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// cLayParHeaders includes platform threading headers for multi-threaded C99 `.lay` execution.
// On macOS, `<pthread.h>` and `<sys/sysctl.h>` are part of libSystem (zero extra compiler or
// linker flags). On Linux/POSIX, `-fopenmp` or `-pthread -DLAM_USE_PTHREADS` enables threading;
// plain `cc -lm` falls back cleanly to single-threaded execution.
const cLayParHeaders = `#if defined(_OPENMP)
#include <omp.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <unistd.h>
#elif defined(LAM_USE_PTHREADS)
#include <pthread.h>
#include <unistd.h>
#endif
`

// cLayParRuntime provides `lam_par_for`, a low-latency persistent spin-then-park P-core thread
// pool using 128-byte cache-line-isolated per-worker slots (zero shared atomic RMWs and zero
// idle-worker wakeups when `chunks < nworkers`), or OpenMP when compiled with `-fopenmp`.
// All symbols are `static` so multiple generated C99 translation units (e.g. primal.c + vjp.c)
// can be linked into the same binary without symbol collisions.
// Runtime thread count can be overridden via `LAM_THREADS` (`LAM_THREADS=1` forces sequential).
const cLayParRuntime = `typedef void (*lam_par_fn_t)(void* ctx, int32_t start, int32_t end);

static inline int32_t lam_par_num_threads(void) {
    static int32_t cached = 0;
    int32_t n = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (__builtin_expect(n > 0, 1)) return n;
    const char* env = getenv("LAM_THREADS");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v >= 1) {
            n = (v > 64) ? 64 : v;
            __atomic_store_n(&cached, n, __ATOMIC_RELAXED);
            return n;
        }
    }
#if defined(_OPENMP)
    int hw = omp_get_max_threads();
    n = (hw > 1) ? ((hw > 64) ? 64 : hw) : 1;
#elif defined(__APPLE__)
    int32_t pcores = 0;
    size_t plen = sizeof(pcores);
    long hw = 0;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &plen, NULL, 0) == 0 && pcores > 0) {
        hw = (long)pcores;
    } else {
        hw = sysconf(_SC_NPROCESSORS_ONLN);
    }
    n = (hw > 1) ? (int32_t)((hw > 64) ? 64 : hw) : 1;
#elif defined(LAM_USE_PTHREADS)
    long hw = sysconf(_SC_NPROCESSORS_ONLN);
    n = (hw > 1) ? (int32_t)((hw > 64) ? 64 : hw) : 1;
#else
    n = 1;
#endif
    __atomic_store_n(&cached, n, __ATOMIC_RELAXED);
    return n;
}

#if !defined(_OPENMP) && (defined(__APPLE__) || defined(LAM_USE_PTHREADS))
static inline void lam_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

typedef struct {
    uint64_t req_gen;
    uint64_t ack_gen;
    uint64_t local_gen;
    int32_t sleeping;
    char _pad[100];
} lam_worker_slot_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    int32_t inited;
    int32_t busy;
    int32_t nworkers;
    char _pad0[64];
    lam_par_fn_t fn;
    void* ctx;
    int32_t n;
    int32_t chunk;
    char _pad1[96];
    lam_worker_slot_t slots[64];
} lam_pool_t;

typedef struct {
    lam_pool_t* pool;
    int32_t wid;
} lam_worker_arg_t;

static lam_pool_t lam_g_pool = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0, 0 };
static lam_worker_arg_t lam_g_wargs[64];
static int lam_g_atfork_reg = 0;

static void lam_pool_atfork_prepare(void) {
    pthread_mutex_lock(&lam_g_pool.mu);
}

static void lam_pool_atfork_parent(void) {
    pthread_mutex_unlock(&lam_g_pool.mu);
}

static void lam_pool_atfork_child(void) {
    lam_pool_t* p = &lam_g_pool;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    p->inited = 0;
    p->busy = 0;
    p->nworkers = 0;
    p->fn = NULL;
    p->ctx = NULL;
    p->n = 0;
    p->chunk = 0;
    memset(p->slots, 0, sizeof(p->slots));
}

static void* lam_pool_worker(void* varg) {
    const lam_worker_arg_t* a = (const lam_worker_arg_t*)varg;
    lam_pool_t* p = a->pool;
    const int32_t wid = a->wid;
    lam_worker_slot_t* sl = &p->slots[wid];
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    uint64_t my_gen = 0;
    for (;;) {
        uint64_t g = __atomic_load_n(&sl->req_gen, __ATOMIC_ACQUIRE);
        if (g == my_gen) {
            int spun = 0;
            while ((g = __atomic_load_n(&sl->req_gen, __ATOMIC_ACQUIRE)) == my_gen && spun < 250000) {
                lam_cpu_relax();
                spun++;
            }
            if (g == my_gen) {
                pthread_mutex_lock(&p->mu);
                __atomic_store_n(&sl->sleeping, 1, __ATOMIC_SEQ_CST);
                while ((g = __atomic_load_n(&sl->req_gen, __ATOMIC_SEQ_CST)) == my_gen) {
                    pthread_cond_wait(&p->cv_work, &p->mu);
                }
                __atomic_store_n(&sl->sleeping, 0, __ATOMIC_RELAXED);
                pthread_mutex_unlock(&p->mu);
            }
        }
        my_gen = g;
        int32_t s = wid * p->chunk;
        int32_t e = s + p->chunk;
        if (e > p->n) e = p->n;
        if (s < e) p->fn(p->ctx, s, e);
        __atomic_store_n(&sl->ack_gen, g, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void lam_pool_ensure_init(lam_pool_t* p, int32_t nth) {
    if (__builtin_expect(__atomic_load_n(&p->inited, __ATOMIC_ACQUIRE) != 0, 1)) return;
    pthread_mutex_lock(&p->mu);
    if (!p->inited) {
        if (!lam_g_atfork_reg) {
            (void)pthread_atfork(lam_pool_atfork_prepare, lam_pool_atfork_parent, lam_pool_atfork_child);
            lam_g_atfork_reg = 1;
        }
        pthread_attr_t attr;
        int has_attr = (pthread_attr_init(&attr) == 0);
        if (has_attr) {
            size_t cur_stack = 0;
            const size_t min_stack = (size_t)8u * 1024u * 1024u;
            if (pthread_attr_getstacksize(&attr, &cur_stack) != 0 || cur_stack < min_stack) {
                (void)pthread_attr_setstacksize(&attr, min_stack);
            }
            (void)pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        }
        int32_t nw = nth - 1;
        if (nw > 63) nw = 63;
        int32_t created = 0;
        for (int32_t w = 1; w <= nw; w++) {
            lam_g_wargs[w].pool = p;
            lam_g_wargs[w].wid = w;
            pthread_t tid;
            if (pthread_create(&tid, has_attr ? &attr : NULL, lam_pool_worker, &lam_g_wargs[w]) == 0) {
                if (!has_attr) pthread_detach(tid);
                created++;
            } else {
                break;
            }
        }
        if (has_attr) pthread_attr_destroy(&attr);
        p->nworkers = created;
        __atomic_store_n(&p->inited, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&p->mu);
}
#endif

static inline void lam_par_for(int32_t n, int32_t min_total, int32_t min_chunk, lam_par_fn_t fn, void* ctx) {
    if (n <= 0) return;
    int32_t nth = lam_par_num_threads();
    if (nth <= 1 || n < min_total) {
        fn(ctx, 0, n);
        return;
    }
    int32_t max_chunks = (min_chunk > 0) ? (n / min_chunk) : n;
    if (max_chunks < 2) {
        fn(ctx, 0, n);
        return;
    }
    int32_t chunks = (nth < max_chunks) ? nth : max_chunks;
    int32_t chunk = (n + chunks - 1) / chunks;
    chunks = (n + chunk - 1) / chunk;
    if (chunks < 2) {
        fn(ctx, 0, n);
        return;
    }
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(chunks)
    for (int32_t c = 0; c < chunks; c++) {
        int32_t start = c * chunk;
        int32_t end = start + chunk;
        if (end > n) end = n;
        if (start < end) fn(ctx, start, end);
    }
#elif defined(__APPLE__) || defined(LAM_USE_PTHREADS)
    lam_pool_t* p = &lam_g_pool;
    lam_pool_ensure_init(p, nth);
    if (p->nworkers <= 0 || __atomic_exchange_n(&p->busy, 1, __ATOMIC_ACQUIRE) != 0) {
        fn(ctx, 0, n);
        return;
    }
    int32_t max_active = p->nworkers + 1;
    if (chunks > max_active) {
        chunks = max_active;
        chunk = (n + chunks - 1) / chunks;
        chunks = (n + chunk - 1) / chunk;
    }
    p->fn = fn;
    p->ctx = ctx;
    p->n = n;
    p->chunk = chunk;
    int need_wake = 0;
    for (int32_t w = 1; w < chunks; w++) {
        uint64_t g = ++p->slots[w].local_gen;
        __atomic_store_n(&p->slots[w].req_gen, g, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&p->slots[w].sleeping, __ATOMIC_SEQ_CST) != 0) {
            need_wake = 1;
        }
    }
    if (need_wake) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
    }
    int32_t e0 = (chunk < n) ? chunk : n;
    fn(ctx, 0, e0);
    for (int32_t w = 1; w < chunks; w++) {
        uint64_t want = p->slots[w].local_gen;
        while (__atomic_load_n(&p->slots[w].ack_gen, __ATOMIC_ACQUIRE) != want) {
            lam_cpu_relax();
        }
    }
    __atomic_store_n(&p->busy, 0, __ATOMIC_RELEASE);
#else
    fn(ctx, 0, n);
#endif
}
`

type layParOutBuf struct {
	Name  string
	CType string
}

func isFoldableConstHostShape(s Shape, target Target) bool {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindInt, KindBool:
		return true
	case KindFloat64, KindFloat:
		return target == TargetC
	case KindPair:
		return isFoldableConstHostShape(*s.Left, target) && isFoldableConstHostShape(*s.Right, target)
	default:
		return false
	}
}

func formatConstHostValC(v Value, s Shape, target Target) (string, bool) {
	if v.Fault != 0 {
		return "", false
	}
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindInt:
		if v.Kind != KindInt {
			return "", false
		}
		if v.I32 == math.MinInt32 {
			return "(-2147483647 - 1)", true
		}
		return strconv.FormatInt(int64(v.I32), 10), true
	case KindBool:
		if v.Kind != KindBool {
			return "", false
		}
		if v.Bool {
			return "1u", true
		}
		return "0u", true
	case KindFloat64, KindFloat:
		if target != TargetC {
			return "", false
		}
		x := v.AsF64()
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return "", false
		}
		if x == 0.0 {
			if math.Signbit(x) {
				return "-0.0", true
			}
			return "0.0", true
		}
		lit := strconv.FormatFloat(x, 'g', 17, 64)
		if !strings.ContainsAny(lit, ".eE") {
			lit += ".0"
		}
		return lit, true
	case KindPair:
		if v.Kind != KindPair || v.Left == nil || v.Right == nil {
			return "", false
		}
		l, ok := formatConstHostValC(*v.Left, *s.Left, target)
		if !ok {
			return "", false
		}
		r, ok := formatConstHostValC(*v.Right, *s.Right, target)
		if !ok {
			return "", false
		}
		return "{ " + l + ", " + r + " }", true
	default:
		return "", false
	}
}

// buildLayParStageHelperC outlines an embarrassingly-parallel `_gid in [0, n)` C99 `.lay` stage
// (`LayStmtMatView`, `LayStmtUnzip`, `LayStmtCollect`, `LayStmtScatterAdd`) into a file-scope
// `static void <workerName>_work(void*, int32_t, int32_t)` helper plus ctx struct, and returns
// both the helper declaration and the call-site lines invoking `lam_par_for`.
func buildLayParStageHelperC(
	plan *LayKernelPlan,
	target Target,
	reg *layCTypeReg,
	workerName string,
	nExpr string,
	views []*LayBufView,
	bufCaps []LayCapturedBuf,
	hostCaps []string,
	extraHostVars []string,
	outBufs []layParOutBuf,
	constHostVals map[string]Value,
	constLines []string,
	loopLines []string,
	minTotal int,
	minChunk int,
) (helperSrc string, callLines []string) {
	ctxType := workerName + "_ctx_t"
	workFn := workerName + "_work"

	type ctxField struct {
		decl   string
		unpack string
		init   string
	}
	var fields []ctxField
	var constLocalDecls []string
	seenName := map[string]bool{}
	addField := func(name, decl, unpack, init string) {
		if name == "" || seenName[name] {
			return
		}
		seenName[name] = true
		fields = append(fields, ctxField{decl: decl, unpack: unpack, init: init})
	}

	for _, dp := range plan.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		addField(dn, "int32_t "+dn+";", fmt.Sprintf("const int32_t %s = _c->%s; (void)%s;", dn, dn, dn), dn)
	}

	for _, ob := range outBufs {
		if ob.Name == "" || ob.CType == "" {
			continue
		}
		addField(ob.Name,
			fmt.Sprintf("%s* %s;", ob.CType, ob.Name),
			fmt.Sprintf("%s* restrict %s = _c->%s; (void)%s;", ob.CType, ob.Name, ob.Name, ob.Name),
			ob.Name,
		)
	}

	physBufs := collectViewPhysBufs(views, bufCaps)
	for _, bid := range physBufs {
		meta := plan.Bufs[bid]
		if sz, _ := LayElemLayout(meta.ElemShape, target); sz > 0 {
			cTy := reg.cType(meta.ElemShape)
			addField(bid,
				fmt.Sprintf("const %s* %s;", cTy, bid),
				fmt.Sprintf("const %s* restrict %s = _c->%s; (void)%s;", cTy, bid, bid, bid),
				bid,
			)
		}
	}

	hostVars := collectViewHostVars(views, hostCaps)
	for _, bc := range bufCaps {
		if bc.Dim.HostVar != "" {
			hostVars = append(hostVars, bc.Dim.HostVar)
		}
	}
	hostVars = append(hostVars, extraHostVars...)
	for _, hv := range hostVars {
		if hv == "" || seenName[hv] {
			continue
		}
		sh, ok := plan.HostShapes[hv]
		if !ok {
			continue
		}
		shC := DefaultConcreteShape(sh)
		if cv, hasConst := constHostVals[hv]; hasConst {
			if cInit, okInit := formatConstHostValC(cv, shC, target); okInit {
				seenName[hv] = true
				seenName[hv+"_flt"] = true
				seenName[hv+"_eflt"] = true
				if sz, _ := LayElemLayout(shC, target); sz > 0 {
					cTy := reg.cType(shC)
					constLocalDecls = append(constLocalDecls, fmt.Sprintf("const %s %s = %s; (void)%s;", cTy, hv, cInit, hv))
				}
				constLocalDecls = append(constLocalDecls, fmt.Sprintf("const uint32_t %s_flt = 0u; (void)%s_flt;", hv, hv))
				if isCompositeHostFaultShape(shC) {
					fTy := reg.faultType(shC)
					constLocalDecls = append(constLocalDecls, fmt.Sprintf("const %s %s_eflt = {0}; (void)%s_eflt;", fTy, hv, hv))
				}
				continue
			}
		}
		if sz, _ := LayElemLayout(shC, target); sz > 0 {
			cTy := reg.cType(shC)
			addField(hv,
				fmt.Sprintf("%s %s;", cTy, hv),
				fmt.Sprintf("const %s %s = _c->%s; (void)%s;", cTy, hv, hv, hv),
				hv,
			)
		} else {
			seenName[hv] = true
		}
		fltName := hv + "_flt"
		addField(fltName,
			fmt.Sprintf("uint32_t %s;", fltName),
			fmt.Sprintf("const uint32_t %s = _c->%s; (void)%s;", fltName, fltName, fltName),
			fltName,
		)
		if isCompositeHostFaultShape(shC) {
			efltName := hv + "_eflt"
			fTy := reg.faultType(shC)
			addField(efltName,
				fmt.Sprintf("%s %s;", fTy, efltName),
				fmt.Sprintf("const %s %s = _c->%s; (void)%s;", fTy, efltName, efltName, efltName),
				efltName,
			)
		}
	}

	addField("fault_bits",
		"uint32_t* fault_bits;",
		"uint32_t* fault_bits = _c->fault_bits; (void)fault_bits;",
		"fault_bits",
	)

	var sb strings.Builder
	fmt.Fprintf(&sb, "typedef struct {\n")
	for _, f := range fields {
		fmt.Fprintf(&sb, "    %s\n", f.decl)
	}
	fmt.Fprintf(&sb, "} %s;\n\n", ctxType)

	fmt.Fprintf(&sb, "static void %s(void* _vctx, int32_t _start, int32_t _end) {\n", workFn)
	fmt.Fprintf(&sb, "    const %s* _c = (const %s*)_vctx;\n", ctxType, ctxType)
	for _, f := range fields {
		fmt.Fprintf(&sb, "    %s\n", f.unpack)
	}
	for _, cd := range constLocalDecls {
		fmt.Fprintf(&sb, "    %s\n", cd)
	}
	for _, cl := range constLines {
		fmt.Fprintf(&sb, "    %s\n", strings.TrimSpace(cl))
	}
	sb.WriteString("    uint32_t _chunk_flt = 0u;\n")
	sb.WriteString("    for (int _gid = _start; _gid < _end; _gid++) {\n")
	for _, ln := range loopLines {
		fmt.Fprintf(&sb, "        %s\n", strings.TrimLeft(ln, " "))
	}
	sb.WriteString("    }\n")
	sb.WriteString("    if (__builtin_expect(_chunk_flt != 0u, 0) && fault_bits != NULL) {\n")
	sb.WriteString("        __atomic_fetch_or(fault_bits, _chunk_flt, __ATOMIC_RELAXED);\n")
	sb.WriteString("    }\n")
	sb.WriteString("}")

	var inits []string
	for _, f := range fields {
		inits = append(inits, f.init)
	}
	callLines = []string{
		"{",
		fmt.Sprintf("    %s _pctx = { %s };", ctxType, strings.Join(inits, ", ")),
		fmt.Sprintf("    lam_par_for((int32_t)(%s), %d, %d, %s, &_pctx);", nExpr, minTotal, minChunk, workFn),
		"}",
	}
	return sb.String(), callLines
}
