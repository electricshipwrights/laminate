#!/usr/bin/env python3
"""
Builds `docs/index.html` and `docs/.nojekyll` for the Laminate Value Smalltalk language & compiler repository.
Self-contained: zero external dependencies or physics-corpus files required.
"""
import html
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(ROOT, "docs")

# ---------------------------------------------------------------------------
# Lightweight Deterministic Syntax Highlighters (Value Smalltalk, Metal C++, CLI)
# ---------------------------------------------------------------------------
LAM_KEYWORDS = {"module", "import", "as", "shape", "self"}
LAM_TYPES = {"f32", "f64", "i32", "bool", "ZeroCot", "Float", "Number", "Value"}
LAM_PRIMS = {
    "+", "-", "*", "/", "%", "negated",
    "sin", "cos", "exp", "sqrt", "f32", "f64",
    "=", "~=", "<", ">", "<=", ">=", "not", "&",
    "select:", "else:", "ifTrue:", "ifFalse:",
    "value", "value:",
    "iota", "length", "at:", "rotate:", "sliceFrom:", "dropLast:", "shift3d:", "by:",
    "collect:", "with:", "inject:", "into:", "scan:",
}

NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:e[+-]?\d+)?f?$", re.IGNORECASE)

LAM_TOKEN_RE = re.compile(
    r'("[^"]*"'
    r"|'[^']*'"
    r"|#[a-zA-Z_]\w*"
    r"|:=|>>|->|~=|<=|>="
    r"|:[a-zA-Z_]\w*"
    r"|\b[a-zA-Z_]\w*:"
    r"|-?\d+(?:\.\d+)?(?:e[+-]?\d+)?"
    r"|\b[a-zA-Z_]\w*\b"
    r"|[\[\]\{\}]"
    r"|[+\-*/%=<>|&])",
    re.DOTALL,
)


def hl_lam(code: str) -> str:
    out = []
    last = 0
    for m in LAM_TOKEN_RE.finditer(code):
        if m.start() > last:
            out.append(html.escape(code[last:m.start()]))
        tok = m.group(0)
        esc = html.escape(tok)
        if tok.startswith('"'):
            out.append(f'<span class="hl-cmt">{esc}</span>')
        elif tok.startswith("'"):
            out.append(f'<span class="hl-str">{esc}</span>')
        elif tok.startswith("#"):
            out.append(f'<span class="hl-num">{esc}</span>')
        elif tok == "kernel":
            out.append(f'<span class="hl-entry">{esc}</span>')
        elif tok in LAM_KEYWORDS or tok in (":=", ">>", "->"):
            out.append(f'<span class="hl-kw">{esc}</span>')
        elif tok in ("[", "]", "{", "}"):
            out.append(f'<span class="hl-brk">{esc}</span>')
        elif tok.startswith(":"):
            out.append(f'<span class="hl-def">{esc}</span>')
        elif tok in ("true", "false") or NUM_RE.match(tok):
            out.append(f'<span class="hl-num">{esc}</span>')
        elif tok in LAM_TYPES or (tok[0].isupper() and not tok.endswith(":")):
            out.append(f'<span class="hl-def">{esc}</span>')
        elif tok in LAM_PRIMS:
            out.append(f'<span class="hl-prim">{esc}</span>')
        else:
            out.append(f'<span class="hl-word">{esc}</span>')
        last = m.end()
    if last < len(code):
        out.append(html.escape(code[last:]))
    return "".join(out)


METAL_KW = {
    "kernel", "void", "device", "const", "uint", "uint32_t", "atomic_uint", "int", "float", "bool",
    "for", "if", "else", "return", "inline", "using", "namespace", "metal",
}
METAL_FN = {
    "sqrt", "sin", "cos", "exp", "max", "min", "fabs",
    "thread_position_in_grid", "buffer", "lam_isfinite_f32", "atomic_fetch_or_explicit",
}


def hl_c_like(code: str, keywords: set, types_or_fns: set) -> str:
    token_re = re.compile(
        r'(//[^\n]*|#[a-zA-Z_][^\n]*|"(?:\\.|[^"\\])*"|@[a-zA-Z_]\w*|\b[A-Za-z_]\w*\b|-?\d+(?:\.\d+)?(?:e[+-]?\d+)?f?)'
    )
    out = []
    last = 0
    for m in token_re.finditer(code):
        if m.start() > last:
            out.append(html.escape(code[last:m.start()]))
        tok = m.group(0)
        esc = html.escape(tok)
        if tok.startswith("//"):
            out.append(f'<span class="hl-cmt">{esc}</span>')
        elif tok.startswith("#"):
            out.append(f'<span class="hl-kw">{esc}</span>')
        elif tok.startswith('"'):
            out.append(f'<span class="hl-str">{esc}</span>')
        elif tok.startswith("@"):
            out.append(f'<span class="hl-kw">{esc}</span>')
        elif tok in keywords:
            out.append(f'<span class="hl-kw">{esc}</span>')
        elif tok in types_or_fns:
            out.append(f'<span class="hl-prim">{esc}</span>')
        elif NUM_RE.match(tok):
            out.append(f'<span class="hl-num">{esc}</span>')
        else:
            out.append(esc)
        last = m.end()
    if last < len(code):
        out.append(html.escape(code[last:]))
    return "".join(out)


def hl_cli(text: str) -> str:
    out = []
    for raw in text.splitlines():
        esc = html.escape(raw)
        if raw.startswith("$ "):
            out.append(f'<span class="hl-entry">{esc}</span>')
        elif raw.startswith("#"):
            out.append(f'<span class="hl-cmt">{esc}</span>')
        elif "PASS" in raw or raw.startswith("Compiled ") or raw.startswith("Wrote "):
            out.append(f'<span class="hl-def">{esc}</span>')
        elif "W_dyn" in raw or "L_static:" in raw or "Combined Score:" in raw or "Summary:" in raw:
            out.append(f'<span class="hl-prim">{esc}</span>')
        else:
            out.append(esc)
    return "\n".join(out)


WORKED_DRAFT_LAM = """"Draft: Three 2D wave/geometry kernels written without shared plies or hoisting"
module WorkedDraft

shape Complex { Float re. Float im }
shape WaveMode { Complex amp. Complex kVec }

"1. Recomputes phi cos and phi sin inside per-vertex collect:"
kernel heelPts: Complex[N] pts by: f32 phi -> Complex[N] [
    pts collect: [ :p |
        | c s |
        c := phi cos.
        s := phi sin.
        Complex re: p re * c - (p im * s) im: p re * s + (p im * c)
    ]
]

"2. Runs TWO separate with:collect: + inject:into: passes for Re and Im sums"
kernel waveEnergy: Complex[N] amps phases: f32[N] thetas -> f32 [
    | reTerms imTerms sumRe sumIm |
    reTerms := amps with: thetas collect: [ :a :th | a re * th cos - (a im * th sin) ].
    imTerms := amps with: thetas collect: [ :a :th | a re * th sin + (a im * th cos) ].
    sumRe := reTerms inject: 0.0 into: [ :s :v | s + v ].
    sumIm := imTerms inject: 0.0 into: [ :s :v | s + v ].
    sumRe * sumRe + (sumIm * sumIm)
]

"3. Evaluates 2D wake elevation zeta(x,y) = sum_m Re(A_m * exp(i*(kx*x + ky*y)))"
kernel wakeField: WaveMode[M] modes points: Complex[P] pts -> f32[P] [
    pts collect: [ :pt |
        modes inject: 0.0 into: [ :acc :m |
            | phase |
            phase := m kVec re * pt re + (m kVec im * pt im).
            acc + (m amp re * phase cos - (m amp im * phase sin))
        ]
    ]
]"""

WORKED_DRAFT_CLI = """$ ./lam check -corpus draft.lam -problems problems.json -all -backend both
  PASS  heelPts:by:                    1/1 tests  (L_static=15.50) [both]
  PASS  waveEnergy:phases:             1/1 tests  (L_static=33.90) [both]
  PASS  wakeField:points:              1/1 tests  (L_static=19.25) [both]

Summary: 3/3 passed | Shapes: 2 | Methods: 0 | Kernels: 3 | L_static: 68.95

$ ./lam stats -corpus draft.lam -problems problems.json
=== Laminate Static Cost Ledger (Module: WorkedDraft) ===
  L_compute:              64.50  (ALU=1.0, SFU [cos/sin]=3.0)
  L_plumbing:              4.45  (89 plumbing tokens * 0.05; identifier-length invariant)
  L_static:               68.95

=== Dynamic Op Cost (W_dyn, Hardware-Aligned) ===
  heelPts:by:                  W_dyn =     14.00  (phi cos + phi sin evaluated per vertex!)
  waveEnergy:phases:           W_dyn =     24.75  (2 separate with:collect: + inject:into: passes!)
  wakeField:points:            W_dyn =     45.00  (3 modes per field point)
  W_dyn_total:            83.75
  Combined Score:        152.70  (L_static 68.95 + W_dyn_total 83.75)
# ^ Instant VM feedback: heelPts:by: wastes 6.0 SFU ops/vertex on loop-invariant cos/sin,
#   and waveEnergy:phases: evaluates th cos / th sin twice across two passes."""

WORKED_OPT_LAM = """"Hoisted & Factored Value Smalltalk Corpus: SO(2) rotation == U(1) Complex phasor product"
module Worked

shape Complex { Float re. Float im }
shape WaveMode { Complex amp. Complex kVec }

Float >> cis [ Complex re: self cos im: self sin ]
Complex >> + other [ Complex re: self re + other re im: self im + other im ]
Complex >> * other [
    Complex
        re: self re * other re - (self im * other im)
        im: self re * other im + (self im * other re)
]
Complex >> mulRe: other [ self re * other re - (self im * other im) ]
Complex >> dot: other   [ self re * other re + (self im * other im) ]
Complex >> normSq       [ self re * self re + (self im * self im) ]

"1. Hoists phi cis outside collect: (2 SFU ops total instead of 2*N!)"
kernel heelPts: Complex[N] pts by: f32 phi -> Complex[N] [
    | rot |
    rot := phi cis.
    pts collect: [ :p | rot * p ]
]

"2. Single-pass Complex shape reduction (0 intermediate array allocations)"
kernel waveEnergy: Complex[N] amps phases: f32[N] thetas -> f32 [
    | modulated total |
    modulated := amps with: thetas collect: [ :a :th | a * th cis ].
    total := modulated inject: (Complex re: 0.0 im: 0.0) into: [ :acc :z | acc + z ].
    total normSq
]

"3. Reuses dot:, cis, and mulRe: in registers with 0 intermediate buffers"
kernel wakeField: WaveMode[M] modes points: Complex[P] pts -> f32[P] [
    pts collect: [ :pt |
        modes inject: 0.0 into: [ :acc :m |
            acc + (m amp mulRe: (m kVec dot: pt) cis)
        ]
    ]
]"""

WORKED_OPT_CLI = """$ ./lam check -corpus corpus.lam -problems problems.json -all -backend both
  PASS  heelPts:by:                    1/1 tests  (L_static=4.80) [both]
  PASS  waveEnergy:phases:             1/1 tests  (L_static=10.80) [both]
  PASS  wakeField:points:              1/1 tests  (L_static=9.55) [both]

$ ./lam stats -corpus corpus.lam -problems problems.json
=== Laminate Static Cost Ledger (Module: Worked) ===
  Shapes:                  0.30  |  Methods: 37.80 (6 [inst])  |  Kernels: 25.15
  L_compute:              58.50  |  L_plumbing: 4.75
  L_static:               63.25  (-8.3% static cost while factoring 6 reusable plies)

=== Dynamic Op Cost (W_dyn, Hardware-Aligned) ===
  heelPts:by:                  W_dyn =      8.00  (-42.9%: phi cis hoisted once!)
  waveEnergy:phases:           W_dyn =     16.75  (-32.3%: fused 1-pass Complex reduction!)
  wakeField:points:            W_dyn =     45.00  (0 B intermediate buffers, 0 dead ops)
  W_dyn_total:            69.75
  Combined Score:        133.00  (-12.9% combined score)"""

WORKED_S4_METAL_W1 = """// Generated by: ./lam compile -corpus corpus.lam -entry "heelPts:by:" -dims N=4
// Notice: Complex shape construction, slot reads (`re`/`im`), `rot := phi cis`, and
// `Complex >> *` all vanished on the SymVal stack -> 9 flat SSA registers!
kernel void lam_heelPts_by_2(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    device atomic_uint* fault_bits [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 4u) return;
    const float v_1 = cos(in_buf[8]);
    const float v_2 = sin(in_buf[8]);
    const int   v_3 = (0 + (((int)gid)) * 2);
    const float v_4 = (v_2 * in_buf[(v_3 + 1)]);
    const float v_5 = (v_1 * in_buf[v_3]);
    const float v_6 = (v_5 - v_4);
    const float v_7 = (v_2 * in_buf[v_3]);
    const float v_8 = (v_1 * in_buf[(v_3 + 1)]);
    const float v_9 = (v_8 + v_7);
    out_buf[(((int)gid) * 2)]       = v_6;
    out_buf[((((int)gid) * 2) + 1)] = v_9;
}"""

WORKED_S4_METAL_W3 = """// Generated by: ./lam compile -corpus corpus.lam -entry "wakeField:points:" -dims M=3,P=4
// Outer `collect:` -> Metal GPU grid (`gid`); inner `inject:into:` -> zero-spill
// register loop (`acc_2`), unboxing `WaveMode` & `Complex` to flat buffer loads!
kernel void lam_wakeField_points_2(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    device atomic_uint* fault_bits [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 4u) return;
    const int v_1 = (12 + (((int)gid)) * 2);
    float acc_2 = 0.0f;
    for (int ri_3 = 0; ri_3 < 3; ri_3++) {
        const int   v_4  = (0 + (ri_3) * 4);
        const float v_5  = (in_buf[((v_4 + 2) + 1)] * in_buf[(v_1 + 1)]);
        const float v_6  = (in_buf[(v_4 + 2)] * in_buf[v_1]);
        const float v_7  = (v_6 + v_5);
        const float v_8  = cos(v_7);
        const float v_9  = sin(v_7);
        const float v_10 = (in_buf[(v_4 + 1)] * v_9);
        const float v_11 = (in_buf[v_4] * v_8);
        const float v_12 = (v_11 - v_10);
        const float v_13 = (acc_2 + v_12);
        acc_2 = v_13;
    }
    out_buf[(((int)gid) * 1)] = acc_2;
}"""

SVG_COMPILER_ARCH = """<svg class="diagram-svg" viewBox="0 0 1120 330" role="img" aria-label="Laminate compilation pipeline from Value Smalltalk source through SymVal SROA unboxing, target-aware pull-array fusion, and ANF reverse AD to C99 and Apple Metal">
  <defs>
    <linearGradient id="archDark" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#0c4a6e"/>
    </linearGradient>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#0284c7"/>
    </marker>
    <marker id="arrEmerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#059669"/>
    </marker>
    <marker id="arrPurple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
  </defs>

  <!-- Stage 1: .lam Source -->
  <rect x="16" y="34" width="238" height="264" rx="13" fill="url(#archDark)" stroke="#0284c7" stroke-width="1.6"/>
  <text x="135" y="64" text-anchor="middle" font-size="11" font-weight="700" fill="#38bdf8" letter-spacing="0.06em">1 &middot; VALUE SMALLTALK (.LAM)</text>
  <text x="135" y="88" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="700" fill="#f8fafc">36 Primitives + Shapes</text>
  <line x1="34" y1="104" x2="236" y2="104" stroke="#1e3a5f" stroke-width="1"/>
  <text x="32" y="128" font-size="11.5" fill="#e2e8f0" font-weight="600">&bull; Pure Value Shapes (0 SSA ops)</text>
  <text x="42" y="146" font-family="JetBrains Mono, monospace" font-size="10.4" fill="#7dd3fc">shape Complex { Float re... }</text>
  <text x="32" y="174" font-size="11.5" fill="#e2e8f0" font-weight="600">&bull; Parallel Array SOACs</text>
  <text x="42" y="192" font-family="JetBrains Mono, monospace" font-size="10.3" fill="#7dd3fc">collect: inject:into: shift3d:by:</text>
  <text x="32" y="220" font-size="11.5" fill="#e2e8f0" font-weight="600">&bull; Typed Kernels &amp; Modules</text>
  <text x="42" y="238" font-size="10.6" fill="#94a3b8">kernel ... -&gt; R  &middot;  import &apos;...&apos;</text>
  <rect x="30" y="256" width="210" height="28" rx="7" fill="rgba(52,211,153,0.14)" stroke="rgba(52,211,153,0.4)"/>
  <text x="135" y="274" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="700" fill="#6ee7b7">0 Pointer / Aliasing Bugs</text>

  <!-- Arrow 1 -> 2 (Primal) & 1 -> 2b (lam grad) -->
  <path d="M 254 128 L 296 106" fill="none" stroke="#0284c7" stroke-width="1.9" marker-end="url(#arrBlue)"/>
  <path d="M 254 214 L 296 236" fill="none" stroke="#7c3aed" stroke-width="1.9" marker-end="url(#arrPurple)"/>

  <!-- Stage 2a: 64-Bit Partial Eval & SymVal SROA -->
  <rect x="302" y="34" width="268" height="122" rx="11" fill="#f0f9ff" stroke="#38bdf8" stroke-width="1.5"/>
  <text x="318" y="57" font-size="11" font-weight="700" fill="#0369a1" letter-spacing="0.04em">2A &middot; 64-BIT PEVAL &amp; SYMVAL SROA</text>
  <text x="318" y="79" font-size="12" font-weight="700" fill="#0f172a">Partial Eval, Fold Unroll &amp; Unboxing</text>
  <text x="318" y="99" font-size="10.7" fill="#334155">Folds <tspan font-family="JetBrains Mono, monospace">Known</tspan> ops w/ <tspan font-family="JetBrains Mono, monospace">KnownFault</tspan> (0 W_dyn);</text>
  <text x="318" y="116" font-size="10.7" fill="#334155">unrolls &le;32-trip folds &amp; unboxes <tspan font-family="JetBrains Mono, monospace">shape</tspan>s</text>
  <text x="318" y="136" font-family="JetBrains Mono, monospace" font-size="10.0" font-weight="700" fill="#0284c7">&rarr; Flat SSA scalar registers (0 heap / box)</text>

  <!-- Stage 2b: lam grad ANF Reverse-Mode AD -->
  <rect x="302" y="176" width="268" height="122" rx="11" fill="#faf5ff" stroke="#a855f7" stroke-width="1.5"/>
  <text x="318" y="199" font-size="11" font-weight="700" fill="#6d28d9" letter-spacing="0.04em">2B &middot; ./LAM GRAD ANF REVERSE AD</text>
  <text x="318" y="221" font-size="12" font-weight="700" fill="#1e1b4b">0_adj Pruning &amp; Guarded Adjoints</text>
  <text x="318" y="241" font-family="JetBrains Mono, monospace" font-size="9.8" fill="#4c1d95">Grad &amp; Tape shapes &middot; ZeroCot + 0_adj</text>
  <text x="318" y="260" font-size="10.7" fill="#334155">Skips unselected <tspan font-family="JetBrains Mono, monospace">select:else:</tspan> arm VJPs</text>
  <text x="318" y="280" font-family="JetBrains Mono, monospace" font-size="10.4" font-weight="700" fill="#6d28d9">&rarr; Feeds directly back into SymVal SROA</text>

  <!-- Loop arrow from 2b -> 2a & arrows -> Stage 3 -->
  <path d="M 436 176 L 436 160" fill="none" stroke="#7c3aed" stroke-width="1.7" stroke-dasharray="4,2" marker-end="url(#arrPurple)"/>
  <line x1="570" y1="95" x2="612" y2="142" stroke="#0284c7" stroke-width="1.9" marker-end="url(#arrBlue)"/>
  <line x1="570" y1="237" x2="612" y2="190" stroke="#7c3aed" stroke-width="1.9" marker-end="url(#arrPurple)"/>

  <!-- Stage 3: Constant Hoisting & Target-Aware Pull-Array Lowering -->
  <rect x="618" y="76" width="224" height="180" rx="11" fill="#f8fafc" stroke="#64748b" stroke-width="1.5"/>
  <text x="632" y="100" font-size="10.8" font-weight="700" fill="#334155" letter-spacing="0.04em">3 &middot; CONST &amp; PULL FUSION</text>
  <text x="632" y="122" font-size="11.8" font-weight="700" fill="#0f172a">Constant &amp; SOAC Lowering</text>
  <text x="632" y="144" font-size="10.6" fill="#334155">&bull; <tspan font-weight="700">Known LUTs:</tspan> Metal <tspan font-family="JetBrains Mono, monospace">constant</tspan></text>
  <text x="642" y="160" font-size="10.5" fill="#475569">&amp; C99 <tspan font-family="JetBrains Mono, monospace">static const</tspan> memory</text>
  <text x="632" y="182" font-size="10.6" fill="#334155">&bull; <tspan font-weight="700">TargetMetal:</tspan> streams lazy</text>
  <text x="642" y="198" font-size="10.5" fill="#475569">pull-arrays (&gt;64f) in regs</text>
  <text x="632" y="220" font-size="10.6" fill="#334155">&bull; <tspan font-weight="700">shift3d:by:</tspan> 1-float stencil</text>
  <text x="642" y="236" font-size="10.6" fill="#047857" font-weight="600">0 B per-thread stack/DRAM spill</text>

  <!-- Arrows 3 -> 4a / 4b -->
  <path d="M 842 136 L 882 96" fill="none" stroke="#059669" stroke-width="1.9" marker-end="url(#arrEmerald)"/>
  <path d="M 842 196 L 882 234" fill="none" stroke="#059669" stroke-width="1.9" marker-end="url(#arrEmerald)"/>

  <!-- Stage 4a: Apple Metal GPU -->
  <rect x="888" y="34" width="216" height="122" rx="11" fill="#ecfdf5" stroke="#10b981" stroke-width="1.6"/>
  <text x="902" y="57" font-size="11" font-weight="700" fill="#047857" letter-spacing="0.05em">4A &middot; APPLE METAL GPU</text>
  <text x="902" y="79" font-size="12" font-weight="700" fill="#064e3b">Fused .metal (f32 + df64)</text>
  <text x="902" y="99" font-size="10.7" fill="#065f46">&bull; MTLMathModeSafe + precise fma</text>
  <text x="902" y="117" font-size="10.7" fill="#065f46">&bull; Zero-atomic GPU reverse AD</text>
  <text x="902" y="135" font-size="10.7" font-weight="700" fill="#047857">&bull; IEEE f64 &amp; fault_bits ABI</text>

  <!-- Stage 4b: Vectorized C99 -->
  <rect x="888" y="176" width="216" height="122" rx="11" fill="#f0fdf4" stroke="#34d399" stroke-width="1.5"/>
  <text x="902" y="199" font-size="11" font-weight="700" fill="#047857" letter-spacing="0.05em">4B &middot; 64-BIT C99 &amp; C-EMU</text>
  <text x="902" y="221" font-size="12" font-weight="700" fill="#064e3b">clang -O3 -ffp-contract=off</text>
  <text x="902" y="241" font-size="10.7" fill="#065f46">&bull; 64-bit double* oracle + c-emu</text>
  <text x="902" y="259" font-size="10.7" fill="#065f46">&bull; 100%-coord 4-step FD (G4)</text>
  <text x="902" y="277" font-size="10.7" font-weight="700" fill="#047857">&bull; G2/G5/G6 parity vs Metal</text>
</svg>"""

SVG_AGENT_WORKFLOW = """<svg class="diagram-svg" viewBox="0 0 1080 286" role="img" aria-label="Agent-native Laminate co-design loop combining Value Smalltalk domain synthesis with deterministic lam check verification, W_dyn dynamic op costing, lam grad AD, and Metal GPU compilation">
  <defs>
    <marker id="wfArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#0284c7"/>
    </marker>
    <marker id="wfFeedback" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
    <marker id="wfGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#059669"/>
    </marker>
  </defs>

  <!-- Swimlane background -->
  <rect x="14" y="16" width="1052" height="254" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>

  <!-- Box 1: Agent Draft & Algebraic Factoring -->
  <rect x="32" y="64" width="234" height="146" rx="11" fill="#faf5ff" stroke="#8b5cf6" stroke-width="1.9"/>
  <rect x="46" y="76" width="112" height="20" rx="9" fill="#ede9fe"/>
  <text x="102" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="700" fill="#6d28d9">1 &middot; AGENT-DRIVEN</text>
  <text x="46" y="114" font-size="12.5" font-weight="700" fill="#1e1b4b">Value Smalltalk Synthesis</text>
  <text x="46" y="135" font-size="10.8" fill="#475569">&bull; Express domain math with</text>
  <text x="54" y="151" font-size="10.8" fill="#475569"><tspan font-family="JetBrains Mono, monospace">shape</tspan>s, plies &amp; <tspan font-family="JetBrains Mono, monospace">collect:</tspan></text>
  <text x="46" y="171" font-size="10.8" fill="#475569">&bull; Hoist loop invariants, Horner</text>
  <text x="54" y="187" font-size="10.8" fill="#475569">bases &amp; single-pass folds</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="266" y1="137" x2="304" y2="137" stroke="#0284c7" stroke-width="2.0" marker-end="url(#wfArr)"/>

  <!-- Box 2: Deterministic DAG, Shape & VM Gate -->
  <rect x="310" y="64" width="224" height="146" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="1.9"/>
  <rect x="324" y="76" width="128" height="20" rx="9" fill="#e0f2fe"/>
  <text x="388" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="700" fill="#0369a1">2 &middot; DETERMINISTIC</text>
  <text x="324" y="114" font-size="12.5" font-weight="700" fill="#0f172a">./lam check -grad -all</text>
  <text x="324" y="135" font-size="10.6" fill="#334155">&bull; Scope, DAG &amp; G2/G5/G6 gates</text>
  <text x="332" y="151" font-size="10.2" fill="#475569">(<tspan font-family="JetBrains Mono, monospace">1e-6</tspan>, repeat &amp; <tspan font-family="JetBrains Mono, monospace">fault_bits</tspan>)</text>
  <text x="324" y="171" font-size="10.6" fill="#334155">&bull; G4 100%-coord 4-step C99 FD</text>
  <text x="324" y="187" font-size="10.6" fill="#0369a1" font-weight="600">&bull; VM + C99 + Metal vjp: parity</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="534" y1="137" x2="572" y2="137" stroke="#0284c7" stroke-width="2.0" marker-end="url(#wfArr)"/>

  <!-- Box 3: Hardware-Aligned Static + Dynamic Cost Ledger -->
  <rect x="578" y="64" width="236" height="146" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="1.9"/>
  <rect x="592" y="76" width="128" height="20" rx="9" fill="#e0f2fe"/>
  <text x="656" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="700" fill="#0369a1">3 &middot; DETERMINISTIC</text>
  <text x="592" y="114" font-size="12.5" font-weight="700" fill="#0f172a">./lam stats -problems</text>
  <text x="592" y="135" font-size="10.8" fill="#334155">&bull; <tspan font-family="JetBrains Mono, monospace" font-weight="700">L_static:</tspan> name-length invariant</text>
  <text x="592" y="153" font-size="10.8" fill="#334155">&bull; <tspan font-family="JetBrains Mono, monospace" font-weight="700">W_dyn:</tspan> VM dynamic ops/elem</text>
  <text x="602" y="169" font-family="JetBrains Mono, monospace" font-size="10.1" fill="#0369a1">f32=1/4, df64=6/28, at:=1.5</text>
  <text x="592" y="187" font-size="10.6" fill="#475569">Exposes unhoisted work instantly</text>

  <!-- Feedback arc 3 -> 1 -->
  <path d="M 696 64 C 696 28, 148 28, 148 58" fill="none" stroke="#7c3aed" stroke-width="1.9" stroke-dasharray="5,3" marker-end="url(#wfFeedback)"/>
  <text x="422" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="#5b21b6">Target-portable algorithmic iteration (descriptive names cost 0 extra tokens &middot; zero GPU timer noise)</text>

  <!-- Arrow 3 -> 4 -->
  <line x1="814" y1="137" x2="852" y2="137" stroke="#059669" stroke-width="2.1" marker-end="url(#wfGreen)"/>

  <!-- Box 4: Deterministic AD & Native GPU Compilation -->
  <rect x="858" y="64" width="190" height="146" rx="11" fill="#ecfdf5" stroke="#059669" stroke-width="1.9"/>
  <rect x="872" y="76" width="136" height="20" rx="9" fill="#d1fae5"/>
  <text x="940" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.6" font-weight="700" fill="#065f46">4 &middot; 100% AUTOMATIC</text>
  <text x="872" y="114" font-size="12.4" font-weight="700" fill="#064e3b">grad / compile (.lam + .lay)</text>
  <text x="872" y="135" font-size="10.8" fill="#065f46">&bull; Nominal Grad &amp; Tape shapes</text>
  <text x="872" y="153" font-size="10.8" fill="#065f46">&bull; Standalone C99 (<tspan font-family="JetBrains Mono, monospace">-O3</tspan>)</text>
  <text x="872" y="171" font-size="10.8" fill="#065f46">&bull; Fused <tspan font-family="JetBrains Mono, monospace">.metal</tspan> shaders &amp;</text>
  <text x="880" y="187" font-size="10.8" fill="#065f46">multi-stage GPU pipelines</text>

  <text x="540" y="248" text-anchor="middle" font-size="10.8" fill="#475569">Because <tspan font-family="JetBrains Mono, monospace" font-weight="600">check</tspan> and <tspan font-family="JetBrains Mono, monospace" font-weight="600">W_dyn</tspan> run deterministically on tiny unit-test tensors in milliseconds, humans and LLM agents iterate rapidly toward roofline GPU kernels.</text>
</svg>"""


BASE_CSS = f"""  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --ink: #0f172a;
    --ink-muted: #475569;
    --ink-subtle: #64748b;
    --border: #e2e8f0;
    --accent: #0284c7;
    --accent-dark: #0369a1;
    --teal: #0d9488;
    --emerald: #059669;
    --amber: #d97706;
    --rose: #e11d48;
    --code-bg: #0b1120;
    --code-header: #131c31;
    --code-border: #1e293b;
    --font-sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --font-serif: "Charter", "Bitstream Charter", "Sitka Text", Cambria, Georgia, serif;
    --font-mono: "JetBrains Mono", "SF Mono", "Fira Code", Menlo, Consolas, monospace;
  }}

  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
  }}

  .hero {{
    background: linear-gradient(155deg, #07101f 0%, #0c2340 55%, #0a3652 100%);
    color: #f8fafc;
    padding: 4.5rem 1.5rem 3.75rem;
    border-bottom: 1px solid #1e3a5f;
  }}
  .container {{
    max-width: 1120px;
    margin: 0 auto;
  }}
  .eyebrow {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 1.1rem;
  }}
  .hero h1 {{
    font-size: clamp(1.95rem, 3.6vw, 2.95rem);
    line-height: 1.16;
    letter-spacing: -0.025em;
    margin: 0 0 1.1rem;
    max-width: 960px;
  }}
  .hero p.lead {{
    font-size: 1.12rem;
    line-height: 1.65;
    color: #cbd5e1;
    max-width: 890px;
    margin: 0 0 2rem;
  }}

  .stat-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 1rem;
  }}
  .stat-card {{
    background: rgba(15, 23, 42, 0.62);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    backdrop-filter: blur(8px);
  }}
  .stat-card .val {{
    font-family: var(--font-mono);
    font-size: 1.85rem;
    font-weight: 700;
    color: #38bdf8;
    line-height: 1.15;
  }}
  .stat-card .val.emerald {{ color: #34d399; }}
  .stat-card .val.amber {{ color: #fbbf24; }}
  .stat-card .lbl {{
    font-size: 0.88rem;
    font-weight: 600;
    color: #f1f5f9;
    margin-top: 0.35rem;
  }}
  .stat-card .sub {{
    font-size: 0.78rem;
    color: #94a3b8;
    margin-top: 0.2rem;
  }}

  nav.toc {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 30;
  }}
  nav.toc .container {{
    display: flex;
    justify-content: space-between;
    gap: 0.75rem;
    overflow-x: auto;
    padding: 0.7rem 1.5rem;
    font-size: 0.80rem;
    font-weight: 600;
    white-space: nowrap;
  }}
  nav.toc a {{
    color: var(--ink-muted);
    text-decoration: none;
  }}
  nav.toc a:hover {{ color: var(--accent); }}

  main.container {{
    padding: 2.75rem 1.5rem 5rem;
  }}
  section {{
    margin-bottom: 3.75rem;
  }}
  h2 {{
    font-size: 1.65rem;
    letter-spacing: -0.02em;
    margin: 0 0 0.75rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--border);
  }}
  h3 {{
    font-size: 1.2rem;
    letter-spacing: -0.01em;
    margin: 1.9rem 0 0.6rem;
  }}
  p {{
    margin: 0 0 1rem;
    color: #1e293b;
  }}
  code.inline {{
    font-family: var(--font-mono);
    font-size: 0.86em;
    background: #e2e8f0;
    color: #0f172a;
    padding: 0.14em 0.42em;
    border-radius: 5px;
  }}
  .phase-card code.inline {{
    overflow-wrap: anywhere;
  }}

  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.5rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }}

  .viz-title {{
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--ink);
  }}

  .table-wrap {{
    overflow-x: auto;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin: 1.1rem 0 1.5rem;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.89rem;
  }}
  th, td {{
    padding: 0.72rem 0.95rem;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }}
  th {{
    background: #f1f5f9;
    font-weight: 700;
    color: #334155;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  tr:last-child td {{ border-bottom: none; }}
  td.num, th.num {{
    text-align: right;
    font-family: var(--font-mono);
    font-size: 0.85rem;
  }}
  tr.highlight-row {{
    background: #f0f9ff;
    font-weight: 600;
  }}
  .badge {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
  }}
  .badge-fast {{ background: #dcfce7; color: #166534; }}
  .badge-blue {{ background: #e0f2fe; color: #075985; }}
  .badge-amber {{ background: #fef3c7; color: #92400e; }}
  .badge-purple {{ background: #ede9fe; color: #5b21b6; }}

  .diagram-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.15rem 1.25rem 1rem;
    margin: 1.2rem 0 1.6rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    overflow-x: auto;
  }}
  .diagram-svg {{
    width: 100%;
    min-width: 760px;
    height: auto;
    display: block;
    font-family: var(--font-sans);
  }}
  .diagram-caption {{
    font-size: 0.81rem;
    color: var(--ink-subtle);
    margin-top: 0.65rem;
    padding-top: 0.55rem;
    border-top: 1px solid var(--border);
  }}

  .code-compare {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    margin: 1rem 0 1.75rem;
  }}
  @media (max-width: 980px) {{
    .code-compare {{ grid-template-columns: 1fr; }}
  }}
  .code-pane {{
    background: var(--code-bg);
    border: 1px solid var(--code-border);
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .code-head {{
    background: var(--code-header);
    border-bottom: 1px solid var(--code-border);
    padding: 0.6rem 0.95rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.79rem;
    color: #cbd5e1;
  }}
  .code-head .lang-tag {{
    font-family: var(--font-mono);
    font-weight: 700;
    color: #f8fafc;
  }}
  .code-head .meta-tag {{
    font-family: var(--font-mono);
    font-size: 0.73rem;
    padding: 0.14rem 0.48rem;
    border-radius: 6px;
    background: rgba(56, 189, 248, 0.14);
    color: #7dd3fc;
  }}
  .code-head .meta-tag.emerald {{
    background: rgba(52, 211, 153, 0.15);
    color: #6ee7b7;
  }}
  .code-head .meta-tag.amber {{
    background: rgba(251, 191, 36, 0.15);
    color: #fcd34d;
  }}
  pre.code-body {{
    margin: 0;
    padding: 0.95rem 1.05rem;
    overflow-x: auto;
    font-family: var(--font-mono);
    font-size: 0.77rem;
    line-height: 1.55;
    color: #e2e8f0;
    flex: 1;
  }}

  .tab-bar {{
    display: flex;
    gap: 0.4rem;
    background: #e2e8f0;
    padding: 0.3rem;
    border-radius: 9px;
    width: fit-content;
    margin-bottom: 0.75rem;
    flex-wrap: wrap;
  }}
  .tab-btn {{
    border: none;
    background: transparent;
    padding: 0.42rem 0.85rem;
    border-radius: 7px;
    font-family: var(--font-sans);
    font-size: 0.82rem;
    font-weight: 600;
    color: #475569;
    cursor: pointer;
  }}
  .tab-btn.active {{
    background: #ffffff;
    color: #0f172a;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
  }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}

  .hl-cmt   {{ color: #64748b; font-style: italic; }}
  .hl-kw    {{ color: #f472b6; font-weight: 600; }}
  .hl-def   {{ color: #34d399; font-weight: 700; }}
  .hl-entry {{ color: #fbbf24; font-weight: 700; }}
  .hl-brk   {{ color: #fb7185; font-weight: 700; }}
  .hl-prim  {{ color: #38bdf8; }}
  .hl-word  {{ color: #c4b5fd; }}
  .hl-num   {{ color: #fb923c; }}
  .hl-str   {{ color: #a7f3d0; }}

  .callout {{
    background: #f0f9ff;
    border-left: 4px solid var(--accent);
    padding: 0.95rem 1.2rem;
    border-radius: 0 10px 10px 0;
    margin: 1.15rem 0;
    font-size: 0.93rem;
  }}
  .callout.emerald {{
    background: #ecfdf5;
    border-left-color: var(--emerald);
  }}

  .phase-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 1.1rem;
    margin: 1.2rem 0;
  }}
  .phase-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.3rem;
  }}
  .phase-card .step-tag {{
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--accent);
    letter-spacing: 0.05em;
  }}
  .phase-card h4 {{
    margin: 0.3rem 0 0.55rem;
    font-size: 1.05rem;
  }}
  .phase-card p {{
    font-size: 0.88rem;
    color: var(--ink-muted);
    margin: 0;
  }}

  footer {{
    border-top: 1px solid var(--border);
    padding: 2rem 1.5rem;
    text-align: center;
    font-size: 0.84rem;
    color: var(--ink-subtle);
  }}
"""


SHARED_SITE_BANNER_CSS = """
  .site-bar {
    background: #050b16;
    border-bottom: 1px solid #1e293b;
    padding: 0.55rem 1.5rem;
    font-size: 0.84rem;
  }
  .site-bar .container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
  }
  .site-brand {
    font-family: var(--font-mono);
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: 0.02em;
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
  }
  .site-brand span.tag {
    font-size: 0.72rem;
    font-weight: 600;
    color: #7dd3fc;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.28);
    padding: 0.1rem 0.48rem;
    border-radius: 999px;
  }
  .site-switch {
    display: inline-flex;
    gap: 0.4rem;
    background: rgba(30, 41, 59, 0.75);
    padding: 0.24rem;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.2);
  }
  .site-switch a {
    text-decoration: none;
    font-weight: 600;
    font-size: 0.8rem;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    color: #cbd5e1;
    transition: background 0.15s ease, color 0.15s ease;
  }
  .site-switch a:hover {
    color: #ffffff;
  }
  .site-switch a.active {
    background: #0284c7;
    color: #ffffff;
    box-shadow: 0 1px 3px rgba(2, 132, 199, 0.4);
  }
  .doc-bridge {
    background: linear-gradient(145deg, #07101f 0%, #0c2340 60%, #0a3652 100%);
    color: #f8fafc;
    border-radius: 16px;
    padding: 1.8rem 2rem;
    border: 1px solid #1e3a5f;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1.25rem;
    margin-top: 2rem;
  }
  .doc-bridge h3 {
    margin: 0 0 0.4rem;
    color: #f8fafc;
    font-size: 1.28rem;
  }
  .doc-bridge p {
    margin: 0;
    color: #cbd5e1;
    max-width: 680px;
    font-size: 0.95rem;
  }
  .cta-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: #10b981;
    color: #052e16;
    font-weight: 700;
    font-size: 0.9rem;
    text-decoration: none;
    padding: 0.72rem 1.25rem;
    border-radius: 10px;
    white-space: nowrap;
    box-shadow: 0 2px 8px rgba(16, 185, 129, 0.3);
  }
  .cta-btn:hover {
    background: #34d399;
  }
"""


def render_site_bar(active_page: str) -> str:
    lang_cls = ' class="active"' if active_page == "lang" else ""
    return f"""<div class="site-bar">
  <div class="container">
    <div class="site-brand">Laminate <span class="tag">Value Smalltalk .lam &middot; C99 &amp; Apple Metal</span></div>
    <div class="site-switch" role="navigation" aria-label="Documentation sections">
      <a href="index.html"{lang_cls}>Part I: Language &amp; Compiler Pipeline</a>
      <a href="https://github.com/electricshipwrights/laminate-physics">Physics &amp; 3D CFD Corpus &nearr;</a>
    </div>
  </div>
</div>"""


CIS_AD_LAM_EX = """"1. Primal instance ply: angle -> Complex phasor"
Float >> cis [
    Complex re: self cos im: self sin
]

"2. ./lam grad -word Float.cis -in 'f32' -split"
shape Float_cis_0Tape { f32 s1. f32 s2 }
shape Float_cis_0Grad { f32 dSelf }

Float >> cisFwd [
    | u_1 u_2 v_3 |
    u_1 := self cos.
    u_2 := self sin.
    v_3 := Complex re: u_1 im: u_2.
    { v_3. Float_cis_0Tape s1: self s2: self }
]

Float_cis_0Tape >> bwd: dOut [
    | d_1 d_2 d_3 d_4 d_5 |
    d_1 := dOut re.
    d_2 := dOut im.
    d_3 := d_2 * self s2 cos.
    d_4 := (d_1 * self s1 sin) negated.
    d_5 := d_3 + d_4.
    Float_cis_0Grad dSelf: d_5
]

kernel gradCis: f32 theta dOut: Complex dOut -> Float_cis_0Grad [
    theta cisVjp: dOut
]"""

CIS_AD_METAL_EX = """// 3. ./lam compile -entry "gradCis:dOut:"
//    All Complex & Float_cis_0Grad shapes vanish on SymVal
//    -> flat textbook chain-rule SSA scalar registers!
kernel void lam_gradCis_dOut_2(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    device atomic_uint* fault_bits [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 1u) return;
    const float v_1 = cos(in_buf[0]);
    const float v_2 = sin(in_buf[0]);
    const float v_3 = cos(in_buf[0]);
    const float v_4 = (in_buf[(1 + 1)] * v_3); // dIm * cos
    const float v_5 = sin(in_buf[0]);
    const float v_6 = (in_buf[1] * v_5);       // dRe * sin
    const float v_7 = (-(v_6));
    const float v_8 = (v_4 + v_7);             // dTheta
    out_buf[0] = v_8;
}"""

VALUE_ST_TRACE_LAM = """module Vec3Math

"Nominal value shapes auto-synthesize keyword constructors, slot readers & asTuple:"
shape Vec3 {
    Float x.
    Float y.
    Float z
}

"Single-receiver traits (`Float`/`Int` -> `Number` -> `Value`, `Vec3` -> `Value`):"
Number >> sq [ self * self ]
Number >> lerpTo: b at: t [ self + (b - self) * t ]

"Instance plies on Vec3 unbox to 0-heap flat scalar registers:"
Vec3 >> + other [ Vec3 x: self x + other x y: self y + other y z: self z + other z ]
Vec3 >> - other [ Vec3 x: self x - other x y: self y - other y z: self z - other z ]
Vec3 >> scaleBy: s [ Vec3 x: self x * s y: self y * s z: self z * s ]
Vec3 >> dot: other [ self x * other x + (self y * other y) + (self z * other z) ]

"Module-level plies are always invoked via `<ModuleName> selector`:"
origin [ Vec3 x: 0.0 y: 0.0 z: 0.0 ]"""

QUICKSTART_CLI = """# Install directly via Go, or build locally from source
$ go install github.com/electricshipwrights/laminate/cmd/lam@latest
$ go test ./...
$ go build -buildvcs=false -o lam ./cmd/lam

# 1. Inspect the 36 Value Smalltalk .lam primitives + .lay stage primitives and their GRAD column
$ ./lam primitives

# 2. Validate G2 1e-6 parity, G5 repeat determinism, G6 fault_bits, and exhaustive G4 gradients (-grad)
$ ./lam check -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json -all -backend both
$ ./lam check -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json -all -grad -backend all
$ ./lam check -corpus examples/stencil3d/heat3d.lay -problems examples/stencil3d/problems.json -all -grad -backend all

# 3. Profile identifier-length-invariant static cost (L_static), .lay stage dispatches/DRAM, and dynamic ops (W_dyn)
$ ./lam stats -corpus examples/geometry/geometry.lay -problems examples/geometry/problems.json

# 4. Synthesize coupled .lay + .lam reverse-mode adjoint (VJP + nominal Tape/Grad/Cot shapes)
$ ./lam grad -corpus examples/geometry/geometry.lay -word Float.cis -in "f32" -split
$ ./lam grad -corpus examples/geometry/geometry.lay -word kernel.waveSpectrumWeights:modes:sources: -split

# 5. Compile runtime-[N] .lay kernels & multi-stage layups directly to standalone C99 (-O3) and Apple Metal (no -dims required!)
$ ./lam compile -corpus examples/geometry/geometry.lay -entry "waveSpectrumWeights:modes:sources:" -out /tmp/wave
$ ./lam compile -corpus examples/stencil3d/heat3d.lay -entry "heatStep:dims:dtAlpha:" -out /tmp/heat3d"""


def build_language_page(
    base_css: str,
    svg_compiler_arch: str,
    svg_agent_workflow: str,
    worked_draft_lam: str,
    worked_draft_cli: str,
    worked_opt_lam: str,
    worked_opt_cli: str,
    worked_metal_w1: str,
    worked_metal_w3: str,
    hl_lam,
    hl_c_like,
    hl_cli,
    metal_kw: set,
    metal_fn: set,
) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Laminate — Value Smalltalk Array Language, Reverse-Mode AD &amp; GPU Compiler</title>
<style>
{base_css}
{SHARED_SITE_BANNER_CSS}
</style>
</head>
<body>

{render_site_bar("lang")}

<header class="hero">
  <div class="container">
    <div class="eyebrow">Part I &middot; Value Smalltalk Language, Symbolic Pull-Array Compiler &amp; Agent Co-Design Pipeline</div>
    <h1>Laminate: A 36-Primitive Value Smalltalk Array Language That Compiles to Zero-Overhead C99 &amp; Apple Metal</h1>
    <p class="lead">
      <strong>Laminate</strong> (<code style="color:#7dd3fc;">.lam</code>, CLI <code style="color:#7dd3fc;">./lam</code>) brings
      Smalltalk&rsquo;s readable unary, binary, and keyword message sends to pure functional GPU array programming: nominal
      <code style="color:#7dd3fc;">shape</code> structs, recursive <code style="color:#7dd3fc;">f64</code>/<code style="color:#7dd3fc;">f32</code> split-precision casts,
      unboxed <code style="color:#7dd3fc;">{{ a. b }}</code> tuples, lexical blocks
      (<code style="color:#7dd3fc;">[ :x | ... ]</code>), and helper <em>plies</em> execute <strong>100% at compile time on an abstract
      symbolic interpreter (<code style="color:#7dd3fc;">SymVal</code>)</strong>&mdash;lowering domain-rich code into flat scalar SSA
      registers, ANF source-to-source reverse-mode adjoints (<code style="color:#6ee7b7;">./lam grad</code>), and fused GPU compute pipelines.
    </p>
    <div class="stat-grid">
      <div class="stat-card">
        <div class="val">36 Primitives</div>
        <div class="lbl">Value Smalltalk + Split Precision</div>
        <div class="sub">Math-safe precedence, nominal <code style="color:#7dd3fc;">shape</code>s, recursive <code style="color:#7dd3fc;">f64</code>/<code style="color:#7dd3fc;">f32</code> casts &amp; Metal <code style="color:#7dd3fc;">df64</code></div>
      </div>
      <div class="stat-card">
        <div class="val emerald">0 Heap / 0 Box</div>
        <div class="lbl">Compile-Time SymVal SROA</div>
        <div class="sub">Arbitrarily nested <code style="color:#a7f3d0;">shape</code>s, blocks &amp; plies lower to flat scalar <code style="color:#a7f3d0;">float</code>/<code style="color:#a7f3d0;">int</code> registers</div>
      </div>
      <div class="stat-card">
        <div class="val">ANF Reverse AD</div>
        <div class="lbl">Typed <code style="color:#f8fafc;">Grad</code> &amp; <code style="color:#f8fafc;">Tape</code> Shapes</div>
        <div class="sub"><code style="color:#7dd3fc;">./lam grad</code> synthesizes pure <code style="color:#7dd3fc;">.lam</code> VJPs with 0-byte <code style="color:#7dd3fc;">ZeroCot</code> slots</div>
      </div>
      <div class="stat-card">
        <div class="val amber">W<sub>dyn</sub> Ledger</div>
        <div class="lbl">Millisecond Algorithmic Feedback</div>
        <div class="sub">Identifier-length-invariant <code style="color:#fcd34d;">L<sub>static</sub></code> + deterministic VM op-costing without hardware timers</div>
      </div>
    </div>
  </div>
</header>

<nav class="toc">
  <div class="container">
    <a href="#why-laminate">1. Why Value Smalltalk?</a>
    <a href="#primitives-shapes">2. Shapes &amp; 36 Primitives</a>
    <a href="#compiler-pipeline">3. SymVal &amp; Layup Compiler</a>
    <a href="#reverse-ad">4. Reverse-Mode AD</a>
    <a href="#agent-wdyn">5. Agent Loop &amp; W<sub>dyn</sub></a>
    <a href="#worked-example">6. Worked Metal Example</a>
    <a href="#quickstart">7. CLI Quickstart &rarr;</a>
  </div>
</nav>

<main class="container">

  <!-- ===================================================================== -->
  <!-- SECTION 1: WHY LAMINATE?                                              -->
  <!-- ===================================================================== -->
  <section id="why-laminate">
    <h2>1. The GPU Abstraction Gap &mdash; and Why Laminate Uses Value Smalltalk</h2>
    <p>
      Writing fast numerical and scientific code on modern CPUs and GPUs usually forces an uncomfortable choice between two worlds:
    </p>
    <ul>
      <li><strong>High-level tensor DSLs (Python / NumPy / JAX / MLX):</strong> Concise when a problem is a chain of standard matrix multiplies,
        but irregular geometric loops, multi-field structs, and custom 3D stencils either allocate intermediate device buffers
        (burning memory bandwidth) or fall back to embedded C++/MSL strings.</li>
      <li><strong>Low-level GPU kernels (CUDA / Metal C++ / OpenCL):</strong> Maximum hardware control, but every solver balloons into
        hundreds or thousands of lines of thread-index arithmetic, flattened buffer offsets, host/device marshaling, and hand-derived adjoint kernels&mdash;fragile
        for humans and notoriously error-prone for LLM coding agents.</li>
    </ul>
    <p>
      <strong>Laminate</strong> closes this gap by pairing a <strong>pure functional Value Smalltalk frontend</strong> (self-documenting
      keyword messages, nominal value <code class="inline">shape</code>s, lexical temporaries, and zero reference aliasing) with
      <strong>Second-Order Array Combinators (SOACs)</strong>
      (<code class="inline">collect:</code>, <code class="inline">with:collect:</code>, <code class="inline">inject:into:</code>,
      <code class="inline">scan:into:</code>, <code class="inline">shift3d:by:</code>).
      Like laying up composite plies into a monolithic hull laminate, each helper method (<code class="inline">Type &gt;&gt; selector [ ... ]</code>) is a
      reusable <em>ply</em> (<code class="inline">.lam</code>) with <strong>zero runtime call or struct-boxing overhead</strong>, and runtime-<code class="inline">[N]</code> multi-stage GPU pipelines
      (<code class="inline">.lay</code>) are <em>layups</em> cured directly into standalone C99 and Apple Metal binaries without <code class="inline">-dims</code> specialization.
    </p>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 2: SHAPES, PRECEDENCE & THE 34 PRIMITIVES                     -->
  <!-- ===================================================================== -->
  <section id="primitives-shapes">
    <h2>2. Value Shapes, Split Precision &amp; the 36 Primitives</h2>
    <p>
      A Laminate module (<code class="inline">.lam</code>) declares an acyclic DAG of nominal value <code class="inline">shape</code>s,
      compile-time constants, single-receiver instance plies (<code class="inline">Type &gt;&gt; selector [ ... ]</code>), module-level plies
      (invoked explicitly via <code class="inline">&lt;ModuleName&gt; selector</code>), and typed <code class="inline">kernel</code> entrypoints
      with C/Java-style postfix array dimensions (<code class="inline">Complex[N]</code>, <code class="inline">f32[N*N]</code>).
    </p>

    <h3>A. Zero-Overhead Value Smalltalk Abstractions (<code class="inline">0</code> Emitted SSA Instructions)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Construct</th>
            <th>Syntax</th>
            <th>Compile-Time <code class="inline">SymVal</code> Behavior</th>
            <th class="num">Emitted SSA Ops</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Nominal Value <code class="inline">shape</code></strong></td>
            <td><code class="inline">shape Complex {{ Float re. Float im }}</code></td>
            <td>Auto-synthesizes <code class="inline">Complex re: r im: i</code>, unary readers <code class="inline">z re</code> / <code class="inline">z im</code>, and <code class="inline">z asTuple</code> as unboxed <code class="inline">SymVal</code> trees</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><strong>Unboxed Tuples</strong></td>
            <td><code class="inline">{{ a. b. c }}</code> &middot; <code class="inline">{{ x. y }} := pair.</code></td>
            <td>Right-nested compile-time <code class="inline">SymPair</code> pack and destructuring without memory writes</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><strong>Lexical Temps</strong></td>
            <td><code class="inline">| rot | rot := phi cis.</code></td>
            <td>Checked definite-assignment binding; aliases the symbolic SSA handle in the lexical environment</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><strong>Compile-Time Blocks</strong></td>
            <td><code class="inline">[ :p | rot * p ]</code></td>
            <td>Lexical closure capturing outer immutable bindings by value; inlined at SOAC or <code class="inline">value:</code> site</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><strong>Traits &amp; Modules</strong></td>
            <td><code class="inline">Number &gt;&gt; sq</code> &middot; <code class="inline">import &apos;./vec3.lam&apos;</code></td>
            <td>Static single-receiver dispatch (<code class="inline">Float</code>/<code class="inline">Int</code> &rarr; <code class="inline">Number</code> &rarr; <code class="inline">Value</code>) with dead-ply tree-shaking</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="callout">
      <strong>Math-Safe Precedence &amp; Single-Receiver Static Dispatch:</strong>
      Classic Smalltalk-80 evaluates <code class="inline">a + b * c</code> as <code class="inline">(a + b) * c</code>&mdash;a hazard in physics and geometry formulas.
      Value Smalltalk keeps Smalltalk&rsquo;s <strong>unary &gt; binary &gt; keyword</strong> hierarchy (<code class="inline">phi cos * r</code> is <code class="inline">(phi cos) * r</code>)
      while splitting binary operators into standard mathematical tiers:
      <code class="inline">* / %</code> &gt; <code class="inline">+ -</code> &gt; non-associative <code class="inline">= ~= &lt; &gt; &lt;= &gt;=</code> &gt; <code class="inline">&amp;</code> &gt; <code class="inline">|</code>.
      Binary operators dispatch strictly on the left receiver&rsquo;s static type; writing <code class="inline">0.5 * v</code> for a <code class="inline">Vec3</code> raises a targeted compile-time hint (<code class="inline">write `v scaleBy: 0.5`</code>).
    </div>

    <div class="code-pane" style="margin: 1rem 0 1.6rem;">
      <div class="code-head">
        <span class="lang-tag">Nominal Shapes, Traits &amp; Module Plies in Value Smalltalk</span>
        <span class="meta-tag emerald">100% unboxed at compile time by SymVal SROA</span>
      </div>
      <pre class="code-body">{hl_lam(VALUE_ST_TRACE_LAM)}</pre>
    </div>

    <h3>B. The 36 Value Smalltalk <code class="inline">.lam</code> Primitives</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Category</th>
            <th>Selectors</th>
            <th>Semantics &amp; Lowering</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Scalar Arithmetic (6)</strong></td>
            <td><code class="inline">+  -  *  /  %  negated</code></td>
            <td><code class="inline">i32 &times; i32 &rarr; i32</code> (Euclidean <code class="inline">/</code> and <code class="inline">%</code>); <code class="inline">f32</code> or <code class="inline">f64</code> float ops (implicit mixing of runtime <code class="inline">f32</code> + <code class="inline">f64</code> is rejected without an explicit cast; 64-bit float literals specialize polymorphically).</td>
          </tr>
          <tr>
            <td><strong>Transcendentals / SFU (4)</strong></td>
            <td><code class="inline">sin  cos  exp  sqrt</code></td>
            <td>Unary float intrinsics (<code class="inline">4.0</code> <code class="inline">W<sub>dyn</sub></code> in <code class="inline">f32</code>; 96-bit Cody&ndash;Waite + Heron <code class="inline">df64</code> on Metal/<code class="inline">c-emu</code> weighted at <code class="inline">28.0</code> <code class="inline">W<sub>dyn</sub></code> in <code class="inline">f64</code>; <code class="inline">sqrt</code> clamps <code class="inline">[-1e-6, 0]</code> to <code class="inline">0</code>).</td>
          </tr>
          <tr>
            <td><strong>Precision Casts (2)</strong></td>
            <td><code class="inline">f32  f64</code></td>
            <td><code class="inline">Shape</code>- and <code class="inline">Tuple</code>-recursive unary precision casts (<code class="inline">panel f64</code> widens every nested <code class="inline">Float</code> leaf while leaving <code class="inline">i32</code>/<code class="inline">bool</code> unchanged; <code class="inline">0.0</code> <code class="inline">W<sub>dyn</sub></code>, <code class="inline">(f64)&dagger; = f32</code> and <code class="inline">(f32)&dagger; = f64</code>).</td>
          </tr>
          <tr>
            <td><strong>Comparisons, Logic &amp; MUX (10)</strong></td>
            <td><code class="inline">=  ~=  &lt;  &gt;  &lt;=  &gt;=  not  &amp;  |  select:else:</code></td>
            <td><code class="inline">cond select: t else: f</code> is an eager branchless hardware MUX over scalars, tuples, or arbitrary value <code class="inline">shape</code>s (emitting leafwise ternary selects with zero warp divergence).</td>
          </tr>
          <tr>
            <td><strong>Control &amp; Block Combinators (4)</strong></td>
            <td><code class="inline">ifTrue:ifFalse:  value  value:  value:value:</code></td>
            <td><code class="inline">cond ifTrue: [T] ifFalse: [F]</code> evaluates only the chosen arm and merges matching shapes via SSA <code class="inline">phi</code> scalars; <code class="inline">value...</code> inlines 0-, 1-, or 2-argument blocks at compile time.</td>
          </tr>
          <tr>
            <td><strong>Array SOACs (4)</strong></td>
            <td><code class="inline">collect:  with:collect:  inject:into:  scan:into:</code></td>
            <td>Top-level <code class="inline">collect:</code> / <code class="inline">with:collect:</code> becomes the parallel Metal thread grid (<code class="inline">gid</code>) or vectorized C99 loop; <code class="inline">arr inject: init into: [ :acc :x | ... ]</code> folds an arbitrary scalar/tuple/<code class="inline">shape</code> accumulator in registers; <code class="inline">scan:into:</code> returns the running accumulator array.</td>
          </tr>
          <tr>
            <td><strong>Zero-Copy Array Views (6)</strong></td>
            <td><code class="inline">iota  length  at:  rotate:  sliceFrom:dropLast:  shift3d:by:</code></td>
            <td><code class="inline">rotate:</code> (1D cyclic), <code class="inline">shift3d: {{nx. ny. nz}} by: {{dx. dy. dz}}</code> (3D cyclic stencil view), and <code class="inline">sliceFrom:dropLast:</code> allocate <strong>0 bytes</strong>&mdash;composing index rewrites on lazy pull-arrays! <code class="inline">N iota</code> creates <code class="inline">[0 .. N-1]</code> at zero memory cost.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 3: COMPILER ARCHITECTURE                                      -->
  <!-- ===================================================================== -->
  <section id="compiler-pipeline">
    <h2>3. Symbolic Compiler Architecture: <code class="inline">SymVal</code> SROA, Pull-Arrays &amp; Layup Schedules</h2>
    <p>
      Because Laminate forbids recursive plies (bounded loops use <code class="inline">collect:</code>, <code class="inline">with:collect:</code>,
      <code class="inline">inject:into:</code>, or <code class="inline">scan:into:</code>), every module closure forms a strict directed acyclic graph (DAG).
      Instead of compiling helper methods as runtime function calls or heap-boxing structs and blocks, <code class="inline">pkg/lam/compile.go</code>
      evaluates the entire kernel symbolically:
    </p>

    <div class="diagram-card">
      <div class="viz-title" style="margin-bottom:0.45rem;">Laminate Compilation &amp; Auto-Differentiation Pipeline (<code class="inline">.lam</code> &rarr; <code class="inline">SymVal</code> SROA &rarr; Vectorized C99 &amp; Apple Metal)</div>
      {svg_compiler_arch}
      <div class="diagram-caption">
        <strong>Standalone Typed Kernels, Dual Native Targets:</strong> Typed <code class="inline">kernel</code> signatures compile directly via
        <code class="inline">-dims N=1024</code> (zero <code class="inline">problems.json</code> required) into vectorized C99 (<code class="inline">clang -O3</code>)
        and standalone Apple Metal compute shaders (<code class="inline">.metal</code> + Objective-C Metal runners) with deterministic symbol names <code class="inline">lam_&lt;words&gt;_&lt;arity&gt;</code>.
      </div>
    </div>

    <div class="phase-grid">
      <div class="phase-card">
        <div class="step-tag">Mechanism 1 &middot; SymVal SROA Unboxing</div>
        <h4>Multi-Slot Value Shapes &rarr; Flat Scalar Registers</h4>
        <p>
          A nested <code class="inline">shape</code> like <code class="inline">Panel {{ Vec3 p0. Vec3 p1. Vec3 p2. Vec3 p3 }}</code> exists only as a tree of
          <code class="inline">SymVal</code> nodes in the Go compiler. Reading from an immutable input buffer creates lazy
          indexing expressions, so reading 1 slot from a 20-float neighbor cell via <code class="inline">shift3d:by:</code> emits
          a <strong>single 4-byte memory load</strong>&mdash;never touching the other 19 unused fields!
        </p>
      </div>

      <div class="phase-card">
        <div class="step-tag">Mechanism 2 &middot; Partial Eval, Constant LUTs &amp; Pull-Arrays</div>
        <h4>Metal <code class="inline">constant</code> Hoisting, Fold Unrolling &amp; Zero-Spill Streaming</h4>
        <p>
          Ahead of <code class="inline">W<sub>dyn</sub></code>, <code class="inline">grad</code>, and codegen, 64-bit partial evaluation folds
          <code class="inline">Known</code> expressions with value-carried <code class="inline">KnownFault</code> tainting (<code class="inline">0</code> <code class="inline">W<sub>dyn</sub></code>),
          unrolls literal folds (<code class="inline">&le; 32</code> cumulative trip product, <code class="inline">&le; 512</code> ops), and hoists
          <code class="inline">Known</code> tables (including compile-time Newton LUTs) into Apple Metal <code class="inline">constant</code> / C99 <code class="inline">static const</code> memory,
          while streaming runtime pull-arrays <code class="inline">&gt; 64</code> floats in GPU registers with <strong>0 bytes of per-thread spill</strong>.
        </p>
      </div>

      <div class="phase-card">
        <div class="step-tag">Mechanism 3 &middot; Runtime-[N] .lay Layups (C2)</div>
        <h4>Multi-Stage Runtime-<code class="inline">[N]</code> Buffers &amp; 2D Tree Reductions</h4>
        <p>
          <code class="inline">.lay</code> kernels compile once per kernel with <code class="inline">int32_t</code> runtime dimension arguments, native <code class="inline">i32[N]</code> multi-buffers,
          parameterized container <code class="inline">shape</code>s (<code class="inline">AMRMesh[C, F]</code>, <code class="inline">VOFState[C]</code>), verified-associative 2-pass tree-reduced
          <code class="inline">inject:into:</code>, zero-spill 2D <code class="inline">reduce2dWith:init:into:</code>, and batched <code class="inline">MTLCommandBuffer</code> stage fusion.
        </p>
      </div>
    </div>

    <div class="callout">
      <strong>Split-Precision Buffer ABI (<code class="inline">double</code> Oracle vs. Metal <code class="inline">f32</code>/<code class="inline">df64</code>) &amp; Unified Non-Fatal <code class="inline">fault_bits</code> ABI (<code class="inline">G6</code>):</strong>
      <ul style="margin:0.45rem 0 0; padding-left:1.2rem;">
        <li style="margin-bottom:0.35rem;"><strong>64-Bit C99 Oracle &amp; Split-Precision Metal/<code class="inline">c-emu</code>:</strong> <code class="inline">TargetC</code> evaluates both <code class="inline">f32</code> and <code class="inline">f64</code> in 64-bit IEEE <code class="inline">double*</code> buffers (<code class="inline">clang -O3 -ffp-contract=off</code>, <code class="inline">VM vs C</code> at <code class="inline">1e-13</code>). <code class="inline">TargetMetal</code> (<code class="inline">MTLMathModeSafe</code> + <code class="inline">metal::precise::fma</code>) and <code class="inline">-backend c-emu</code> evaluate <code class="inline">f32</code> in 4-byte <code class="inline">float</code> and <code class="inline">f64</code> in unboxed 2-limb <code class="inline">df64 (hi, lo)</code> (~48&ndash;49 mantissa bits), marshaling <code class="inline">f64</code> across buffers as standard 8-byte IEEE-754 <code class="inline">double</code> (<code class="inline">[1e-28, 1e35]</code> compile-time float literal guard).</li>
        <li><strong>Unified Non-Fatal <code class="inline">fault_bits</code> &amp; <code class="inline">select:else:</code> Tainting (<code class="inline">G6</code>):</strong> Neither CPU (<code class="inline">TargetC</code>, <code class="inline">TargetCEmu</code>, VM) nor <code class="inline">TargetMetal</code> aborts mid-dispatch or silently hides numerical faults. Runtime edge cases produce total fallback values tagged with a value-carried 32-bit <code class="inline">FaultMask</code> (<code class="inline">FAULT_DIV_ZERO</code>, <code class="inline">FAULT_DOMAIN</code> for <code class="inline">sqrt &lt; -1e-6</code>, <code class="inline">FAULT_NONFINITE</code>, <code class="inline">FAULT_OOB</code>, <code class="inline">FAULT_NOCONVERGE</code>; <code class="inline">0</code> <code class="inline">W<sub>dyn</sub></code> cost) and merge live output taints into <code class="inline">uint32_t* fault_bits</code> or <code class="inline">device atomic_uint* fault_bits [[buffer(2)]]</code>. Eager <code class="inline">cond select: t else: f</code> propagates <code class="inline">cond.fault | (cond ? t.fault : f.fault)</code>&mdash;discarding unselected arm faults&mdash;while <code class="inline">arr at: idx</code> merges <code class="inline">idx.fault</code>.</li>
      </ul>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 4: ANF SOURCE-TO-SOURCE REVERSE-MODE AD                       -->
  <!-- ===================================================================== -->
  <section id="reverse-ad">
    <h2>4. ANF Source-to-Source Reverse-Mode AD (<code class="inline">./lam grad</code>)</h2>
    <p>
      Because Value Smalltalk has <strong>pure value semantics</strong>&mdash;no mutable slot writes, no reference aliasing, and no global state&mdash;<code class="inline">./lam grad</code>
      (<code class="inline">pkg/lam/grad.go</code>) runs 64-bit partial evaluation, monomorphizes any first-order <code class="inline">kernel</code> or helper ply into
      Administrative Normal Form (ANF), intersects forward activity with backward <strong>structural-zero (<code class="inline">0_adj</code>) reachability</strong>
      (eliding <code class="inline">dx + 0_adj &rarr; dx</code>, pruning dead composite slots from <code class="inline">Tape</code>, and gating <code class="inline">select:else:</code> arm adjoints
      behind the primal condition so guarded denominators like <code class="inline">(d = 0.0) select: 0.0 else: n / d</code> never evaluate <code class="inline">0.0 * Inf = NaN</code> or trap in reverse mode),
      and synthesizes readable <strong>Value Smalltalk <code class="inline">shape</code>s, plies, and <code class="inline">kernel</code>s</strong>:
    </p>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>AD Artifact</th>
            <th>Generated Value Smalltalk Declaration</th>
            <th>Design Guarantee</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Nominal Cotangent <code class="inline">shape</code></strong></td>
            <td><code class="inline">shape &lt;Tag&gt;_&lt;words&gt;_&lt;k&gt;Grad[N] {{ dSelf / dParam... }}</code></td>
            <td>Named cotangent slots (<code class="inline">dPts</code>, <code class="inline">dPhi</code>) instead of positional tuples; module-scoped <code class="inline">&lt;Tag&gt;</code> prevents cross-file collisions</td>
          </tr>
          <tr>
            <td><strong>Zero-Byte <code class="inline">ZeroCot</code> Slots</strong></td>
            <td><code class="inline">ZeroCot dDims</code> for <code class="inline">i32</code>, <code class="inline">bool</code>, or masked <code class="inline">-active 1,0</code> inputs</td>
            <td>Occupies <strong>0 SSA registers and 0 buffer bytes</strong> while keeping slot lists uniform</td>
          </tr>
          <tr>
            <td><strong>Combined VJP</strong></td>
            <td><code class="inline">Float &gt;&gt; cisVjp: dOut</code> &middot; <code class="inline">kernel rotatePoints: pts by: phi vjp: dOut</code></td>
            <td>Single-call reverse-mode evaluation (or <code class="inline">{{ primalOut. gradShape }}</code> with <code class="inline">-keep-primal</code>)</td>
          </tr>
          <tr>
            <td><strong>Split Forward / Tape (<code class="inline">-split</code>)</strong></td>
            <td><code class="inline">...Fwd...</code> &rarr; <code class="inline">{{ out. ...Tape }}</code> + <code class="inline">...Tape &gt;&gt; bwd: dOut</code></td>
            <td>Explicit value-struct tape for composing custom multistage backward schedules</td>
          </tr>
          <tr>
            <td><strong>Shell-Safe <code class="inline">-word</code> &amp; <code class="inline">-write</code></strong></td>
            <td><code class="inline">-word Float.cis</code> &middot; <code class="inline">-word Complex.mul:</code> &middot; <code class="inline">-write</code></td>
            <td>Zero spaces or shell globs on CLI; <code class="inline">-write</code> idempotently replaces owned AD declarations in place</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="code-compare">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">1. Primal .lam &rarr; Auto-Synthesized VJP (./lam grad -word Float.cis)</span>
          <span class="meta-tag emerald">Nominal Tape &amp; Grad shapes &middot; Pure .lam output</span>
        </div>
        <pre class="code-body">{hl_lam(CIS_AD_LAM_EX)}</pre>
      </div>
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">2. Compiled Apple Metal Kernel (./lam compile -entry "gradCis:dOut:")</span>
          <span class="meta-tag emerald">All shape packing &amp; slot reads vanish &rarr; flat SSA chain rule</span>
        </div>
        <pre class="code-body">{hl_c_like(CIS_AD_METAL_EX, metal_kw, metal_fn)}</pre>
      </div>
    </div>

    <h3 id="grad-support">Every <code class="inline">.lam</code> program is differentiable</h3>
    <p>
      <code class="inline">./lam grad</code> rejects no primitives: every construct in <code class="inline">.lam</code> has a well-defined reverse-mode rule,
      verified against central finite differences by <code class="inline">TestGradSupportTableMatchesBehavior</code> and <code class="inline">TestGradSliceAtBranchIotaSelectionAndScan</code>.
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Status</th>
            <th>Primitives</th>
            <th>What happens</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Differentiated</strong></td>
            <td><code class="inline">+</code> <code class="inline">-</code> <code class="inline">*</code> <code class="inline">/</code> <code class="inline">negated</code> &middot;
                <code class="inline">sin</code> <code class="inline">cos</code> <code class="inline">exp</code> <code class="inline">sqrt</code> &middot;
                <code class="inline">f32</code> <code class="inline">f64</code> &middot;
                <code class="inline">select:else:</code> <code class="inline">ifTrue:ifFalse:</code> &middot;
                <code class="inline">value</code> <code class="inline">value:</code> <code class="inline">value:value:</code> &middot;
                <code class="inline">collect:</code> <code class="inline">with:collect:</code> <code class="inline">inject:into:</code> <code class="inline">scan:into:</code> &middot;
                <code class="inline">at:</code> <code class="inline">rotate:</code> <code class="inline">sliceFrom:dropLast:</code> <code class="inline">shift3d:by:</code></td>
            <td>Cotangents flow through. <code class="inline">select:else:</code> and <code class="inline">ifTrue:ifFalse:</code> route the gradient to the chosen arm only.
                <code class="inline">sqrt</code> uses gradient <code class="inline">0</code> where <code class="inline">x sqrt</code> is <code class="inline">0</code>.
                <code class="inline">sliceFrom:dropLast:</code> zero-pads; <code class="inline">at:</code> scatters a one-hot array; <code class="inline">shift3d:by:</code> shifts by <code class="inline">delta negated</code>.</td>
          </tr>
          <tr>
            <td><strong>Zero gradient (<code class="inline">ZeroCot</code>)</strong></td>
            <td><code class="inline">%</code> &middot; <code class="inline">=</code> <code class="inline">~=</code> <code class="inline">&lt;</code> <code class="inline">&gt;</code> <code class="inline">&lt;=</code> <code class="inline">&gt;=</code> &middot;
                <code class="inline">not</code> <code class="inline">&amp;</code> <code class="inline">|</code> &middot; <code class="inline">length</code> <code class="inline">iota</code> (and integer <code class="inline">/</code>)</td>
            <td>Integer and boolean results carry <code class="inline">ZeroCot</code> (<code class="inline">0</code> registers, <code class="inline">0</code> bytes). Use them freely for masks, indices, and conditions.</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p>How <code class="inline">inject:into:</code> is differentiated depends on the fold body, and every fold is accepted:</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Fold Regime</th>
            <th>Value Smalltalk Example</th>
            <th>Backward Pass</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Sum-like: <em>acc&prime; = acc + f(elem)</em></td>
            <td><code class="inline">arr inject: 0.0 into: [ :s :x | s + x sq ]</code></td>
            <td>Parallel <code class="inline">collect:</code>; zero per-step state saved.</td>
          </tr>
          <tr>
            <td>Selection (max/min-like): keeps <em>acc</em> or replaces with <em>cand(elem)</em></td>
            <td><code class="inline">arr inject: -1e30 into: [ :m :x | (x &gt; m) select: x else: m ]</code></td>
            <td>Parallel; routes the gradient to the winning element (matching primal tie-breaking on equal values).</td>
          </tr>
          <tr>
            <td>General sequential fold</td>
            <td><code class="inline">arr inject: 1.0 into: [ :p :x | p * x ]</code></td>
            <td>Saves step accumulators with <code class="inline">scan:into:</code> and replays reverse cotangents via a second <code class="inline">scan:into:</code>.</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p>
      <strong>Loops are folds.</strong> Bounded iterative solvers fold over <code class="inline">N iota</code>&mdash;for example,
      <code class="inline">12 iota inject: bracket into: [ :st :_ | st pegasusStep... ]</code> with early convergence expressed via
      <code class="inline">ifTrue:ifFalse:</code>. Because the step count is static, the loop differentiates like any other fold, as verified end-to-end on the
      12-step Pegasus clipped-polygon root finder in <code class="inline">examples/geometry/geometry.lam</code>.
    </p>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 5: AGENT CO-DESIGN & HARDWARE-ALIGNED W_DYN                   -->
  <!-- ===================================================================== -->
  <section id="agent-wdyn">
    <h2>5. Agent-Native Co-Design &amp; the <code class="inline">L<sub>static</sub> + W<sub>dyn</sub></code> Cost Ledger</h2>
    <p>
      When an engineer or LLM coding agent writes raw CUDA or Metal C++, feedback is slow and brittle: pointer arithmetic bugs fail silently,
      and measuring performance requires full-scale GPU timers. Conversely, point-free golf languages penalize readable names. Laminate solves both with an
      <strong>identifier-length-invariant static ledger paired with deterministic VM hardware-op profiling</strong>:
    </p>

    <div class="diagram-card">
      <div class="viz-title" style="margin-bottom:0.45rem;">Agent + Deterministic <code class="inline">./lam</code> Co-Design Loop</div>
      {svg_agent_workflow}
      <div class="diagram-caption">
        <strong>Two-Tier Cost Accounting (<code class="inline">./lam stats -problems</code>):</strong>
        Static cost <code class="inline">L<sub>static</sub> = L<sub>compute</sub> + L<sub>plumbing</sub></code> prices every variable reference, slot read, and keyword argument at
        a flat <code class="inline">0.05</code> regardless of identifier length&mdash;so descriptive Smalltalk names carry <strong>zero verbosity penalty</strong>.
        Dynamic cost <code class="inline">W<sub>dyn</sub></code> counts exact VM-executed hardware operations per primary element
        (<code class="inline">f32</code>: <code class="inline">ALU = 1.0</code>, <code class="inline">SFU = 4.0</code>;
        <code class="inline">f64</code>/<code class="inline">df64</code>: <code class="inline">ALU = 6.0</code>, <code class="inline">SFU = 28.0</code>;
        <code class="inline">at: = 1.5</code>).
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Pipeline Stage</th>
            <th>Command</th>
            <th>Guarantee &amp; Speed</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>1. Parity, Fault/IEEE &amp; Exhaustive Gradient Gate (<code class="inline">G2</code>&ndash;<code class="inline">G6</code>)</strong></td>
            <td><code class="inline">./lam check -all [-grad] -backend all</code></td>
            <td>Verifies lexical scopes, acyclic DAGs, G5 bit-identical repeat dispatches, G6 <code class="inline">fault_bits</code> parity, and G2 <code class="inline">1e-6</code> parity (<code class="inline">g3_budget</code> if loosened); under <code class="inline">-grad</code>, sweeps 4-step central FD across <strong>100% of active input coordinates</strong> on 64-bit C99 (G4: <code class="inline">&le; 1e-5</code> med, <code class="inline">&le; 1e-4</code> max) plus first-class Metal <code class="inline">vjp:</code> parity.</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>2. Static + Dynamic Op Profile</strong></td>
            <td><code class="inline">./lam stats -problems</code></td>
            <td>Reports identifier-length-invariant <code class="inline">L<sub>static</sub></code> and exact per-kernel <code class="inline">W<sub>dyn</sub></code> (weighted ALU + SFU ops per output element) on tiny unit-test fixtures in milliseconds.</td>
          </tr>
          <tr>
            <td><strong>3. Coupled <code class="inline">.lay</code> + <code class="inline">.lam</code> Reverse AD</strong></td>
            <td><code class="inline">./lam grad -word ... [-split] [-write]</code></td>
            <td>Synthesizes nominal <code class="inline">Grad</code>, <code class="inline">Tape</code>, and mixed-container <code class="inline">Cot</code> shapes plus <code class="inline">vjp:</code> / <code class="inline">Fwd</code> / <code class="inline">bwd:</code> (including transposed zero-atomic 2D reductions), idempotently updating paired <code class="inline">.lay</code>/<code class="inline">.lam</code> files under <code class="inline">-write</code>.</td>
          </tr>
          <tr>
            <td><strong>4. Standalone Runtime-<code class="inline">[N]</code> C99 &amp; Metal Emission</strong></td>
            <td><code class="inline">./lam compile -corpus &lt;file.lay&gt; -entry ...</code></td>
            <td>Compiles runtime-<code class="inline">[N]</code> <code class="inline">.lay</code> kernels (with no <code class="inline">-dims</code> or <code class="inline">problems.json</code> required) into typed multi-buffer C99 (<code class="inline">kernel.h</code>, <code class="inline">kernel.c</code>, <code class="inline">bench_c</code>) and Apple Metal (<code class="inline">kernel.metal</code>, <code class="inline">bench_metal</code>) binaries.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 6: WORKED EXAMPLE                                             -->
  <!-- ===================================================================== -->
  <section id="worked-example">
    <h2>6. Worked Example: From Naive Draft to Hoisted 9-Register Metal Kernel</h2>
    <p>
      To see Value Smalltalk and the <code class="inline">W<sub>dyn</sub></code> feedback loop in miniature, consider three 2D geometric/phasor kernels:
      <strong><code class="inline">heelPts:by:</code></strong> rotates a batch of 2D <code class="inline">Complex</code> points by angle <code class="inline">phi</code>;
      <strong><code class="inline">waveEnergy:phases:</code></strong> modulates complex amplitudes by per-mode phases and computes <code class="inline">(&Sigma; re&prime;)&sup2; + (&Sigma; im&prime;)&sup2;</code>; and
      <strong><code class="inline">wakeField:points:</code></strong> evaluates a 2D wave superposition across <code class="inline">WaveMode[M]</code> at every field point <code class="inline">Complex[P]</code>.
    </p>

    <div class="tab-bar" data-tab-group="worked">
      <button class="tab-btn active" onclick="switchTab('worked', 's1', this)">1. Naive Draft &amp; W_dyn Diagnosis</button>
      <button class="tab-btn" onclick="switchTab('worked', 's2', this)">2. Hoisted &amp; Factored Value Shapes</button>
      <button class="tab-btn" onclick="switchTab('worked', 's3', this)">3. Emitted Apple Metal Shaders (0 Struct Ops)</button>
    </div>

    <div class="tab-panel active" data-tab-panel="worked:s1">
      <div class="code-compare">
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">draft.lam (Three Kernels Written Without Hoisting or Shared Plies)</span>
            <span class="meta-tag amber">Recomputes cos/sin per point &amp; traverses modes twice</span>
          </div>
          <pre class="code-body">{hl_lam(worked_draft_lam)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Deterministic CLI &middot; ./lam check &amp; ./lam stats -problems</span>
            <span class="meta-tag amber">W_dyn immediately exposes wasted per-element SFU ops</span>
          </div>
          <pre class="code-body">{hl_cli(worked_draft_cli)}</pre>
        </div>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="worked:s2">
      <div class="code-compare">
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">corpus.lam (Shared Complex Plies + Hoisted phi cis)</span>
            <span class="meta-tag emerald">6 reusable plies &middot; -42.9% heelPts W_dyn &middot; -32.3% waveEnergy W_dyn</span>
          </div>
          <pre class="code-body">{hl_lam(worked_opt_lam)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Deterministic CLI &middot; Single-Pass Complex Shape Reduction</span>
            <span class="meta-tag emerald">0 intermediate buffers &middot; Combined Score 152.70 &rarr; 133.00</span>
          </div>
          <pre class="code-body">{hl_cli(worked_opt_cli)}</pre>
        </div>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="worked:s3">
      <div class="code-compare">
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Compiled Metal &middot; heelPts:by: (`rot := phi cis. pts collect: ...`)</span>
            <span class="meta-tag emerald">9 flat SSA registers &middot; Hoisted cos/sin &middot; 0 Complex struct ops</span>
          </div>
          <pre class="code-body">{hl_c_like(worked_metal_w1, metal_kw, metal_fn)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Compiled Metal &middot; wakeField:points: (Fused Pull-Array Reduce)</span>
            <span class="meta-tag emerald">Single scalar acc_2 register &middot; WaveMode &amp; Complex unboxed</span>
          </div>
          <pre class="code-body">{hl_c_like(worked_metal_w3, metal_kw, metal_fn)}</pre>
        </div>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 7: QUICKSTART & BRIDGE TO PART II (3D CFD SHOWCASE)           -->
  <!-- ===================================================================== -->
  <section id="quickstart">
    <h2>7. CLI Quickstart &amp; Real-World 3D Physics Corpora</h2>
    <div class="code-pane" style="margin-bottom: 1.5rem;">
      <div class="code-head">
        <span class="lang-tag">Building &amp; Running the ./lam Value Smalltalk Toolchain Locally</span>
        <span class="meta-tag">Go 1.23+ &middot; clang (C99) &middot; macOS Metal</span>
      </div>
      <pre class="code-body">{hl_cli(QUICKSTART_CLI)}</pre>
    </div>

    <div class="doc-bridge">
      <div>
        <div class="eyebrow" style="margin-bottom:0.55rem;">Companion Repository &middot; Real 3D GPU Physics &amp; Benchmarks</div>
        <h3>Explore Full 3D Hydrodynamics, Reverse-Mode AD Optimization &amp; Multiphase CFD</h3>
        <p>
          The companion <strong><code style="color:#7dd3fc;">laminate-physics</code></strong> repository stress-tests Laminate&rsquo;s
          <code style="color:#7dd3fc;">SymVal</code> pull-array compiler and reverse-mode AD across 3D hydrostatics, Kochin/Kelvin wave spectra,
          gradient-based hull shape optimization, 3D D3Q19-SA URANS, 3D CICSAM-MULES VOF, two-phase <code style="color:#7dd3fc;">interFoam</code>,
          and 4-image Katz&ndash;Plotkin panel solvers.
        </p>
      </div>
      <a class="cta-btn" href="https://github.com/electricshipwrights/laminate-physics">Explore 3D CFD &amp; Physics Corpus &rarr;</a>
    </div>
  </section>

</main>

<footer>
  <div class="container">
    <strong>Laminate</strong> (<code class="inline">.lam</code>) &mdash; Value Smalltalk Language, Symbolic Pull-Array Compiler &amp; ANF Reverse-Mode AD &middot;
    <a href="https://github.com/electricshipwrights/laminate-physics" style="color:var(--accent); font-weight:600; text-decoration:none;">Explore 3D CFD &amp; Hydrodynamics Corpus &rarr;</a>
  </div>
</footer>

<script>
function switchTab(group, name, btn) {{
  document.querySelectorAll('[data-tab-group="' + group + '"] .tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('[data-tab-panel^="' + group + ':"]').forEach(p => {{
    p.classList.toggle('active', p.getAttribute('data-tab-panel') === group + ':' + name);
  }});
}}
</script>
</body>
</html>
"""


def main() -> None:
    os.makedirs(DOCS_DIR, exist_ok=True)
    page = build_language_page(
        base_css=BASE_CSS,
        svg_compiler_arch=SVG_COMPILER_ARCH,
        svg_agent_workflow=SVG_AGENT_WORKFLOW,
        worked_draft_lam=WORKED_DRAFT_LAM,
        worked_draft_cli=WORKED_DRAFT_CLI,
        worked_opt_lam=WORKED_OPT_LAM,
        worked_opt_cli=WORKED_OPT_CLI,
        worked_metal_w1=WORKED_S4_METAL_W1,
        worked_metal_w3=WORKED_S4_METAL_W3,
        hl_lam=hl_lam,
        hl_c_like=hl_c_like,
        hl_cli=hl_cli,
        metal_kw=METAL_KW,
        metal_fn=METAL_FN,
    )
    out_html = os.path.join(DOCS_DIR, "index.html")
    with open(out_html, "w") as f:
        f.write(page)
    with open(os.path.join(DOCS_DIR, ".nojekyll"), "w") as f:
        f.write("")
    print(f"Wrote {out_html} ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
