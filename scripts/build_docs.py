#!/usr/bin/env python3
"""
Builds `docs/index.html` and `docs/.nojekyll` for the Laminate language & compiler repository.
Self-contained: zero external dependencies or physics-corpus files required.
"""
import html
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(ROOT, "docs")

# ---------------------------------------------------------------------------
# 2. Lightweight Deterministic Syntax Highlighters (Swift, Metal C++, Laminate, CLI)
# ---------------------------------------------------------------------------
LAM_PRIMS = {
    "^", "_", "~", "\\", ",", ".", "'", "i",
    "+", "-", "*", "/", "%", "sin", "cos", "exp", "sqrt",
    "=", "<", ">", "select", "not", "and", "or", "branch", "scan",
    "map", "zip", "reduce", "rotate", "shift3d", "slice", "at", "length", "iota",
}

NUM_RE = re.compile(r"^-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?f?$", re.IGNORECASE)


def hl_lam(code: str) -> str:
    out_lines = []
    for raw_line in code.splitlines():
        comment = ""
        line = raw_line
        if "#" in raw_line:
            idx = raw_line.index("#")
            line = raw_line[:idx]
            comment = f'<span class="hl-cmt">{html.escape(raw_line[idx:])}</span>'

        parts = re.split(r"(\s+|\[|\]|:|;)", line)
        buf = []
        expect_def_name = False
        for p in parts:
            if not p:
                continue
            if p.isspace():
                buf.append(p)
                continue
            esc = html.escape(p)
            if p == ":":
                buf.append(f'<span class="hl-kw">{esc}</span>')
                expect_def_name = True
            elif p == ";":
                buf.append(f'<span class="hl-kw">{esc}</span>')
                expect_def_name = False
            elif p == "import":
                buf.append(f'<span class="hl-kw">{esc}</span>')
            elif p.startswith('"') and p.endswith('"'):
                buf.append(f'<span class="hl-num">{esc}</span>')
            elif expect_def_name:
                buf.append(f'<span class="hl-def">{esc}</span>')
                expect_def_name = False
            elif p.startswith("@"):
                buf.append(f'<span class="hl-entry">{esc}</span>')
            elif p in ("[", "]"):
                buf.append(f'<span class="hl-brk">{esc}</span>')
            elif p in ("true", "false") or NUM_RE.match(p):
                buf.append(f'<span class="hl-num">{esc}</span>')
            elif p in LAM_PRIMS:
                buf.append(f'<span class="hl-prim">{esc}</span>')
            else:
                buf.append(f'<span class="hl-word">{esc}</span>')
        out_lines.append("".join(buf) + comment)
    return "\n".join(out_lines)


SWIFT_KW = {
    "public", "private", "internal", "func", "let", "var", "for", "in", "if",
    "else", "while", "continue", "break", "return", "struct", "init", "defer",
    "guard", "import", "lazy", "true", "false", "nil", "self",
}
SWIFT_TYPES = {
    "Double", "Float", "Int", "Int32", "Bool", "Vec3", "Quad", "PanelMesh",
    "MorinoSolution", "MLXArray", "MLXFast", "Device", "DispatchQueue",
    "Foundation", "MetalKernelHolder", "PreparedKochinPanels", "KernelBackend",
    "ADScalar", "Dual3", "DualD", "ADVec3", "ADQuad", "ADPanelMesh",
}
METAL_KW = {
    "kernel", "void", "device", "const", "uint", "int", "float", "bool",
    "for", "if", "else", "return", "inline", "using", "namespace", "metal",
}
METAL_FN = {
    "sqrt", "sin", "cos", "exp", "max", "min", "fabs",
    "thread_position_in_grid", "buffer",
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


WORKED_DRAFT_LAM = """# Draft: Three 2D wave/geometry kernels written independently with routing sigils
#   ^ = dup, _ = drop, ~ = swap, \\ = dip, , = pair, . = unpair, ' = curry

# @w1: Recomputes cos/sin inside per-vertex map instead of hoisting cis(phi)
@w1_heel_pts
  [ ^ cos ~ sin ,
    [ ^ ] \\ ~ [ ^ ] \\ ~
    [ . ] \\ . [ ~ ] \\ * [ * ] \\ -
    [ [ . ] \\ . ~ [ ~ ] \\ * [ * ] \\ + ] \\
    ~ , ] ' map ;

# @w2: Materializes modulated complex array, then runs TWO separate map+reduce passes
@w2_wave_energy
  [ ^ sin ~ cos ,
    [ ^ ] \\ ~ [ ^ ] \\ ~
    [ . ] \\ . ~ [ ~ ] \\ * [ * ] \\ -
    [ [ . ] \\ . [ ~ ] \\ * [ * ] \\ + ] \\
    ~ , ] zip
  ^ [ . _ ] map 0.0 [ + ] reduce ^ *
  ~ [ . ~ _ ] map 0.0 [ + ] reduce ^ * + ;

# @w3: Reconstructs 2D wake elevation zeta(x,y) = sum_m Re(A_m * exp(i*(kx*x + ky*y)))
@w3_wake_field
  ~ [ ~ [ 0.0 ] \\
    [ [ . ] \\ [ . ] \\ . [ ~ ] \\ * [ * ] \\ +
      [ . ] \\ ^ cos [ sin * ] \\ ~ [ * ] \\ - +
    ] ' reduce ] ' map ;"""

WORKED_DRAFT_CLI = """$ ./lam check -corpus draft.lam -problems problems.json -all -backend both
  PASS  @w1_heel_pts              2/2 tests  [both]
  PASS  @w2_wave_energy           2/2 tests  [both]
  PASS  @w3_wake_field            1/1 tests  [both]

Summary: 3/3 passed

$ ./lam stats -corpus draft.lam -problems problems.json
=== Laminate Static & Dynamic Cost Ledger ===
  L_compute:             46.00  (ALU=1.0, SFU [cos/sin]=3.0)
  L_plumbing:             7.10  (142 zero-SSA routing sigils * 0.05)
  L_static:              53.10

=== Dynamic Op Cost (W_dyn, Hardware-Aligned) ===
  @w1_heel_pts            W_dyn =     14.00  (cos + sin evaluated per vertex!)
  @w2_wave_energy         W_dyn =     16.75  (2 separate map+reduce passes!)
  @w3_wake_field          W_dyn =     48.00  (3 modes per field point)
  W_dyn_total:            78.75
# ^ Instant VM feedback: @w1 pays 8.0 SFU ops/vertex for loop-invariant cos/sin,
#   and @w2 traverses the modulated wave array twice instead of reducing a tuple."""

WORKED_OPT_LAM = """# Hoisted & Factored Corpus: SO(2) hull rotation == U(1) complex phasor multiplication
# Pure-plumbing words ([plumb]) use sigils+digits only (0 emitted SSA instructions):
: ~1  [ . ] \\ . [ ~ ] \\ ;

# Domain compute words ([comp]) share complex phasor arithmetic across all 3 kernels:
: pmul2  ~1 * [ * ] \\ ;
: cis    ^ cos ~ sin , ;
: c_mul  [ ^ ] \\ ~ [ ^ ] \\ ~ pmul2 -
         [ . ~ , pmul2 + ] \\ ~ , ;

# 1. Hoists cis(phi) outside the vertex map (2 SFU ops total instead of 2*N!)
@w1_heel_pts
  cis [ c_mul ] ' map ;

# 2. Single-pass complex tuple reduction (0 intermediate array allocations)
@w2_wave_energy
  [ cis c_mul ] zip
  0.0 ^ , [ ~1 + [ + ] \\ , ] reduce
  ^ pmul2 + ;

# 3. Reuses the exact same 2D dot-product + cis + c_mul operator in registers
@w3_wake_field
  ~ [ ~ [ 0.0 ] \\
    [ [ . ] \\ pmul2 + cis c_mul . _ + ] ' reduce
  ] ' map ;"""

WORKED_OPT_CLI = """$ ./lam check -corpus corpus.lam -problems problems.json -all -backend both
  PASS  @w1_heel_pts              2/2 tests  [both]
  PASS  @w2_wave_energy           2/2 tests  [both]
  PASS  @w3_wake_field            1/1 tests  [both]

$ ./lam stats -corpus corpus.lam -problems problems.json
=== Laminate Static & Dynamic Cost Ledger ===
  Dictionary:            24.45  (4 words: 1 [plumb], 3 [comp])
  L_compute:             38.00  |  L_plumbing: 3.15
  L_static:              41.15  (-22.5% static cost)

=== Dynamic Op Cost (W_dyn, Hardware-Aligned) ===
  @w1_heel_pts            W_dyn =      8.00  (-42.9%: cos/sin hoisted once!)
  @w2_wave_energy         W_dyn =     15.25  (fused 1-pass tuple reduction!)
  @w3_wake_field          W_dyn =     48.00  (0 B intermediate buffers)
  W_dyn_total:            71.25

# Benchmarked at scale (65k vertices + 65k modes + 256x4,096 wake on Apple M1):
#   1-Core C99 (-O3):   0.729 ms -> 0.390 ms  (1.87x faster)
#   Apple M1 Metal GPU: 4.345 ms -> 2.458 ms  (1.77x faster)"""

WORKED_S4_METAL_W1 = """// Generated by: ./lam compile -corpus corpus.lam -entry w1_heel_pts
// Notice: ALL `,`, `.`, `\\`, `'`, `~1`, `pmul2`, `cis`, `c_mul` vanished on the
// compile-time SymVal stack -> 9 flat SSA float/int registers, hoisted cos/sin!
kernel void lam_kernel(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 4u) return;
    const float v_1 = cos(in_buf[8]);
    const float v_2 = sin(in_buf[8]);
    const int   v_3 = (0 + (((int)gid)) * 2);
    const float v_4 = (in_buf[(v_3 + 1)] * v_2);
    const float v_5 = (in_buf[v_3] * v_1);
    const float v_6 = (v_5 - v_4);
    const float v_7 = (in_buf[(v_3 + 1)] * v_1);
    const float v_8 = (in_buf[v_3] * v_2);
    const float v_9 = (v_8 + v_7);
    out_buf[(((int)gid) * 2)]     = v_6;
    out_buf[((((int)gid) * 2) + 1)] = v_9;
}"""

WORKED_S4_METAL_W3 = """// Generated by: ./lam compile -corpus corpus.lam -entry w3_wake_field
// Outer `' map` -> Metal GPU grid (`gid`); inner `' reduce` -> zero-spill
// register loop (`acc_2`), dead-code-eliminating even the unused Im(c_mul)!
kernel void lam_kernel(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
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
        acc_2 = (acc_2 + v_12);
    }
    out_buf[(((int)gid) * 1)] = acc_2;
}"""

SVG_COMPILER_ARCH = """<svg class="diagram-svg" viewBox="0 0 1120 330" role="img" aria-label="Laminate compilation pipeline from point-free concatenative source through SymVal SROA unboxing, target-aware pull-array fusion, and stack-duality reverse AD to C99 and Apple Metal">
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
  <text x="135" y="64" text-anchor="middle" font-size="11" font-weight="700" fill="#38bdf8" letter-spacing="0.06em">1 &middot; .LAM SPECIFICATION</text>
  <text x="135" y="88" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="700" fill="#f8fafc">35 Primitives (7 Sigils)</text>
  <line x1="34" y1="104" x2="236" y2="104" stroke="#1e3a5f" stroke-width="1"/>
  <text x="32" y="128" font-size="11.5" fill="#e2e8f0" font-weight="600">&bull; Routing Sigils (0 SSA ops)</text>
  <text x="42" y="146" font-family="JetBrains Mono, monospace" font-size="10.8" fill="#7dd3fc">^ _ ~ \\ , . &apos;  [plumb]</text>
  <text x="32" y="174" font-size="11.5" fill="#e2e8f0" font-weight="600">&bull; Parallel Array SOACs</text>
  <text x="42" y="192" font-family="JetBrains Mono, monospace" font-size="10.6" fill="#7dd3fc">map zip reduce shift3d</text>
  <text x="32" y="220" font-size="11.5" fill="#e2e8f0" font-weight="600">&bull; Acyclic Helper DAG</text>
  <text x="42" y="238" font-size="10.8" fill="#94a3b8">876&ndash;2,501 tok (36&ndash;89 SLOC)</text>
  <rect x="30" y="256" width="210" height="28" rx="7" fill="rgba(52,211,153,0.14)" stroke="rgba(52,211,153,0.4)"/>
  <text x="135" y="274" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="700" fill="#6ee7b7">0 Pointer / Index Boilerplate</text>

  <!-- Arrow 1 -> 2 (Primal) & 1 -> 2b (lam grad) -->
  <path d="M 254 128 L 296 106" fill="none" stroke="#0284c7" stroke-width="1.9" marker-end="url(#arrBlue)"/>
  <path d="M 254 214 L 296 236" fill="none" stroke="#7c3aed" stroke-width="1.9" marker-end="url(#arrPurple)"/>

  <!-- Stage 2a: SymVal Symbolic Abstract Interpreter -->
  <rect x="302" y="34" width="268" height="122" rx="11" fill="#f0f9ff" stroke="#38bdf8" stroke-width="1.5"/>
  <text x="318" y="57" font-size="11" font-weight="700" fill="#0369a1" letter-spacing="0.05em">2A &middot; SYMVAL ABSTRACT STACK (SROA)</text>
  <text x="318" y="79" font-size="12" font-weight="700" fill="#0f172a">Compile-Time Tuple &amp; Closure Elimination</text>
  <text x="318" y="99" font-size="10.8" fill="#334155">Executes <tspan font-family="JetBrains Mono, monospace">^ _ ~ \\ , . &apos;</tspan> and word boundaries</text>
  <text x="318" y="116" font-size="10.8" fill="#334155">symbolically; unboxes nested <tspan font-family="JetBrains Mono, monospace">SymPair</tspan> trees</text>
  <text x="318" y="136" font-family="JetBrains Mono, monospace" font-size="10.4" font-weight="700" fill="#0284c7">&rarr; Flat SSA scalar registers (0 heap/boxing)</text>

  <!-- Stage 2b: lam grad Stack-Duality AD -->
  <rect x="302" y="176" width="268" height="122" rx="11" fill="#faf5ff" stroke="#a855f7" stroke-width="1.5"/>
  <text x="318" y="199" font-size="11" font-weight="700" fill="#6d28d9" letter-spacing="0.05em">2B &middot; ./LAM GRAD STACK DUALITY</text>
  <text x="318" y="221" font-size="12" font-weight="700" fill="#1e1b4b">Source-to-Source Reverse-Mode AD</text>
  <text x="318" y="241" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#4c1d95">(f g)&dagger;=g&dagger;f&dagger;  ^&dagger;=+  +&dagger;=^  ,&dagger;=.  shift&dagger;=&minus;d</text>
  <text x="318" y="260" font-size="10.8" fill="#334155">Emits pure <tspan font-family="JetBrains Mono, monospace">.lam</tspan> VJP with register tapes</text>
  <text x="318" y="280" font-family="JetBrains Mono, monospace" font-size="10.4" font-weight="700" fill="#6d28d9">&rarr; Feeds directly back into SymVal SROA</text>

  <!-- Loop arrow from 2b -> 2a & arrows -> Stage 3 -->
  <path d="M 436 176 L 436 160" fill="none" stroke="#7c3aed" stroke-width="1.7" stroke-dasharray="4,2" marker-end="url(#arrPurple)"/>
  <line x1="570" y1="95" x2="612" y2="142" stroke="#0284c7" stroke-width="1.9" marker-end="url(#arrBlue)"/>
  <line x1="570" y1="237" x2="612" y2="190" stroke="#7c3aed" stroke-width="1.9" marker-end="url(#arrPurple)"/>

  <!-- Stage 3: Target-Aware Pull-Array Lowering -->
  <rect x="618" y="76" width="224" height="180" rx="11" fill="#f8fafc" stroke="#64748b" stroke-width="1.5"/>
  <text x="632" y="100" font-size="11" font-weight="700" fill="#334155" letter-spacing="0.05em">3 &middot; PULL-ARRAY FUSION</text>
  <text x="632" y="122" font-size="12" font-weight="700" fill="#0f172a">Target-Aware SOAC Lowering</text>
  <text x="632" y="144" font-size="10.8" fill="#334155">&bull; <tspan font-weight="700">TargetC:</tspan> hoists curried</text>
  <text x="642" y="160" font-size="10.6" fill="#475569">tables into CPU L1 cache</text>
  <text x="632" y="182" font-size="10.8" fill="#334155">&bull; <tspan font-weight="700">TargetMetal:</tspan> streams lazy</text>
  <text x="642" y="198" font-size="10.6" fill="#475569">pull-arrays (&gt;64f) in regs</text>
  <text x="632" y="220" font-size="10.8" fill="#334155">&bull; <tspan font-weight="700">shift3d:</tspan> 1-float stencil</text>
  <text x="642" y="236" font-size="10.6" fill="#047857" font-weight="600">0 B per-thread DRAM spills</text>

  <!-- Arrows 3 -> 4a / 4b -->
  <path d="M 842 136 L 882 96" fill="none" stroke="#059669" stroke-width="1.9" marker-end="url(#arrEmerald)"/>
  <path d="M 842 196 L 882 234" fill="none" stroke="#059669" stroke-width="1.9" marker-end="url(#arrEmerald)"/>

  <!-- Stage 4a: Apple Metal GPU -->
  <rect x="888" y="34" width="216" height="122" rx="11" fill="#ecfdf5" stroke="#10b981" stroke-width="1.6"/>
  <text x="902" y="57" font-size="11" font-weight="700" fill="#047857" letter-spacing="0.05em">4A &middot; APPLE METAL GPU</text>
  <text x="902" y="79" font-size="12" font-weight="700" fill="#064e3b">Fused .metal &amp; Pipelines</text>
  <text x="902" y="99" font-size="10.7" fill="#065f46">&bull; 8.4&ndash;25.2&times; vs Swift+MLX</text>
  <text x="902" y="117" font-size="10.7" fill="#065f46">&bull; 10.4&times; GPU vs C99 Rev. AD</text>
  <text x="902" y="135" font-size="10.7" font-weight="700" fill="#047857">&bull; 60.4 MCUPS (45&ndash;84% DRAM)</text>

  <!-- Stage 4b: Vectorized C99 -->
  <rect x="888" y="176" width="216" height="122" rx="11" fill="#f0fdf4" stroke="#34d399" stroke-width="1.5"/>
  <text x="902" y="199" font-size="11" font-weight="700" fill="#047857" letter-spacing="0.05em">4B &middot; VECTORIZED C99 CPU</text>
  <text x="902" y="221" font-size="12" font-weight="700" fill="#064e3b">clang -O3 (IEEE parity)</text>
  <text x="902" y="241" font-size="10.7" fill="#065f46">&bull; 11.7&times; 1-core GL9 vs Swift</text>
  <text x="902" y="259" font-size="10.7" fill="#065f46">&bull; 50.5k 2-DOF solves/s (1c)</text>
  <text x="902" y="277" font-size="10.7" font-weight="700" fill="#047857">&bull; ~4e-7 parity vs Metal GPU</text>
</svg>"""

SVG_AGENT_WORKFLOW = """<svg class="diagram-svg" viewBox="0 0 1080 286" role="img" aria-label="Agent-native Laminate co-design loop combining LLM algebraic synthesis with deterministic lam check verification, W_dyn dynamic op costing, lam grad AD, and Metal GPU compilation">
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
  <text x="46" y="114" font-size="12.5" font-weight="700" fill="#1e1b4b">SOAC &amp; Algebra Synthesis</text>
  <text x="46" y="135" font-size="10.8" fill="#475569">&bull; Express physics with <tspan font-family="JetBrains Mono, monospace">map/zip/</tspan></text>
  <text x="54" y="151" font-size="10.8" fill="#475569"><tspan font-family="JetBrains Mono, monospace">reduce/shift3d</tspan> &amp; sigils</text>
  <text x="46" y="171" font-size="10.8" fill="#475569">&bull; Hoist loop invariants, power/</text>
  <text x="54" y="187" font-size="10.8" fill="#475569">Horner bases &amp; recurrences</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="266" y1="137" x2="304" y2="137" stroke="#0284c7" stroke-width="2.0" marker-end="url(#wfArr)"/>

  <!-- Box 2: Deterministic DAG, Shape & VM Gate -->
  <rect x="310" y="64" width="224" height="146" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="1.9"/>
  <rect x="324" y="76" width="128" height="20" rx="9" fill="#e0f2fe"/>
  <text x="388" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="700" fill="#0369a1">2 &middot; DETERMINISTIC</text>
  <text x="324" y="114" font-size="12.5" font-weight="700" fill="#0f172a">./lam check</text>
  <text x="324" y="135" font-size="10.8" fill="#334155">&bull; Acyclic DAG &amp; bidirectional</text>
  <text x="332" y="151" font-size="10.8" fill="#334155"><tspan font-family="JetBrains Mono, monospace">[plumb]</tspan>/<tspan font-family="JetBrains Mono, monospace">[comp]</tspan> naming check</text>
  <text x="324" y="171" font-size="10.8" fill="#334155">&bull; Static GPU tensor shapes</text>
  <text x="324" y="187" font-size="10.8" fill="#0369a1" font-weight="600">&bull; Exact float fixtures (&lt;5 ms)</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="534" y1="137" x2="572" y2="137" stroke="#0284c7" stroke-width="2.0" marker-end="url(#wfArr)"/>

  <!-- Box 3: Hardware-Aligned Static + Dynamic Cost Ledger -->
  <rect x="578" y="64" width="236" height="146" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="1.9"/>
  <rect x="592" y="76" width="128" height="20" rx="9" fill="#e0f2fe"/>
  <text x="656" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="700" fill="#0369a1">3 &middot; DETERMINISTIC</text>
  <text x="592" y="114" font-size="12.5" font-weight="700" fill="#0f172a">./lam stats -problems</text>
  <text x="592" y="135" font-size="10.8" fill="#334155">&bull; <tspan font-family="JetBrains Mono, monospace" font-weight="700">L_plumbing:</tspan> <tspan font-family="JetBrains Mono, monospace">0.05</tspan> per sigil</text>
  <text x="592" y="153" font-size="10.8" fill="#334155">&bull; <tspan font-family="JetBrains Mono, monospace" font-weight="700">W_dyn:</tspan> VM dynamic ops/elem</text>
  <text x="602" y="169" font-family="JetBrains Mono, monospace" font-size="10.1" fill="#0369a1">ALU=1.0, at=1.5, SFU=4.0</text>
  <text x="592" y="187" font-size="10.6" fill="#475569">Exposes unhoisted work instantly</text>

  <!-- Feedback arc 3 -> 1 -->
  <path d="M 696 64 C 696 28, 148 28, 148 58" fill="none" stroke="#7c3aed" stroke-width="1.9" stroke-dasharray="5,3" marker-end="url(#wfFeedback)"/>
  <text x="422" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="#5b21b6">Target-portable algorithmic iteration (no live GPU timer needed &middot; zero host-CPU overfitting)</text>

  <!-- Arrow 3 -> 4 -->
  <line x1="814" y1="137" x2="852" y2="137" stroke="#059669" stroke-width="2.1" marker-end="url(#wfGreen)"/>

  <!-- Box 4: Deterministic AD & Native GPU Compilation -->
  <rect x="858" y="64" width="190" height="146" rx="11" fill="#ecfdf5" stroke="#059669" stroke-width="1.9"/>
  <rect x="872" y="76" width="136" height="20" rx="9" fill="#d1fae5"/>
  <text x="940" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.6" font-weight="700" fill="#065f46">4 &middot; 100% AUTOMATIC</text>
  <text x="872" y="114" font-size="12.4" font-weight="700" fill="#064e3b">grad / compile / pipeline</text>
  <text x="872" y="135" font-size="10.8" fill="#065f46">&bull; Auto-synthesized VJPs</text>
  <text x="872" y="153" font-size="10.8" fill="#065f46">&bull; Standalone C99 (<tspan font-family="JetBrains Mono, monospace">-O3</tspan>)</text>
  <text x="872" y="171" font-size="10.8" fill="#065f46">&bull; Fused <tspan font-family="JetBrains Mono, monospace">.metal</tspan> shaders &amp;</text>
  <text x="880" y="187" font-size="10.8" fill="#065f46">multi-kernel CFD loops</text>

  <text x="540" y="248" text-anchor="middle" font-size="10.8" fill="#475569">Because <tspan font-family="JetBrains Mono, monospace" font-weight="600">check</tspan> and <tspan font-family="JetBrains Mono, monospace" font-weight="600">W_dyn</tspan> run deterministically on tiny unit-test tensors in milliseconds, even fast lightweight models author roofline GPU kernels.</text>
</svg>"""


# ---------------------------------------------------------------------------
# 4. Assemble Part I (`docs/index.html`) & Part II (`docs/cfd.html`)
# ---------------------------------------------------------------------------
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
    gap: 1.4rem;
    overflow-x: auto;
    padding: 0.7rem 1.5rem;
    font-size: 0.86rem;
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

  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.5rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }}

  .viz-grid {{
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 1.25rem;
    align-items: stretch;
  }}
  @media (max-width: 920px) {{
    .viz-grid {{ grid-template-columns: 1fr; }}
  }}
  .viz-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.7rem;
  }}
  .viz-title {{
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--ink);
  }}
  .viz-controls {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    font-size: 0.8rem;
    color: var(--ink-muted);
  }}
  .viz-controls label {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    cursor: pointer;
    user-select: none;
  }}
  canvas.physics-canvas {{
    width: 100%;
    height: auto;
    border-radius: 9px;
    border: 1px solid #cbd5e1;
    display: block;
    background: #071324;
    cursor: crosshair;
  }}
  .viz-footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.6rem;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: var(--ink-subtle);
  }}
  .colorbar {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
  }}
  .colorbar-grad {{
    width: 110px;
    height: 10px;
    border-radius: 4px;
    background: linear-gradient(90deg, #0c4a6e 0%, #0284c7 28%, #f8fafc 46%, #f59e0b 74%, #b91c1c 100%);
    border: 1px solid #cbd5e1;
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
  .badge-win {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    background: #dcfce7;
    color: #166534;
  }}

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

  .bar-group {{
    margin: 1.1rem 0 1.5rem;
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 245px 1fr 115px;
    align-items: center;
    gap: 0.85rem;
    margin-bottom: 0.55rem;
    font-size: 0.85rem;
  }}
  @media (max-width: 680px) {{
    .bar-row {{ grid-template-columns: 1fr; gap: 0.25rem; margin-bottom: 0.85rem; }}
  }}
  .bar-label {{
    font-weight: 600;
    color: #334155;
  }}
  .bar-track {{
    background: #f1f5f9;
    height: 22px;
    border-radius: 6px;
    overflow: hidden;
    position: relative;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 6px;
    transition: width 0.4s ease;
  }}
  .bar-fill.chine-cpu {{ background: #94a3b8; }}
  .bar-fill.chine-mlx {{ background: #f59e0b; }}
  .bar-fill.lam-sync {{ background: #0ea5e9; }}
  .bar-fill.lam-gpu  {{ background: linear-gradient(90deg, #059669, #10b981); }}
  .bar-val {{
    font-family: var(--font-mono);
    font-size: 0.82rem;
    text-align: right;
    font-weight: 600;
    color: #0f172a;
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
    cfd_cls = ' class="active"' if active_page == "cfd" else ""
    return f"""<div class="site-bar">
  <div class="container">
    <div class="site-brand">Laminate <span class="tag">.lam &middot; C99 &amp; Apple Metal</span></div>
    <div class="site-switch" role="navigation" aria-label="Documentation sections">
      <a href="index.html"{lang_cls}>Part I: Language &amp; Compiler Pipeline</a>
      <a href="https://github.com/electricshipwrights/laminate-physics">Physics &amp; 3D CFD Corpus &nearr;</a>
    </div>
  </div>
</div>"""


CIS_AD_LAM_EX = r"""# 1. Author a 1-line primal word: angle theta -> unit phasor (cos(theta), sin(theta))
: cis  ^ cos ~ sin , ;

# 2. Run deterministic source-to-source reverse AD (`./lam grad -word cis -in "f32" -split`):
#    Notice how fan-out (`^`) dualizes to `+`, pair (`,`) dualizes to unpair (`.`),
#    and nonlinear `cos`/`sin` stash `(-sin(theta), cos(theta))` on an unboxed register tape!
: cis_fwd  ^ ^ cos ~ sin -1.0 * ~ [ ~ ] \ ~ ^ sin ~ cos ~ [ ~ ] \ [ [ , ] \ ] \ , ;
: cis_bwd  . [ [ . ] \ ] \ [ ~ ] \ ~ * ~ [ ~ ] \ ~ * + ;
: cis_vjp  [ ^ ^ cos ~ sin -1.0 * ~ [ ~ ] \ ~ ^ sin ~ cos ~ [ ~ ] \ [ [ , ] \ ] \ , ] \
           ~ _ . [ [ . ] \ ] \ [ ~ ] \ ~ * ~ [ ~ ] \ ~ * + ;

@grad_cis  cis_vjp ;"""

CIS_AD_METAL_EX = """// 3. Compile `@grad_cis` (`./lam compile -entry grad_cis`):
//    EVERY single routing sigil (`^ _ ~ \\ , .`) and register-tuple tape op vanishes at
//    compile time on the SymVal stack -> flat textbook chain-rule SSA scalar registers!
kernel void lam_kernel(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 1u) return;
    const float v_1 = cos(in_buf[0]);          // primal cos(theta) (dead-code eliminated by Metal)
    const float v_2 = sin(in_buf[0]);
    const float v_3 = (v_2 * -1.0f);           // tape_0 = -sin(theta)
    const float v_4 = sin(in_buf[0]);
    const float v_5 = cos(in_buf[0]);          // tape_1 = +cos(theta)
    const float v_6 = (in_buf[(1 + 1)] * v_5); // d_im * cos(theta)
    const float v_7 = (in_buf[1] * v_3);       // d_re * (-sin(theta))
    const float v_8 = (v_6 + v_7);             // d_theta = -sin(theta)*d_re + cos(theta)*d_im
    out_buf[0] = v_8;
}"""

SIGIL_TRACE_LAM = r"""# Pure-plumbing plies ([plumb]) use ONLY sigils + digits (0 emitted SSA instructions):
: ~^   [ ^ ] \ ~ ;          # "over":  a b   -- a b a
: ._   . _ ;                # "fst":   (a,b) -- a
: .~_  . ~ _ ;              # "snd":   (a,b) -- b
: ..   . . ;                # unpack nested 3-tuple: (a,(b,c)) -- a b c
: ,,   , , ;                # pack 3-tuple:          a b c     -- (a,(b,c))
: ~1   [ . ] \ . [ ~ ] \ ;  # transpose pair-of-pairs: (a,b) (c,d) -- a c b d

# Compute plies ([comp]) contain >= 1 ASCII letter and perform real math or SOACs:
: sq      ^ * ;                         # x -- x*x
: fma     * + ;                         # a b c -- a + b*c
: lerp    [ ~^ - ] \ fma ;              # a b t -- a + (b - a)*t
: c_add   ~1 + [ + ] \ , ;              # (ar,ai) (br,bi) -- (ar+br, ai+bi)
: v3_dot  ~1 [ ~1 * ] \ [ * + ] \ + ;   # 3D dot product in 3 FMA/mul registers"""

QUICKSTART_CLI = """# Install directly via Go, or build locally from source
$ go install github.com/electricshipwrights/laminate/cmd/lam@latest
$ go test ./...
$ go build -buildvcs=false -o lam ./cmd/lam

# 1. Inspect the 35 primitives (7 routing sigils + 28 compute/SOAC primitives)
$ ./lam primitives

# 2. Validate acyclic DAG, [plumb]/[comp] naming, GPU shapes, and multi-backend parity (-backend both, or -backend all with Metal GPU)
$ ./lam check -corpus examples/geometry/geometry.lam -problems examples/geometry/problems.json -all -backend both

# 3. Profile two-tier static cost (L_compute + L_plumbing) and dynamic hardware ops/item (W_dyn)
$ ./lam stats -corpus examples/geometry/geometry.lam -problems examples/geometry/problems.json

# 4. Synthesize reverse-mode adjoint (.lam -> .lam VJP) via stack duality
$ ./lam grad -corpus examples/geometry/geometry.lam -word bessel_j1_ratio -in "f32; f32"

# 5. Compile a single kernel or a multi-stage layup schedule to C99 (-O3) & Apple Metal (.metal)
$ ./lam compile -corpus examples/geometry/geometry.lam -problems examples/geometry/problems.json -entry g3_quad_gauss9 -out /tmp/quad
$ ./lam pipeline -corpus examples/stencil3d/heat3d.lam -problems examples/stencil3d/problems.json \\
    -schedule "s1_laplacian:1,s2_euler_step:4" -resize-arrays 32768 -out /tmp/heat3d"""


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
<title>Laminate — Point-Free Symbolic Array Language, Reverse-Mode AD &amp; GPU Compiler</title>
<style>
{base_css}
{SHARED_SITE_BANNER_CSS}
</style>
</head>
<body>

{render_site_bar("lang")}

<header class="hero">
  <div class="container">
    <div class="eyebrow">Part I &middot; Language, Symbolic Pull-Array Compiler &amp; Agent Co-Design Pipeline</div>
    <h1>Laminate: A 35-Primitive Concatenative Array Language That Compiles to Zero-Overhead C99 &amp; Apple Metal</h1>
    <p class="lead">
      <strong>Laminate</strong> (<code style="color:#7dd3fc;">.lam</code>, CLI <code style="color:#7dd3fc;">./lam</code>) is an
      agent-native, point-free array language designed around a simple compiler guarantee: stack routing sigils
      (<code style="color:#7dd3fc;">^ _ ~ &#92; , . &apos;</code>), nested tuples, curried closures, and helper definitions
      (<em>plies</em>) execute <strong>100% at compile time on an abstract symbolic stack</strong>&mdash;curing compact point-free
      corpora (<code style="color:#7dd3fc;">876&ndash;2,501</code> tokens across <code style="color:#7dd3fc;">36&ndash;89</code> non-blank lines)
      into flat scalar SSA registers, source-to-source reverse-mode adjoints
      (<code style="color:#6ee7b7;">./lam grad</code>), and fused GPU compute pipelines.
    </p>
    <div class="stat-grid">
      <div class="stat-card">
        <div class="val">35 Primitives</div>
        <div class="lbl">7 Zero-SSA Sigils + 28 Compute/SOACs</div>
        <div class="sub">Complete vocabulary for geometry, linear/nonlinear solvers, stencils &amp; parallel reductions</div>
      </div>
      <div class="stat-card">
        <div class="val emerald">0 Heap / 0 Box</div>
        <div class="lbl">Compile-Time SymVal Stack (SROA)</div>
        <div class="sub">Arbitrarily deep tuples &amp; helper plies lower to flat scalar <code style="color:#a7f3d0;">float</code>/<code style="color:#a7f3d0;">int</code> registers</div>
      </div>
      <div class="stat-card">
        <div class="val">(f g)&dagger; = g&dagger; f&dagger;</div>
        <div class="lbl">Algebraic Reverse-Mode AD</div>
        <div class="sub"><code style="color:#7dd3fc;">./lam grad</code> transforms <code style="color:#7dd3fc;">.lam &rarr; .lam</code> VJPs via concatenative stack duality</div>
      </div>
      <div class="stat-card">
        <div class="val amber">W<sub>dyn</sub> Ledger</div>
        <div class="lbl">Millisecond Algorithmic Feedback</div>
        <div class="sub">Deterministic VM op-costing guides LLM agents to hoist &amp; fuse GPU kernels without hardware timers</div>
      </div>
    </div>
  </div>
</header>

<nav class="toc">
  <div class="container">
    <a href="#why-laminate">1. Why Laminate?</a>
    <a href="#primitives-sigils">2. Sigils &amp; 35 Primitives</a>
    <a href="#compiler-pipeline">3. Symbolic Compiler &amp; Layup Fusion</a>
    <a href="#reverse-ad">4. Reverse-Mode AD (lam grad)</a>
    <a href="#agent-wdyn">5. Agent Co-Design &amp; W<sub>dyn</sub></a>
    <a href="#worked-example">6. Worked Example (&rarr; Metal)</a>
    <a href="#quickstart">7. CLI &amp; CFD Stress-Tests &rarr;</a>
  </div>
</nav>

<main class="container">

  <!-- ===================================================================== -->
  <!-- SECTION 1: WHY LAMINATE?                                              -->
  <!-- ===================================================================== -->
  <section id="why-laminate">
    <h2>1. The GPU Abstraction Gap &mdash; and Why Laminate Uses a Symbolic Stack</h2>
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
      <strong>Laminate</strong> closes this gap by combining <strong>point-free concatenative composition</strong> (inspired by Joy and Forth,
      with zero named local variables or pointer aliasing) with <strong>Second-Order Array Combinators (SOACs)</strong>
      (<code class="inline">map</code>, <code class="inline">zip</code>, <code class="inline">reduce</code>, <code class="inline">shift3d</code>).
      Like laying up composite plies into a monolithic hull laminate, each defined helper word (<code class="inline">: name body... ;</code>) is a
      reusable <em>ply</em> with <strong>zero runtime call or struct-boxing overhead</strong>, and multi-stage time-stepping loops
      (<code class="inline">./lam pipeline -schedule ...</code>) are <em>layup schedules</em> cured directly into standalone C99 and Apple Metal binaries.
    </p>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 2: THE 35 PRIMITIVES & TWO-TIER ROUTING SIGILS                -->
  <!-- ===================================================================== -->
  <section id="primitives-sigils">
    <h2>2. The 35 Primitives &amp; Two-Tier Sigil Naming Contract</h2>
    <p>
      A Laminate corpus (<code class="inline">.lam</code>) consists of an acyclic dictionary of helper plies
      (<code class="inline">: name body... ;</code>) followed by one or more compiled entrypoints
      (<code class="inline">@entrypoint_name body... ;</code>). Values flow left-to-right on an implicit data stack, while
      bracketed quotations (<code class="inline">[ ... ]</code>) represent first-class blocks passed to array and control combinators.
    </p>

    <h3>A. The 7 Compile-Time Routing Sigils (<code class="inline">0</code> Emitted SSA Instructions)</h3>
    <p>
      In naive stack languages, stack shuffling (<code class="inline">dup</code>, <code class="inline">swap</code>) and tuple packing
      clutter both visual reading and runtime execution. Laminate assigns all seven pure data-routing operations to single-character
      ASCII sigils that manipulate compiler references at compile time and emit <strong>zero runtime instructions</strong>:
    </p>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Sigil</th>
            <th>Stack Effect</th>
            <th>Operation</th>
            <th>Compile-Time <code class="inline">SymVal</code> Behavior</th>
            <th class="num">Emitted SSA Ops</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code class="inline">^</code></td>
            <td><code class="inline">a -- a a</code></td>
            <td><strong>Duplicate</strong> top item</td>
            <td>Copies symbolic SSA register handle (materializes lazy arrays once)</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><code class="inline">_</code></td>
            <td><code class="inline">a --</code></td>
            <td><strong>Drop</strong> top item</td>
            <td>Pops symbolic handle (unused upstream pure expressions dead-code eliminate)</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><code class="inline">~</code></td>
            <td><code class="inline">a b -- b a</code></td>
            <td><strong>Swap</strong> top two items</td>
            <td>Swaps top two <code class="inline">SymVal</code> pointers on compiler stack</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><code class="inline">&#92;</code></td>
            <td><code class="inline">a [Q] -- (Q) a</code></td>
            <td><strong>Dip</strong> quotation below top</td>
            <td>Temporarily shelters <code class="inline">a</code>, evaluates <code class="inline">Q</code> on stack beneath, restores <code class="inline">a</code></td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><code class="inline">,</code></td>
            <td><code class="inline">a b -- (a, b)</code></td>
            <td><strong>Pair</strong> two data values</td>
            <td>Forms unboxed compile-time <code class="inline">SymPair(a, b)</code> (nestable to arbitrary trees/structs)</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><code class="inline">.</code></td>
            <td><code class="inline">(a, b) -- a b</code></td>
            <td><strong>Unpair</strong> tuple onto stack</td>
            <td>Pushes left &amp; right <code class="inline">SymVal</code> children back onto compiler stack</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
          <tr>
            <td><code class="inline">&apos;</code></td>
            <td><code class="inline">a [Q] -- [a Q]</code></td>
            <td><strong>Curry</strong> value into quotation</td>
            <td>Captures <code class="inline">a</code> onto front of <code class="inline">Q</code>&rsquo;s compile-time bound environment</td>
            <td class="num"><span class="badge badge-fast">0 ops</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="callout">
      <strong>Compiler-Enforced Bidirectional Naming (<code class="inline">[plumb]</code> vs. <code class="inline">[comp]</code>):</strong>
      To keep code honest at a glance, Laminate&rsquo;s parser inductively classifies every dictionary word over the DAG.
      Words built <em>exclusively</em> from routing sigils (<code class="inline">[plumb]</code>) <strong>must</strong> be named using
      only sigils and digits (e.g. <code class="inline">~^</code>, <code class="inline">._</code>, <code class="inline">..</code>,
      <code class="inline">~1</code>; leading-dot digit tokens like <code class="inline">.3</code> are rejected so float literals write
      <code class="inline">0.3</code> unambiguously). Words containing any arithmetic, literal, or SOAC (<code class="inline">[comp]</code>)
      <strong>must</strong> contain at least one ASCII letter (e.g. <code class="inline">lerp</code>, <code class="inline">c_mul</code>).
      When reading any <code class="inline">.lam</code> file, alphanumeric tokens are <em>guaranteed</em> to be where hardware work happens.
      Numbered <code class="inline">[plumb]</code> helpers (such as <code class="inline">~1</code> or <code class="inline">~2</code>) are corpus-local
      wiring plies rather than global standard-library names, so syntactic token count (<code class="inline">./lam stats</code> / <code class="inline">wc -w</code>)
      is a more faithful size measure than line count.
    </div>

    <div class="code-pane" style="margin: 1rem 0 1.6rem;">
      <div class="code-head">
        <span class="lang-tag">Two-Tier Dictionary Plies in Practice ([plumb] Sigil Wiring vs. [comp] Domain Math)</span>
        <span class="meta-tag emerald">Enforced at parse time by ./lam check</span>
      </div>
      <pre class="code-body">{hl_lam(SIGIL_TRACE_LAM)}</pre>
    </div>

    <h3>B. The 28 Compute, Control &amp; Parallel Array Primitives</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Category</th>
            <th>Primitives</th>
            <th>Semantics &amp; Lowering</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Scalar Arithmetic (5)</strong></td>
            <td><code class="inline">+  -  *  /  %</code></td>
            <td><code class="inline">i32 &times; i32 &rarr; i32</code> (Euclidean <code class="inline">/</code> and <code class="inline">%</code> for cyclic grid indices); promotes to <code class="inline">f32</code> if either operand is float. Constant-folds integer index expressions at compile time.</td>
          </tr>
          <tr>
            <td><strong>Transcendentals / SFU (4)</strong></td>
            <td><code class="inline">sin  cos  exp  sqrt</code></td>
            <td>32-bit float intrinsics (<code class="inline">sinf</code>/<code class="inline">sin</code>; <code class="inline">sqrt</code> clamps tiny negative round-off in <code class="inline">[-1e-6, 0]</code> to <code class="inline">0</code> and traps below <code class="inline">-1e-6</code> on VM &amp; C99); weighted at <code class="inline">4.0</code> dynamic hardware ops in <code class="inline">W<sub>dyn</sub></code> to reflect GPU Special Function Unit throughput.</td>
          </tr>
          <tr>
            <td><strong>Comparison, Logic &amp; MUX (7)</strong></td>
            <td><code class="inline">=  &lt;  &gt;  not  and  or  select</code></td>
            <td><code class="inline">bool t f select</code> is a branchless hardware MUX over scalars or arbitrary nested register tuples (emitting elementwise ternary selects with zero warp divergence).</td>
          </tr>
          <tr>
            <td><strong>Structured Control (2)</strong></td>
            <td><code class="inline">i  branch</code></td>
            <td><code class="inline">i</code> unquotes <code class="inline">[Q]</code>; <code class="inline">bool [T] [F] branch</code> merges matching stack shapes via SSA <code class="inline">phi</code> scalars. Loops are written as a <code class="inline">reduce</code> over <code class="inline">N iota</code>, so every loop has a literal step count.</td>
          </tr>
          <tr>
            <td><strong>Array SOACs (4)</strong></td>
            <td><code class="inline">map  zip  reduce  scan</code></td>
            <td>Top-level <code class="inline">map</code>/<code class="inline">zip</code> becomes the parallel Apple Metal thread grid (<code class="inline">gid</code>) or vectorized C99 loop; <code class="inline">arr init [op] reduce</code> folds an arbitrarily nested scalar/tuple accumulator in registers; <code class="inline">scan</code> is the same fold but returns the accumulator after every step.</td>
          </tr>
          <tr>
            <td><strong>Zero-Copy Array Views (6)</strong></td>
            <td><code class="inline">rotate  shift3d  slice  at  length  iota</code></td>
            <td><code class="inline">rotate</code> (1D cyclic), <code class="inline">shift3d</code> (3D <code class="inline">(nx,ny,nz)</code> cyclic stencil view), and <code class="inline">slice</code> allocate <strong>0 bytes</strong>&mdash;they simply compose index rewrites on lazy pull-arrays! <code class="inline">N iota</code> creates the index array <code class="inline">[0 1 .. N-1]</code> from a literal length, also at zero cost.</td>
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
      Because Laminate forbids named recursion (loops use <code class="inline">map</code>, <code class="inline">zip</code>,
      <code class="inline">reduce</code>, or <code class="inline">scan</code>), the dictionary is a strict directed acyclic graph (DAG).
      Instead of compiling helper words as runtime function calls or heap-boxing tuples and closures, <code class="inline">pkg/lam/compile.go</code>
      evaluates the entire program symbolically:
    </p>

    <div class="diagram-card">
      <div class="viz-title" style="margin-bottom:0.45rem;">Laminate Compilation &amp; Auto-Differentiation Pipeline (<code class="inline">.lam</code> &rarr; <code class="inline">SymVal</code> SROA &rarr; Vectorized C99 &amp; Apple Metal)</div>
      {svg_compiler_arch}
      <div class="diagram-caption">
        <strong>Single Source, Dual Targets:</strong> The exact same <code class="inline">.lam</code> specification lowers to
        single-core vectorized C99 (<code class="inline">clang -O3</code>, used for dual-backend <code class="inline">./lam check -backend both</code> IEEE parity verification and CPU baselines)
        and standalone Apple Metal compute shaders (<code class="inline">.metal</code> + Objective-C Metal runners).
      </div>
    </div>

    <div class="phase-grid">
      <div class="phase-card">
        <div class="step-tag">Mechanism 1 &middot; SymVal SROA Unboxing</div>
        <h4>10- or 20-Field Tuples &rarr; Flat Scalar Registers</h4>
        <p>
          A nested tuple like <code class="inline">(alpha, ((u, v, w), (p, nu_t)))</code> exists only as a tree of
          <code class="inline">SymVal</code> nodes in the Go compiler. Reading from an immutable input buffer creates lazy
          indexing expressions, so pulling 1 field from a 20-float neighbor cell via <code class="inline">shift3d</code> emits
          a <strong>single 4-byte memory load</strong>&mdash;never loading the other 19 unused fields!
        </p>
      </div>

      <div class="phase-card">
        <div class="step-tag">Mechanism 2 &middot; Target-Aware Pull-Arrays</div>
        <h4>CPU L1 Hoisting vs. GPU Zero-Spill Streaming</h4>
        <p>
          Every <code class="inline">map</code>/<code class="inline">zip</code> produces a lazy pull-array closure
          <code class="inline">ElemAt(idxExpr)</code>. When a computed array is curried into an outer parallel loop,
          <code class="inline">TargetC</code> materializes it once in CPU L1 cache, whereas <code class="inline">TargetMetal</code>
          keeps arrays <code class="inline">&gt; 64</code> floats lazy so GPU threads stream values in registers with
          <strong>0 bytes of per-thread stack/DRAM spill</strong>.
        </p>
      </div>

      <div class="phase-card">
        <div class="step-tag">Mechanism 3 &middot; ./lam pipeline Layups</div>
        <h4>Device-Resident Multi-Stage Time-Stepping</h4>
        <p>
          Iterative solvers often chain multiple grid passes per time step (e.g. predictor &rarr; 20 Poisson sweeps &rarr; projector).
          <code class="inline">./lam pipeline -schedule "s1:1,s2:20,s3:1"</code> compiles each stage into a shared
          <code class="inline">MTLLibrary</code> and dispatches batched command buffers ping-ponging two device-resident
          <code class="inline">MTLBuffer</code>s with <strong>zero CPU round-trips</strong>.
        </p>
      </div>
    </div>

    <div class="callout">
      <strong><code class="inline">float32</code> Kernel Buffer ABI &amp; Non-Trapping Apple Metal Semantics:</strong>
      <ul style="margin:0.45rem 0 0; padding-left:1.2rem;">
        <li style="margin-bottom:0.35rem;"><strong><code class="inline">float32</code> Buffer Marshaling (<code class="inline">&plusmn;2<sup>24</sup></code> Integer Boundary Precision):</strong> Compiled C99 and Apple Metal entrypoints marshal all flattened input and output buffers (<code class="inline">in_buf</code>, <code class="inline">out_buf</code>) as IEEE-754 <code class="inline">float32</code>. Inside a kernel, <code class="inline">i32</code> arithmetic and loop/stencil index expressions execute in full 32-bit signed integers, but integers crossing kernel buffer boundaries are exact up to <strong><code class="inline">&plusmn;2<sup>24</sup></code> (<code class="inline">&plusmn;16,777,216</code>)</strong>.</li>
        <li><strong>VM/C99 Traps vs. GPU-Safe Metal Clamping:</strong> Because GPU compute shaders cannot abort mid-dispatch, <code class="inline">TargetMetal</code> uses total/clamped fallbacks where the VM and <code class="inline">TargetC</code> trap: integer <code class="inline">/</code> or <code class="inline">%</code> by zero returns <code class="inline">0</code>; float <code class="inline">/ 0.0</code> yields IEEE <code class="inline">&plusmn;Inf</code>/<code class="inline">NaN</code>; <code class="inline">sqrt(x)</code> clamps all <code class="inline">x &lt; 0</code> to <code class="inline">0</code> (whereas VM/C99 clamp only <code class="inline">[-1e-6, 0]</code> and trap below <code class="inline">-1e-6</code>); out-of-bounds <code class="inline">at</code> clamps indices to <code class="inline">[0, len - 1]</code>.</li>
      </ul>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 4: ALGEBRAIC SOURCE-TO-SOURCE REVERSE-MODE AD                 -->
  <!-- ===================================================================== -->
  <section id="reverse-ad">
    <h2>4. Algebraic Source-to-Source Reverse-Mode AD (<code class="inline">./lam grad</code>)</h2>
    <p>
      In imperative languages (C++, Swift, Python, Fortran), reverse-mode automatic differentiation requires building a dynamic
      execution tape or complex SSA-graph mutation pass to track variable aliasing and control flow. Across Laminate&rsquo;s
      <strong>differentiable subset</strong>, every program is an explicit sequence of point-free morphisms
      <code class="inline">f g h</code>, so reverse-mode differentiation acts as a word-by-word algebraic involution:
    </p>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Primal Expression</th>
            <th>Reverse-Mode Adjoint (<code class="inline">&dagger;</code>)</th>
            <th>Intuition</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code class="inline">f g</code> (composition)</td>
            <td><code class="inline">g&dagger; f&dagger;</code></td>
            <td>Chain rule reverses execution order</td>
          </tr>
          <tr>
            <td><code class="inline">^</code> (duplicate: <code class="inline">x -- x x</code>)</td>
            <td><code class="inline">+</code> (<code class="inline">dx1 dx2 -- dx1+dx2</code>)</td>
            <td>Fanning a value out to two uses sums its incoming gradients</td>
          </tr>
          <tr>
            <td><code class="inline">+</code> (add: <code class="inline">a b -- a+b</code>)</td>
            <td><code class="inline">^</code> (<code class="inline">dz -- dz dz</code>)</td>
            <td>Gradient of a sum fans out equally to both inputs</td>
          </tr>
          <tr>
            <td><code class="inline">_</code> (drop) / literal <code class="inline">c</code></td>
            <td>push <code class="inline">0.0</code> / <code class="inline">_</code> (drop cotangent)</td>
            <td>Unused inputs get zero gradient; constants absorb cotangents</td>
          </tr>
          <tr>
            <td><code class="inline">~</code> (swap) &middot; <code class="inline">,</code> (pair) &middot; <code class="inline">.</code> (unpair)</td>
            <td><code class="inline">~</code> &middot; <code class="inline">.</code> &middot; <code class="inline">,</code></td>
            <td>Swap is self-dual; tuple packing and unpacking are exact duals</td>
          </tr>
          <tr>
            <td><code class="inline">[Q] &#92;</code> (dip) &middot; <code class="inline">shift3d(d)</code></td>
            <td><code class="inline">[Q&dagger;] &#92;</code> &middot; <code class="inline">shift3d(&minus;d)</code></td>
            <td>Dipping differentiates underneath; 3D stencil shift reverses direction!</td>
          </tr>
          <tr>
            <td>Nonlinear ops (<code class="inline">* / sin cos exp sqrt select</code>)</td>
            <td>Stash minimal primal onto unboxed <code class="inline">,</code> tape &rarr; pop in <code class="inline">bwd</code></td>
            <td>Register-resident tuple tape&mdash;zero heap allocation, zero global atomics</td>
          </tr>
        </tbody>
      </table>
    </div>

    <p>
      Because <code class="inline">./lam grad</code> (<code class="inline">pkg/lam/grad.go</code>) emits <strong>pure
      <code class="inline">.lam</code> code</strong>, the generated VJP feeds straight back into the <code class="inline">SymVal</code>
      SROA compiler&mdash;eliminating every single tape-packing and routing sigil at compile time:
    </p>

    <div class="code-compare">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">1. Primal .lam &rarr; Auto-Synthesized VJP (./lam grad -word cis)</span>
          <span class="meta-tag emerald">0 hand-written derivative lines &middot; Pure .lam output</span>
        </div>
        <pre class="code-body">{hl_lam(CIS_AD_LAM_EX)}</pre>
      </div>
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">2. Compiled Apple Metal Kernel (./lam compile -entry grad_cis)</span>
          <span class="meta-tag emerald">All tape &amp; routing sigils vanish &rarr; flat SSA chain rule</span>
        </div>
        <pre class="code-body">{hl_c_like(CIS_AD_METAL_EX, metal_kw, metal_fn)}</pre>
      </div>
    </div>

    <h3 id="grad-support">Every program is differentiable</h3>
    <p>
      <code class="inline">./lam grad</code> has no rejected primitives: the language contains no construct that reverse-mode AD cannot handle.
      The same table is printed by <code class="inline">./lam primitives</code> (the <code class="inline">GRAD</code> column) and <code class="inline">./lam grad -h</code>,
      and a unit test checks it against the implementation.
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
            <td><code class="inline">^</code> <code class="inline">_</code> <code class="inline">~</code> <code class="inline">&#92;</code> <code class="inline">,</code> <code class="inline">.</code> <code class="inline">&apos;</code> <code class="inline">i</code> &middot; <code class="inline">+</code> <code class="inline">-</code> <code class="inline">*</code> <code class="inline">/</code> &middot; <code class="inline">sin</code> <code class="inline">cos</code> <code class="inline">exp</code> <code class="inline">sqrt</code> &middot; <code class="inline">select</code> <code class="inline">branch</code> &middot;
                <code class="inline">map</code> <code class="inline">zip</code> <code class="inline">reduce</code> <code class="inline">scan</code> &middot; <code class="inline">rotate</code> <code class="inline">shift3d</code> <code class="inline">slice</code> <code class="inline">at</code></td>
            <td>Cotangents flow through. <code class="inline">select</code> and <code class="inline">branch</code> send the gradient to the chosen arm only.
                <code class="inline">sqrt</code> uses gradient 0 where the square root is 0. The adjoint of <code class="inline">slice</code> is zero-padding and the
                adjoint of <code class="inline">at</code> is a one-hot array.</td>
          </tr>
          <tr>
            <td><strong>Zero gradient</strong></td>
            <td><code class="inline">%</code> <code class="inline">=</code> <code class="inline">&lt;</code> <code class="inline">&gt;</code> <code class="inline">not</code> <code class="inline">and</code> <code class="inline">or</code> <code class="inline">length</code> <code class="inline">iota</code> (and integer <code class="inline">/</code>)</td>
            <td>The result is an integer or a bool, so it carries no gradient. Use these freely for masks, indices and conditions.</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p>How <code class="inline">reduce</code> is differentiated depends on the fold, but every fold is accepted:</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Fold</th>
            <th>Example</th>
            <th>Backward pass</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>Sum-like: <em>acc&prime; = acc + f(elem)</em></td>
            <td><code class="inline">0.0 [ ^ * + ] reduce</code></td>
            <td>Parallel; nothing is saved per step.</td>
          </tr>
          <tr>
            <td>Max/min-like: each step keeps <em>acc</em> or replaces it with a value computed from <em>elem</em></td>
            <td><code class="inline">-1e30 [ , ^ . &gt; ~ . select ] reduce</code></td>
            <td>Parallel; the gradient goes to the one element that was selected (on a tie, the one the fold itself picked).</td>
          </tr>
          <tr>
            <td>Anything else</td>
            <td><code class="inline">1.0 [ * ] reduce</code><br><code class="inline">0.0 [ ~ 0.9 * + ] reduce</code></td>
            <td>The accumulator after every step is saved with <code class="inline">scan</code>, and the steps are replayed in reverse by a second
                <code class="inline">scan</code>. Sequential, and stores <em>N</em> accumulators.</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p>
      <strong>Loops are folds.</strong> There is no <code class="inline">while</code>: a loop of <em>N</em> steps is a <code class="inline">reduce</code> over
      <code class="inline">N iota</code>, for example <code class="inline">state 12 iota ~ [ _ step ] reduce</code>, with early exit expressed as a done-flag in the state
      and a <code class="inline">branch</code> that skips the body. Because the step count is a literal, the saved state has a fixed size and the loop
      differentiates like any other fold. The clipped-polygon area root solver (<code class="inline">examples/geometry/geometry.lam</code>, a 12-step Pegasus root finder) is differentiated
      this way, and its gradient is checked against finite differences.
    </p>
    <p>
      What &ldquo;every program&rdquo; does not mean: functions with kinks (<code class="inline">select</code>, comparisons, max/min) get a one-sided
      gradient at the kink, and the gradient of an iterative solver is the gradient of its <em>N</em>-step approximation.
      Shapes stay static as everywhere else in Laminate, so <code class="inline">slice</code> bounds and the <code class="inline">iota</code> length must be integer literals.
    </p>
    <div class="callout">
      Passing <code class="inline">-write</code> appends synthesized words to the end of the corpus file
      without reformatting existing definitions or comments.
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 5: AGENT CO-DESIGN & HARDWARE-ALIGNED W_DYN                   -->
  <!-- ===================================================================== -->
  <section id="agent-wdyn">
    <h2>5. Agent-Native Co-Design &amp; the Two-Tier <code class="inline">L<sub>static</sub> + W<sub>dyn</sub></code> Cost Ledger</h2>
    <p>
      Why build a language specifically for human + LLM agent co-design? When an agent writes raw CUDA or Metal C++, feedback is
      slow and brittle: compile errors are noisy, off-by-one pointer bugs fail silently, and measuring performance requires spinning
      up full-scale GPU benchmarks (which encourages overfitting to host-machine cache quirks). Laminate replaces guesswork with a
      <strong>millisecond deterministic verification and cost-accounting loop</strong>:
    </p>

    <div class="diagram-card">
      <div class="viz-title" style="margin-bottom:0.45rem;">Agent + Deterministic <code class="inline">./lam</code> Co-Design Loop</div>
      {svg_agent_workflow}
      <div class="diagram-caption">
        <strong>Two-Tier Cost Accounting (<code class="inline">./lam stats -problems</code>):</strong>
        Static cost <code class="inline">L<sub>static</sub> = L<sub>compute</sub> + L<sub>plumbing</sub></code> prices routing sigils
        at <code class="inline">0.05</code> (near-free, since they emit 0 SSA ops) while rewarding clean helper plies. Dynamic cost
        <code class="inline">W<sub>dyn</sub></code> counts exact VM-executed hardware operations per primary element
        (<code class="inline">ALU = 1.0</code>, <code class="inline">at = 1.5</code>,
        <code class="inline">SFU [/ % sqrt exp sin cos] = 4.0</code>)&mdash;instantly
        rewarding loop-invariant hoisting, polynomial basis changes, and division-free algebraic laws.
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
            <td><strong>1. Multi-Backend DAG, Shape &amp; Parity Gate</strong></td>
            <td><code class="inline">./lam check -all -backend both|all</code></td>
            <td>Verifies acyclic dictionary DAG, enforces <code class="inline">[plumb]</code>/<code class="inline">[comp]</code> naming, type-checks static C99 &amp; Metal GPU tensor shapes, runs VM + compiled <code class="inline">clang -O3</code> C99 (<code class="inline">both</code>), and with <code class="inline">-backend all</code> executes live Apple Metal shaders (<code class="inline">fastMathEnabled = NO</code>) and cross-checks all three backends.</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>2. Static + Dynamic Op Profile</strong></td>
            <td><code class="inline">./lam stats -problems</code></td>
            <td>Reports per-word <code class="inline">[plumb]</code>/<code class="inline">[comp]</code> usage and exact per-entrypoint <code class="inline">W<sub>dyn</sub></code> (weighted ALU + SFU ops per output element) on tiny unit-test inputs&mdash;zero GPU timer noise.</td>
          </tr>
          <tr>
            <td><strong>3. Source-to-Source Reverse AD</strong></td>
            <td><code class="inline">./lam grad -word ... [-write]</code></td>
            <td>Defunctionalizes higher-order quotations on the differentiable subset and non-destructively appends reverse-mode <code class="inline">_vjp</code> (or <code class="inline">_fwd</code>/<code class="inline">_bwd</code>) words to the <code class="inline">.lam</code> corpus.</td>
          </tr>
          <tr>
            <td><strong>4. Native C99 &amp; Metal Emission</strong></td>
            <td><code class="inline">./lam compile</code> / <code class="inline">pipeline</code></td>
            <td>Specializes array dimensions (<code class="inline">-resize-arrays N</code>) and emits zero-allocation C99 (<code class="inline">bench_c</code>, <code class="inline">pipe_c</code>) and Apple Metal (<code class="inline">kernel.metal</code>, <code class="inline">bench_metal</code>, <code class="inline">pipe_metal</code>) executables.</td>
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
      To see the entire language and <code class="inline">W<sub>dyn</sub></code> pipeline in miniature (no CFD background required),
      consider three 2D geometric/phasor kernels:
      <strong><code class="inline">@w1_heel_pts</code></strong> rotates a batch of 2D points <code class="inline">(y, z)</code> by
      angle <code class="inline">&phi;</code>;
      <strong><code class="inline">@w2_wave_energy</code></strong> rotates complex pairs <code class="inline">(re, im)</code> by
      per-element angles <code class="inline">&theta;<sub>m</sub></code> and computes squared vector sum
      <code class="inline">(&Sigma; re&prime;)&sup2; + (&Sigma; im&prime;)&sup2;</code>; and
      <strong><code class="inline">@w3_wake_field</code></strong> evaluates a 2D cosine/sine wave superposition at every point
      <code class="inline">(x, y)</code>.
    </p>

    <div class="tab-bar" data-tab-group="worked">
      <button class="tab-btn active" onclick="switchTab('worked', 's1', this)">1. Naive Draft &amp; W_dyn Diagnosis</button>
      <button class="tab-btn" onclick="switchTab('worked', 's2', this)">2. Hoisted &amp; Factored Plies (1.8&times; Faster)</button>
      <button class="tab-btn" onclick="switchTab('worked', 's3', this)">3. Emitted Apple Metal Shaders (0 Tuple Ops)</button>
    </div>

    <div class="tab-panel active" data-tab-panel="worked:s1">
      <div class="code-compare">
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">draft.lam (Three Kernels Written Independently)</span>
            <span class="meta-tag amber">Recomputes cos/sin per point &amp; traverses array twice</span>
          </div>
          <pre class="code-body">{hl_lam(worked_draft_lam)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Deterministic CLI &middot; ./lam check &amp; ./lam stats -problems</span>
            <span class="meta-tag amber">W_dyn immediately exposes 8.0 wasted SFU ops/vertex</span>
          </div>
          <pre class="code-body">{hl_cli(worked_draft_cli)}</pre>
        </div>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="worked:s2">
      <div class="code-compare">
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">corpus.lam (Shared Complex Phasor Plies + Hoisted cis)</span>
            <span class="meta-tag emerald">4 reusable plies &middot; -22.5% L_static &middot; -42.9% @w1 W_dyn</span>
          </div>
          <pre class="code-body">{hl_lam(worked_opt_lam)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Deterministic CLI &middot; Lower W_dyn &rarr; 1.87&times; C99 / 1.77&times; Metal</span>
            <span class="meta-tag emerald">0 intermediate buffers &middot; 2.46 ms Metal GPU</span>
          </div>
          <pre class="code-body">{hl_cli(worked_opt_cli)}</pre>
        </div>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="worked:s3">
      <div class="code-compare">
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Compiled Metal &middot; @w1_heel_pts (`cis [ c_mul ] &apos; map`)</span>
            <span class="meta-tag emerald">9 flat SSA registers &middot; Hoisted cos/sin &middot; 0 tuple ops</span>
          </div>
          <pre class="code-body">{hl_c_like(worked_metal_w1, metal_kw, metal_fn)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Compiled Metal &middot; @w3_wake_field (Fused Pull-Array Reduce)</span>
            <span class="meta-tag emerald">Single scalar acc_2 register &middot; Unused Im(c_mul) eliminated</span>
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
    <h2>7. CLI Quickstart &amp; Real-World 3D Physics Stress-Tests</h2>
    <div class="code-pane" style="margin-bottom: 1.5rem;">
      <div class="code-head">
        <span class="lang-tag">Building &amp; Running the ./lam Compiler Toolchain Locally</span>
        <span class="meta-tag">Go 1.23+ &middot; clang (C99) &middot; macOS Metal</span>
      </div>
      <pre class="code-body">{hl_cli(QUICKSTART_CLI)}</pre>
    </div>

    <div class="doc-bridge">
      <div>
        <div class="eyebrow" style="margin-bottom:0.55rem;">Continue to Part II &middot; Real 3D GPU Physics &amp; Benchmarks</div>
        <h3>How Far Do Compact Point-Free Laminate Corpora Scale on 3D Physics?</h3>
        <p>
          In <strong>Part II</strong>, we push this 35-primitive compiler across six 3D physics corpora
          (<code style="color:#7dd3fc;">876&ndash;2,501</code> tokens / <code style="color:#7dd3fc;">36&ndash;89</code> non-blank lines for primal solvers)&mdash;starting
          with a <strong>plain-English layman&rsquo;s guide to CFD</strong> and a transparent scorecard of <strong>wall-clock speed</strong>
          (<code style="color:#6ee7b7;">8.4&times;&ndash;25.2&times;</code> faster than external <code style="color:#7dd3fc;">Chine</code> Swift+MLX,
          <code style="color:#6ee7b7;">10.1 ms</code> single-pass GPU reverse AD vs. <code style="color:#7dd3fc;">1,024</code>-pass CPU forward AD, and
          <code style="color:#fcd34d;">45%&ndash;84%</code> of M1 DRAM bandwidth across <code style="color:#fcd34d;">0.22M&ndash;1.11M</code>-cell grids)
          and <strong>physical accuracy &amp; trade-offs</strong> (<code style="color:#6ee7b7;">0.64</code>-cell VOF interfaces, Martin &amp; Moyce surge
          kinematics, and MARIN <code style="color:#7dd3fc;">H2</code>/<code style="color:#7dd3fc;">H4</code>/<code style="color:#7dd3fc;">P1</code> sensor comparisons).
        </p>
      </div>
      <a class="cta-btn" href="https://github.com/electricshipwrights/laminate-physics">Explore Part II: 3D CFD Experiments &rarr;</a>
    </div>
  </section>

</main>

<footer>
  <div class="container">
    <strong>Laminate</strong> (<code class="inline">.lam</code>) &mdash; Part I: Language, Symbolic Pull-Array Compiler &amp; Reverse-Mode AD &middot;
    <a href="https://github.com/electricshipwrights/laminate-physics" style="color:var(--accent); font-weight:600; text-decoration:none;">Read Part II: 3D CFD &amp; Hydrodynamics Experiments &rarr;</a>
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
