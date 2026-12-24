// @laminate/runtime — Portable JS/TS client SDK for Laminate host runtimes.

const bufferRegistry = typeof FinalizationRegistry !== "undefined"
  ? new FinalizationRegistry(({ transport, id }) => {
      transport.rpc("buffer.dispose", { id }).catch(() => {});
    })
  : null;

const tapeRegistry = typeof FinalizationRegistry !== "undefined"
  ? new FinalizationRegistry(({ transport, id }) => {
      transport.rpc("tape.dispose", { tapeId: id }).catch(() => {});
    })
  : null;

export class WKWebViewTransport {
  constructor(token) {
    this._token = token ?? (typeof window !== "undefined" ? window.__LAM_HOST_TOKEN__ : "") ?? "";
  }

  async rpc(method, params = {}) {
    const handler = typeof window !== "undefined" ? window.webkit?.messageHandlers?.lam : null;
    if (!handler) {
      throw new Error("WKWebViewTransport unavailable: window.webkit.messageHandlers.lam not found");
    }
    return await handler.postMessage({ method, params });
  }

  async readBuffer(id, offset = 0, length) {
    const qs = length !== undefined ? `?offset=${offset}&len=${length}` : `?offset=${offset}`;
    const resp = await fetch(`lam-data://buf/${encodeURIComponent(id)}${qs}`, {
      method: "GET",
      headers: { "X-Lam-Token": this._token },
    });
    if (!resp.ok) {
      throw new Error(`lam-data GET failed (${resp.status}): ${await resp.text()}`);
    }
    return await resp.arrayBuffer();
  }

  async writeBuffer(id, data, offset = 0) {
    const body = ArrayBuffer.isView(data)
      ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
      : new Uint8Array(data);
    const resp = await fetch(`lam-data://buf/${encodeURIComponent(id)}?offset=${offset}`, {
      method: "PUT",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Lam-Token": this._token,
      },
      body,
    });
    if (!resp.ok) {
      throw new Error(`lam-data PUT failed (${resp.status}): ${await resp.text()}`);
    }
    return await resp.json();
  }

  async readSnapshot(urlOrToken) {
    const url = (urlOrToken.startsWith("lam-data://") || urlOrToken.startsWith("http://") || urlOrToken.startsWith("https://"))
      ? urlOrToken
      : `lam-data://snapshot/${encodeURIComponent(urlOrToken)}`;
    const resp = await fetch(url, {
      method: "GET",
      headers: { "X-Lam-Token": this._token },
    });
    if (!resp.ok) {
      throw new Error(`snapshot fetch failed (${resp.status}): ${await resp.text()}`);
    }
    return await resp.arrayBuffer();
  }
}

export class LamBuffer {
  constructor(transport, info, owned = true) {
    this._transport = transport;
    this.id = info.id;
    this.dtype = info.dtype;
    this.elemBytes = info.elemBytes;
    this.length = info.length;
    this.byteLength = info.byteLength;
    this._disposed = false;
    this._owned = !!owned;
    if (this._owned && bufferRegistry) {
      bufferRegistry.register(this, { transport, id: info.id }, this);
    }
  }

  get disposed() {
    return this._disposed;
  }

  _checkLive() {
    if (this._disposed) throw new Error(`LamBuffer ${this.id} has been disposed`);
  }

  async read(offsetBytes = 0, lengthBytes) {
    this._checkLive();
    return await this._transport.readBuffer(this.id, offsetBytes, lengthBytes);
  }

  async readFloat32(offsetBytes = 0, lengthBytes) {
    return new Float32Array(await this.read(offsetBytes, lengthBytes));
  }

  async readFloat64(offsetBytes = 0, lengthBytes) {
    return new Float64Array(await this.read(offsetBytes, lengthBytes));
  }

  async readInt32(offsetBytes = 0, lengthBytes) {
    return new Int32Array(await this.read(offsetBytes, lengthBytes));
  }

  async write(data, offsetBytes = 0) {
    this._checkLive();
    const res = await this._transport.writeBuffer(this.id, data, offsetBytes);
    return res.version ?? 0;
  }

  async dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (bufferRegistry) bufferRegistry.unregister(this);
    await this._transport.rpc("buffer.dispose", { id: this.id });
  }
}

export class LamTape {
  constructor(transport, id) {
    this._transport = transport;
    this.id = id;
    this._disposed = false;
    if (tapeRegistry) {
      tapeRegistry.register(this, { transport, id }, this);
    }
  }

  get disposed() {
    return this._disposed;
  }

  async dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (tapeRegistry) tapeRegistry.unregister(this);
    await this._transport.rpc("tape.dispose", { tapeId: this.id });
  }
}

function encodeInputs(obj) {
  const out = {};
  if (!obj) return out;
  for (const [k, v] of Object.entries(obj)) {
    out[k] = v instanceof LamBuffer ? v.id : v;
  }
  return out;
}

function encodeOutBuffers(obj) {
  const out = {};
  if (!obj) return out;
  for (const [k, v] of Object.entries(obj)) {
    if (v instanceof LamBuffer) out[k] = v.id;
    else if (typeof v === "string") out[k] = v;
  }
  return out;
}

function wrapOutputBuffers(transport, dict, bufInfos, callerOut) {
  if (!dict || !bufInfos) return dict ?? {};
  const callerBufById = new Map();
  const callerIds = new Set();
  if (callerOut) {
    for (const v of Object.values(callerOut)) {
      if (v instanceof LamBuffer) {
        callerBufById.set(v.id, v);
        callerIds.add(v.id);
      } else if (typeof v === "string") {
        callerIds.add(v);
      }
    }
  }
  const out = { ...dict };
  for (const [k, info] of Object.entries(bufInfos)) {
    if (info && typeof info.id === "string") {
      if (callerBufById.has(info.id)) {
        // Reuse the caller's exact LamBuffer instance so GC never disposes a pre-allocated buffer
        out[k] = callerBufById.get(info.id);
      } else if (callerIds.has(info.id)) {
        // Caller passed a raw buffer ID string; wrap non-owning so FinalizationRegistry won't dispose it
        out[k] = new LamBuffer(transport, info, false);
      } else {
        out[k] = new LamBuffer(transport, info, true);
      }
    }
  }
  return out;
}

export class LamRuntime {
  constructor(transport = new WKWebViewTransport()) {
    this.transport = transport;
    this._dragging = false;
    this._dragOverscanCssPx = 0;
    this.io = {
      loadBuffer: async (pathOrToken, dtype, opts = {}) => {
        const info = await this.transport.rpc("buffer.loadFile", {
          path: pathOrToken,
          dtype,
          ...(opts.offset !== undefined ? { offset: opts.offset } : {}),
          ...(opts.length !== undefined ? { length: opts.length } : {}),
        });
        return new LamBuffer(this.transport, info);
      },
      openFileDialog: async (opts = {}) => {
        return await this.transport.rpc("host.openFileDialog", opts);
      },
    };
  }

  async info() {
    return await this.transport.rpc("host.info", {});
  }

  async alloc(dtype, length, elemBytes) {
    const info = await this.transport.rpc("buffer.alloc", {
      dtype,
      length,
      ...(elemBytes !== undefined ? { elemBytes } : {}),
    });
    return new LamBuffer(this.transport, info);
  }

  wrapBuffer(info) {
    return new LamBuffer(this.transport, info);
  }

  async cancel(jobId) {
    await this.transport.rpc("job.cancel", { jobId });
  }

  kernel(bundle, name, meta = {}) {
    const runtime = this;
    return {
      bundle,
      name,
      index: meta.index ?? 0,
      hasGrad: !!meta.hasGrad,
      hostSync: !!meta.hostSync,
      render: meta.render ?? null,
      async call(inputs = {}, opts = {}) {
        const res = await runtime.transport.rpc("kernel.call", {
          bundle,
          kernel: name,
          backend: opts.backend ?? "metal",
          dims: opts.dims ?? {},
          inputs: encodeInputs(inputs),
          outBuffers: encodeOutBuffers(opts.out),
          ...(opts.jobId ? { jobId: opts.jobId } : {}),
        });
        return {
          outputs: wrapOutputBuffers(runtime.transport, res.outputs, res.outputBufs, opts.out),
          gpuMs: res.gpuMs,
          faultBits: res.faultBits,
        };
      },
      async fwd(inputs = {}, opts = {}) {
        const res = await runtime.transport.rpc("kernel.fwd", {
          bundle,
          kernel: name,
          dims: opts.dims ?? {},
          inputs: encodeInputs(inputs),
          outBuffers: encodeOutBuffers(opts.out),
        });
        return {
          outputs: wrapOutputBuffers(runtime.transport, res.outputs, res.outputBufs, opts.out),
          tape: new LamTape(runtime.transport, res.tapeId),
          gpuMs: res.gpuMs,
          faultBits: res.faultBits,
        };
      },
      async bwd(tape, cotangents = {}, opts = {}) {
        const tapeId = tape instanceof LamTape ? tape.id : tape;
        const res = await runtime.transport.rpc("kernel.bwd", {
          tapeId,
          cotangents: encodeInputs(cotangents),
          outBuffers: encodeOutBuffers(opts.out),
        });
        return {
          grads: wrapOutputBuffers(runtime.transport, res.grads, res.gradBufs, opts.out),
          gpuMs: res.gpuMs,
          faultBits: res.faultBits,
        };
      },
      async grad(inputs = {}, cotangents = {}, opts = {}) {
        const fwdRes = await this.fwd(inputs, opts.dims ? { dims: opts.dims } : {});
        try {
          const bwdRes = await this.bwd(fwdRes.tape, cotangents, opts);
          return {
            outputs: fwdRes.outputs,
            grads: bwdRes.grads,
            gpuMs: fwdRes.gpuMs + bwdRes.gpuMs,
            faultBits: fwdRes.faultBits | bwdRes.faultBits,
          };
        } finally {
          await fwdRes.tape.dispose();
        }
      },
    };
  }

  async batch(fn, opts = {}) {
    const ops = [];
    const opCallerOuts = [];
    const invalidateViewports = [];
    const recorder = {
      call(kernel, inputs = {}, callOpts = {}) {
        const idx = ops.length;
        ops.push({
          bundle: kernel.bundle,
          kernel: kernel.name,
          backend: callOpts.backend ?? opts.backend ?? "metal",
          dims: callOpts.dims ?? {},
          inputs: encodeInputs(inputs),
          outBuffers: encodeOutBuffers(callOpts.out),
        });
        opCallerOuts.push(callOpts.out);
        return idx;
      },
      invalidateViewport(vp) {
        const id = typeof vp === "string" ? vp : (vp?.id ?? vp?.viewportId);
        if (id) invalidateViewports.push(id);
      },
    };
    fn(recorder);
    const res = await this.transport.rpc("kernel.batch", {
      ops,
      backend: opts.backend ?? "metal",
      ...(invalidateViewports.length ? { invalidateViewports } : {}),
      ...(opts.jobId ? { jobId: opts.jobId } : {}),
    });
    return {
      results: (res.results ?? []).map((item, i) => ({
        outputs: wrapOutputBuffers(this.transport, item.outputs, item.outputBufs, opCallerOuts[i]),
        gpuMs: item.gpuMs,
        faultBits: item.faultBits,
      })),
      gpuMs: res.gpuMs,
      faultBits: res.faultBits,
    };
  }

  async setClearColor(r, g, b, a = 1.0) {
    await this.transport.rpc("host.setClearColor", { r, g, b, a });
  }

  async flushLayout(opts) {
    if (opts && "dragging" in opts) {
      this._dragging = !!opts.dragging;
      this._dragOverscanCssPx = this._dragging ? (opts.overscanCssPx ?? 64) : 0;
    } else if (opts && opts.overscanCssPx !== undefined && this._dragging) {
      this._dragOverscanCssPx = opts.overscanCssPx;
    }
    const overscan = this._dragging ? this._dragOverscanCssPx : 0;
    const rects = [];
    for (const el of activeViewportElements) {
      rects.push(el._measureLayout(overscan));
    }
    if (rects.length > 0) {
      await this.transport.rpc("viewport.setLayout", { rects });
    }
  }
}

// --- <lam-viewport> Custom Element & Handle ---

let nextViewportSeq = 1;
const activeViewportElements = new Set();

export class LamViewportHandle {
  constructor(runtime, id) {
    this._runtime = runtime;
    this.id = id;
  }

  async setParams(params, opts = {}) {
    await this._runtime.transport.rpc("viewport.update", {
      id: this.id,
      params,
      ...(opts.interactive !== undefined ? { interactive: !!opts.interactive } : {}),
    });
  }

  async setBuffers(buffers) {
    await this._runtime.transport.rpc("viewport.update", {
      id: this.id,
      buffers: encodeOutBuffers(buffers),
    });
  }

  async setInteractive(interactive) {
    await this._runtime.transport.rpc("viewport.update", {
      id: this.id,
      interactive: !!interactive,
    });
  }

  async invalidate() {
    await this._runtime.transport.rpc("viewport.invalidate", { id: this.id });
  }

  async snapshot(opts = {}) {
    const res = await this._runtime.transport.rpc("viewport.snapshot", {
      id: this.id,
      ...(opts.width !== undefined ? { width: opts.width } : {}),
      ...(opts.height !== undefined ? { height: opts.height } : {}),
      ...(opts.ssaa !== undefined ? { ssaa: opts.ssaa } : {}),
      ...(opts.format !== undefined ? { format: opts.format } : {}),
    });
    const transport = this._runtime.transport;
    return {
      ...res,
      async readBytes() {
        return await transport.readSnapshot(res.url ?? res.token);
      },
    };
  }

  async unbind() {
    await this._runtime.transport.rpc("viewport.dispose", { id: this.id });
  }
}

const BaseHTMLElement = typeof HTMLElement !== "undefined" ? HTMLElement : class {};

export class LamViewportElement extends BaseHTMLElement {
  constructor() {
    super();
    this.viewportId = `vp_${nextViewportSeq++}`;
    this._runtime = lam;
    this._isIntersecting = true;
    this._ro = null;
    this._io = null;
  }

  connectedCallback() {
    if (this.style && !this.style.display) this.style.display = "block";
    if (this.style) this.style.background = "transparent";
    activeViewportElements.add(this);
    this._runtime.transport.rpc("viewport.create", { id: this.viewportId }).catch(() => {});

    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver(() => {
        this._runtime.flushLayout().catch(() => {});
      });
      this._ro.observe(this);
    }
    if (typeof IntersectionObserver !== "undefined") {
      this._io = new IntersectionObserver((entries) => {
        for (const e of entries) {
          this._isIntersecting = e.isIntersecting;
        }
        this._runtime.flushLayout().catch(() => {});
      });
      this._io.observe(this);
    }
    this._runtime.flushLayout().catch(() => {});
  }

  disconnectedCallback() {
    activeViewportElements.delete(this);
    if (this._ro) { this._ro.disconnect(); this._ro = null; }
    if (this._io) { this._io.disconnect(); this._io = null; }
    this._runtime.transport.rpc("viewport.dispose", { id: this.viewportId }).catch(() => {});
  }

  _measureLayout(overscan = 0) {
    const r = this.getBoundingClientRect();
    const cs = typeof getComputedStyle !== "undefined" ? getComputedStyle(this) : null;
    const cornerRadius = cs ? (parseFloat(cs.borderTopLeftRadius) || 0) : 0;
    const visible = this._isIntersecting && r.width >= 1 && r.height >= 1 && (!cs || (cs.display !== "none" && cs.visibility !== "hidden"));
    // Intersect with any overflow:hidden/clip ancestors for exact scissor clipping
    let cx0 = r.left - overscan;
    let cy0 = r.top - overscan;
    let cx1 = r.right + overscan;
    let cy1 = r.bottom + overscan;
    let p = this.parentElement;
    while (p && typeof getComputedStyle !== "undefined") {
      const pcs = getComputedStyle(p);
      const clipX = pcs.overflowX && pcs.overflowX !== "visible";
      const clipY = pcs.overflowY && pcs.overflowY !== "visible";
      if (clipX || clipY) {
        const pr = p.getBoundingClientRect();
        if (clipX) {
          cx0 = Math.max(cx0, pr.left);
          cx1 = Math.min(cx1, pr.right);
        }
        if (clipY) {
          cy0 = Math.max(cy0, pr.top);
          cy1 = Math.min(cy1, pr.bottom);
        }
      }
      p = p.parentElement;
    }
    return {
      id: this.viewportId,
      x: r.left,
      y: r.top,
      w: r.width,
      h: r.height,
      dpr: typeof window !== "undefined" ? (window.devicePixelRatio || 2) : 2,
      clip: { x: cx0, y: cy0, w: Math.max(0, cx1 - cx0), h: Math.max(0, cy1 - cy0) },
      cornerRadius,
      overscan,
      visible,
    };
  }

  async bind(kernel, opts = {}) {
    await this._runtime.transport.rpc("viewport.bind", {
      id: this.viewportId,
      bundle: kernel.bundle,
      kernel: kernel.name,
      buffers: encodeOutBuffers(opts.buffers),
      params: opts.params ?? {},
      dims: opts.dims ?? {},
      ...(opts.quality ? { quality: opts.quality } : {}),
      ...(opts.render ? { render: opts.render } : {}),
    });
    await this._runtime.flushLayout();
    return new LamViewportHandle(this._runtime, this.viewportId);
  }

  async invalidate() {
    await this._runtime.transport.rpc("viewport.invalidate", { id: this.viewportId });
  }

  async snapshot(opts = {}) {
    return await new LamViewportHandle(this._runtime, this.viewportId).snapshot(opts);
  }
}

export function registerViewportElement(tagName = "lam-viewport") {
  if (typeof customElements !== "undefined" && !customElements.get(tagName)) {
    customElements.define(tagName, LamViewportElement);
  }
}

export const lam = new LamRuntime();
registerViewportElement();
