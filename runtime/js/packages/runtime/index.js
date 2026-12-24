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
}

export class LamBuffer {
  constructor(transport, info) {
    this._transport = transport;
    this.id = info.id;
    this.dtype = info.dtype;
    this.elemBytes = info.elemBytes;
    this.length = info.length;
    this.byteLength = info.byteLength;
    this._disposed = false;
    if (bufferRegistry) {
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

export class LamRuntime {
  constructor(transport = new WKWebViewTransport()) {
    this.transport = transport;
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
      async call(inputs = {}, opts = {}) {
        return await runtime.transport.rpc("kernel.call", {
          bundle,
          kernel: name,
          backend: opts.backend ?? "metal",
          dims: opts.dims ?? {},
          inputs: encodeInputs(inputs),
          outBuffers: encodeOutBuffers(opts.out),
          ...(opts.jobId ? { jobId: opts.jobId } : {}),
        });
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
          outputs: res.outputs,
          tape: new LamTape(runtime.transport, res.tapeId),
          gpuMs: res.gpuMs,
          faultBits: res.faultBits,
        };
      },
      async bwd(tape, cotangents = {}, opts = {}) {
        const tapeId = tape instanceof LamTape ? tape.id : tape;
        return await runtime.transport.rpc("kernel.bwd", {
          tapeId,
          cotangents: encodeInputs(cotangents),
          outBuffers: encodeOutBuffers(opts.out),
        });
      },
      async grad(inputs = {}, cotangents = {}, opts = {}) {
        const fwdRes = await this.fwd(inputs, {});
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
        return idx;
      },
    };
    fn(recorder);
    return await this.transport.rpc("kernel.batch", {
      ops,
      backend: opts.backend ?? "metal",
      ...(opts.jobId ? { jobId: opts.jobId } : {}),
    });
  }
}

export const lam = new LamRuntime();
