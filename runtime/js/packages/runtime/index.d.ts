export type LamDType = "f32" | "f64" | "i32" | "u32" | "u8" | "bool" | "vec3f32" | "vec4f32" | "vec3f64" | string;
export type LamBackend = "metal" | "c";

export interface LamTransport {
  rpc<T = unknown>(method: string, params?: Record<string, unknown>): Promise<T>;
  readBuffer(id: string, offset?: number, length?: number): Promise<ArrayBuffer>;
  writeBuffer(id: string, data: ArrayBufferView | ArrayBuffer, offset?: number): Promise<{ version: number }>;
  readSnapshot(urlOrToken: string): Promise<ArrayBuffer>;
}

export interface LamBufferInfo {
  id: string;
  dtype: string;
  elemBytes: number;
  length: number;
  byteLength: number;
  version: number;
}

export class LamBuffer<T = number> {
  readonly id: string;
  readonly dtype: string;
  readonly elemBytes: number;
  readonly length: number;
  readonly byteLength: number;
  readonly __phantom?: T;
  get disposed(): boolean;
  read(offsetBytes?: number, lengthBytes?: number): Promise<ArrayBuffer>;
  readFloat32(offsetBytes?: number, lengthBytes?: number): Promise<Float32Array>;
  readFloat64(offsetBytes?: number, lengthBytes?: number): Promise<Float64Array>;
  readInt32(offsetBytes?: number, lengthBytes?: number): Promise<Int32Array>;
  write(data: ArrayBufferView | ArrayBuffer, offsetBytes?: number): Promise<number>;
  dispose(): Promise<void>;
}

export class LamTape {
  readonly id: string;
  get disposed(): boolean;
  dispose(): Promise<void>;
}

export interface LamCallOptions<OutBufs = Record<string, LamBuffer<any> | undefined>> {
  backend?: LamBackend;
  dims?: Record<string, number>;
  out?: OutBufs;
  jobId?: string;
}

export interface LamRenderMeta {
  format: "rgb32f" | "rgba32f";
  widthPath: string;
  heightPath: string;
  pixelDim: string;
  jitterXPath?: string;
  jitterYPath?: string;
  outputLinearPath?: string;
  toneMap?: { curve: string; exposure?: number };
}

export interface LamKernelResult<Out> {
  outputs: Out;
  gpuMs: number;
  faultBits: number;
}

export interface LamKernelRef<In = Record<string, any>, Out = Record<string, any>, OutBufs = Record<string, any>> {
  readonly bundle: string;
  readonly name: string;
  readonly index: number;
  readonly hasGrad: boolean;
  readonly hostSync: boolean;
  readonly render?: LamRenderMeta | null;
  call(inputs: In, opts?: LamCallOptions<OutBufs>): Promise<LamKernelResult<Out>>;
  fwd(inputs: In, opts?: LamCallOptions<OutBufs>): Promise<{ outputs: Out; tape: LamTape; gpuMs: number; faultBits: number }>;
  bwd(tape: LamTape, cotangents: Record<string, any>, opts?: LamCallOptions): Promise<{ grads: Record<string, any>; gpuMs: number; faultBits: number }>;
  grad(inputs: In, cotangents: Record<string, any>, opts?: LamCallOptions): Promise<{ outputs: Out; grads: Record<string, any>; gpuMs: number; faultBits: number }>;
}

export interface LamViewportQuality {
  interactiveScale?: number;
  minInteractiveScale?: number;
  maxInteractiveScale?: number;
  idleSamples?: number;
  budgetMs?: number;
  adaptiveScale?: boolean;
}

export interface LamViewportRenderOverride {
  format?: "rgb32f" | "rgba32f";
  widthPath: string;
  heightPath: string;
  pixelDim: string;
  jitterXPath?: string;
  jitterYPath?: string;
  outputLinearPath?: string;
  fovPath?: string;
  toneMapCurve?: "none" | "aces-narkowicz";
  toneMapExposure?: number;
}

export interface LamViewportBindOptions {
  buffers?: Record<string, LamBuffer<any> | string>;
  params?: Record<string, any>;
  dims?: Record<string, number>;
  quality?: LamViewportQuality;
  render?: LamViewportRenderOverride;
}

export interface LamSnapshotOptions {
  width?: number;
  height?: number;
  ssaa?: number;
  format?: "png" | "rgba8";
}

export interface LamSnapshotResult {
  token: string;
  url: string;
  width: number;
  height: number;
  byteLength: number;
  readBytes(): Promise<ArrayBuffer>;
}

export class LamViewportHandle {
  readonly id: string;
  setParams(params: Record<string, any>, opts?: { interactive?: boolean }): Promise<void>;
  setBuffers(buffers: Record<string, LamBuffer<any> | string>): Promise<void>;
  setInteractive(interactive: boolean): Promise<void>;
  invalidate(): Promise<void>;
  snapshot(opts?: LamSnapshotOptions): Promise<LamSnapshotResult>;
  unbind(): Promise<void>;
}

export class LamViewportElement extends HTMLElement {
  readonly viewportId: string;
  bind(kernel: LamKernelRef<any, any, any>, opts: LamViewportBindOptions): Promise<LamViewportHandle>;
  invalidate(): Promise<void>;
  snapshot(opts?: LamSnapshotOptions): Promise<LamSnapshotResult>;
}

export function registerViewportElement(tagName?: string): void;

export interface LamBatchRecorder {
  call<In, Out, OutBufs>(
    kernel: LamKernelRef<In, Out, OutBufs>,
    inputs: In,
    opts?: LamCallOptions<OutBufs>
  ): number;
  invalidateViewport(viewport: LamViewportHandle | LamViewportElement | string): void;
}

export interface LamBatchResult {
  results: LamKernelResult<Record<string, any>>[];
  gpuMs: number;
  faultBits: number;
}

export class WKWebViewTransport implements LamTransport {
  constructor(token?: string);
  rpc<T = unknown>(method: string, params?: Record<string, unknown>): Promise<T>;
  readBuffer(id: string, offset?: number, length?: number): Promise<ArrayBuffer>;
  writeBuffer(id: string, data: ArrayBufferView | ArrayBuffer, offset?: number): Promise<{ version: number }>;
  readSnapshot(urlOrToken: string): Promise<ArrayBuffer>;
}

export class LamRuntime {
  readonly transport: LamTransport;
  readonly io: {
    loadBuffer<T = number>(pathOrToken: string, dtype: LamDType, opts?: { offset?: number; length?: number }): Promise<LamBuffer<T>>;
    openFileDialog(opts?: { multiple?: boolean; directories?: boolean }): Promise<{ cancelled: boolean; files: { token: string; name: string }[] }>;
  };
  constructor(transport?: LamTransport);
  info(): Promise<{ gpuName: string; allowedOrigin: string; bundles: Record<string, any> }>;
  alloc<T = number>(dtype: LamDType, length: number, elemBytes?: number): Promise<LamBuffer<T>>;
  wrapBuffer<T = number>(info: LamBufferInfo): LamBuffer<T>;
  cancel(jobId: string): Promise<void>;
  setClearColor(r: number, g: number, b: number, a?: number): Promise<void>;
  flushLayout(opts?: { dragging?: boolean; overscanCssPx?: number }): Promise<void>;
  kernel<In = any, Out = any, OutBufs = any>(
    bundle: string,
    name: string,
    meta?: { index?: number; hasGrad?: boolean; hostSync?: boolean; render?: LamRenderMeta | null }
  ): LamKernelRef<In, Out, OutBufs>;
  batch(fn: (b: LamBatchRecorder) => void, opts?: { backend?: LamBackend; jobId?: string }): Promise<LamBatchResult>;
}

export const lam: LamRuntime;
