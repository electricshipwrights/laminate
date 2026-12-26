import Foundation
import LamCore
import Metal

/// Configuration for a single native GPU-buffer optimization step.
public struct StageOptimizerStepConfig: Sendable {
    public let id: String
    public let method: String          // "adam" | "sgd"
    public let paramBufferID: String
    public let gradBufferID: String
    public let lr: Double
    public let beta1: Double
    public let beta2: Double
    public let eps: Double
    public let weightDecay: Double
    public let maximize: Bool
    public let gradClip: Double?
    public let minVal: Double?
    public let maxVal: Double?
    public let minBufferID: String?
    public let maxBufferID: String?
    public let reset: Bool

    public init(
        id: String,
        method: String = "adam",
        paramBufferID: String,
        gradBufferID: String,
        lr: Double = 1e-2,
        beta1: Double = 0.9,
        beta2: Double = 0.999,
        eps: Double = 1e-8,
        weightDecay: Double = 0.0,
        maximize: Bool = false,
        gradClip: Double? = nil,
        minVal: Double? = nil,
        maxVal: Double? = nil,
        minBufferID: String? = nil,
        maxBufferID: String? = nil,
        reset: Bool = false
    ) {
        self.id = id
        self.method = method
        self.paramBufferID = paramBufferID
        self.gradBufferID = gradBufferID
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weightDecay = weightDecay
        self.maximize = maximize
        self.gradClip = gradClip
        self.minVal = minVal
        self.maxVal = maxVal
        self.minBufferID = minBufferID
        self.maxBufferID = maxBufferID
        self.reset = reset
    }
}

public struct StageOptimizerStepResult: Sendable {
    public let id: String
    public let method: String
    public let step: Int
    public let paramBufferID: String
    public let dtype: String
    public let length: Int
    public let version: UInt64
    public let gradNorm: Double
    public let clippedGradNorm: Double
    public let updateNorm: Double
    public let paramMin: Double
    public let paramMax: Double
    public let clampedCount: Int

    public func toDictionary() -> [String: Any] {
        [
            "id": id,
            "method": method,
            "step": step,
            "paramBuffer": paramBufferID,
            "dtype": dtype,
            "length": length,
            "version": version,
            "gradNorm": gradNorm,
            "clippedGradNorm": clippedGradNorm,
            "updateNorm": updateNorm,
            "paramMin": paramMin,
            "paramMax": paramMax,
            "clampedCount": clampedCount,
        ]
    }
}

/// Thread-safe stateful native Adam / projected-SGD optimizer operating directly on `LamBufferTable`
/// `f32`/`f64` Metal buffers via copy-on-write (`acquireWriter`/`commitWriter`), avoiding JSON array round-trips.
public final class StageOptimizerStore: @unchecked Sendable {
    private struct State {
        var step: Int = 0
        var count: Int
        var m: [Double]
        var v: [Double]
    }

    private let lock = NSLock()
    private var states: [String: State] = [:]

    public init() {}

    @discardableResult
    public func reset(id: String? = nil) -> Int {
        lock.lock()
        defer { lock.unlock() }
        if let id, !id.isEmpty {
            return states.removeValue(forKey: id) != nil ? 1 : 0
        }
        let n = states.count
        states.removeAll()
        return n
    }

    public func step(_ cfg: StageOptimizerStepConfig, buffers: LamBufferTable) throws -> StageOptimizerStepResult {
        let method = cfg.method.lowercased()
        guard method == "adam" || method == "sgd" else {
            throw LamHostError.invalidRequest("step_optimizer 'method' must be 'adam' or 'sgd' (got '\(cfg.method)')")
        }
        guard cfg.lr.isFinite && cfg.lr > 0 else {
            throw LamHostError.invalidRequest("step_optimizer 'lr' must be finite and > 0")
        }
        guard cfg.beta1.isFinite && cfg.beta1 >= 0 && cfg.beta1 < 1 else {
            throw LamHostError.invalidRequest("step_optimizer 'beta1' must be in [0, 1)")
        }
        guard cfg.beta2.isFinite && cfg.beta2 >= 0 && cfg.beta2 < 1 else {
            throw LamHostError.invalidRequest("step_optimizer 'beta2' must be in [0, 1)")
        }
        guard cfg.eps.isFinite && cfg.eps > 0 else {
            throw LamHostError.invalidRequest("step_optimizer 'eps' must be finite and > 0")
        }
        guard cfg.weightDecay.isFinite && cfg.weightDecay >= 0 else {
            throw LamHostError.invalidRequest("step_optimizer 'weight_decay' must be finite and >= 0")
        }
        if let gc = cfg.gradClip, !(gc.isFinite && gc > 0) {
            throw LamHostError.invalidRequest("step_optimizer 'grad_clip' must be finite and > 0")
        }
        if let lo = cfg.minVal, let hi = cfg.maxVal, lo > hi {
            throw LamHostError.invalidRequest("step_optimizer 'min' (\(lo)) cannot exceed 'max' (\(hi))")
        }
        guard cfg.paramBufferID != cfg.gradBufferID else {
            throw LamHostError.invalidRequest("step_optimizer 'param_buffer' and 'grad_buffer' must be distinct buffers")
        }

        let pInfo = try buffers.info(id: cfg.paramBufferID)
        let gInfo = try buffers.info(id: cfg.gradBufferID)
        guard pInfo.dtype == "f32" || pInfo.dtype == "f64" else {
            throw LamHostError.invalidRequest("step_optimizer only supports 'f32' or 'f64' buffers (got '\(pInfo.dtype)')")
        }
        guard gInfo.dtype == pInfo.dtype else {
            throw LamHostError.invalidRequest("step_optimizer dtype mismatch: param='\(pInfo.dtype)' vs grad='\(gInfo.dtype)'")
        }
        guard pInfo.length > 0 && pInfo.length == gInfo.length else {
            throw LamHostError.invalidRequest("step_optimizer length mismatch or empty buffer: param=\(pInfo.length) vs grad=\(gInfo.length)")
        }
        if let minID = cfg.minBufferID {
            let mInfo = try buffers.info(id: minID)
            guard mInfo.dtype == pInfo.dtype && mInfo.length == pInfo.length else {
                throw LamHostError.invalidRequest("step_optimizer 'min_buffer' must match param dtype '\(pInfo.dtype)' and length \(pInfo.length)")
            }
        }
        if let maxID = cfg.maxBufferID {
            let mInfo = try buffers.info(id: maxID)
            guard mInfo.dtype == pInfo.dtype && mInfo.length == pInfo.length else {
                throw LamHostError.invalidRequest("step_optimizer 'max_buffer' must match param dtype '\(pInfo.dtype)' and length \(pInfo.length)")
            }
        }

        let n = pInfo.length
        let isF64 = (pInfo.dtype == "f64")

        // Read gradient and optional bound buffers safely under reader locks.
        let grads = try readDoubles(bufferID: cfg.gradBufferID, count: n, isF64: isF64, buffers: buffers)
        let minBufVals: [Double]? = try cfg.minBufferID.map {
            try readDoubles(bufferID: $0, count: n, isF64: isF64, buffers: buffers)
        }
        let maxBufVals: [Double]? = try cfg.maxBufferID.map {
            try readDoubles(bufferID: $0, count: n, isF64: isF64, buffers: buffers)
        }

        var gradSqSum = 0.0
        var nonFinite = 0
        for g in grads {
            if !g.isFinite {
                nonFinite += 1
            } else {
                gradSqSum += g * g
            }
        }
        guard nonFinite == 0 else {
            throw LamHostError.invalidRequest("step_optimizer aborted: grad_buffer '\(cfg.gradBufferID)' contains \(nonFinite) non-finite value(s)")
        }
        let gradNorm = sqrt(gradSqSum)
        let clipScale: Double
        if let gc = cfg.gradClip, gradNorm > gc, gradNorm > 0 {
            clipScale = gc / gradNorm
        } else {
            clipScale = 1.0
        }
        let clippedGradNorm = gradNorm * clipScale
        let sign: Double = cfg.maximize ? -1.0 : 1.0

        // Acquire COW writer on param buffer; abort cleanly on any failure before commit.
        let (mtlBuf, _, didSwap) = try buffers.acquireWriter(id: cfg.paramBufferID, partial: true)
        var committed = false
        defer {
            if !committed {
                buffers.abortWriter(id: cfg.paramBufferID)
            }
        }

        lock.lock()
        var st = states[cfg.id]
        if cfg.reset || st == nil || st!.count != n {
            st = State(step: 0, count: n, m: [Double](repeating: 0.0, count: n), v: [Double](repeating: 0.0, count: n))
        }
        var state = st!
        state.step += 1
        let t = Double(state.step)
        let b1 = cfg.beta1
        let b2 = cfg.beta2
        let bc1 = 1.0 - pow(b1, t)
        let bc2 = 1.0 - pow(b2, t)

        var updateSqSum = 0.0
        var pMin = Double.greatestFiniteMagnitude
        var pMax = -Double.greatestFiniteMagnitude
        var clampedCount = 0

        let rawPtr = mtlBuf.contents()
        let f64Ptr = isF64 ? rawPtr.assumingMemoryBound(to: Double.self) : nil
        let f32Ptr = isF64 ? nil : rawPtr.assumingMemoryBound(to: Float.self)

        for i in 0..<n {
            let oldP = isF64 ? f64Ptr![i] : Double(f32Ptr![i])
            let g = grads[i] * clipScale * sign
            let delta: Double
            if method == "adam" {
                let m = b1 * state.m[i] + (1.0 - b1) * g
                let v = b2 * state.v[i] + (1.0 - b2) * g * g
                state.m[i] = m
                state.v[i] = v
                let mHat = m / max(1e-30, bc1)
                let vHat = v / max(1e-30, bc2)
                let adamStep = cfg.lr * mHat / (sqrt(vHat) + cfg.eps)
                let decayStep = cfg.weightDecay > 0 ? cfg.lr * cfg.weightDecay * oldP : 0.0
                delta = -(adamStep + decayStep)
            } else {
                // Projected SGD (with momentum = beta1 if beta1 > 0)
                let gEff = g + cfg.weightDecay * oldP
                if b1 > 0 {
                    let m = b1 * state.m[i] + gEff
                    state.m[i] = m
                    delta = -cfg.lr * m
                } else {
                    delta = -cfg.lr * gEff
                }
            }

            var newP = oldP + delta
            var lo: Double? = cfg.minVal
            if let bLo = minBufVals?[i], bLo.isFinite {
                lo = lo.map { max($0, bLo) } ?? bLo
            }
            var hi: Double? = cfg.maxVal
            if let bHi = maxBufVals?[i], bHi.isFinite {
                hi = hi.map { min($0, bHi) } ?? bHi
            }
            var clamped = false
            if let lo, newP < lo {
                newP = lo
                clamped = true
            }
            if let hi, newP > hi {
                newP = hi
                clamped = true
            }
            if clamped { clampedCount += 1 }

            let actualP: Double
            if isF64 {
                f64Ptr![i] = newP
                actualP = newP
            } else {
                let f = Float(newP)
                f32Ptr![i] = f
                actualP = Double(f)
            }
            let diff = actualP - oldP
            updateSqSum += diff * diff
            if actualP < pMin { pMin = actualP }
            if actualP > pMax { pMax = actualP }
        }

        states[cfg.id] = state
        let stepNum = state.step
        lock.unlock()

        let newVersion = buffers.commitWriter(id: cfg.paramBufferID, buffer: mtlBuf, didSwap: didSwap)
        committed = true

        return StageOptimizerStepResult(
            id: cfg.id,
            method: method,
            step: stepNum,
            paramBufferID: cfg.paramBufferID,
            dtype: pInfo.dtype,
            length: n,
            version: newVersion,
            gradNorm: gradNorm,
            clippedGradNorm: clippedGradNorm,
            updateNorm: sqrt(updateSqSum),
            paramMin: pMin,
            paramMax: pMax,
            clampedCount: clampedCount
        )
    }

    private func readDoubles(bufferID: String, count: Int, isF64: Bool, buffers: LamBufferTable) throws -> [Double] {
        let (mtlBuf, byteLen, _) = try buffers.acquireReader(id: bufferID)
        defer { buffers.releaseReader(id: bufferID) }
        let needBytes = count * (isF64 ? 8 : 4)
        guard byteLen >= needBytes else {
            throw LamHostError.invalidRequest("Buffer '\(bufferID)' has \(byteLen)B, need \(needBytes)B")
        }
        let ptr = mtlBuf.contents()
        if isF64 {
            let p = ptr.assumingMemoryBound(to: Double.self)
            return Array(UnsafeBufferPointer(start: p, count: count))
        } else {
            let p = ptr.assumingMemoryBound(to: Float.self)
            var out = [Double](repeating: 0, count: count)
            for i in 0..<count { out[i] = Double(p[i]) }
            return out
        }
    }
}
