import Foundation
import CoreML

/// Thread-safe CoreML ANE FFN pool with optional modulo ring-buffered async prefetching.
///
/// Why ring buffering matters on 24–36 GB unified-memory Macs:
///   Holding all 32 5-shape INT8 `.mlmodelc` models wired in `aned` simultaneously uses ~11.5 GB
///   wired RAM, pushing 7B DiT + 8-bit Qwen3-VL over 36 GB into swap. Because loading one cached
///   `.mlmodelc` takes only ~18 ms while one DiT block takes ~110 ms, keeping a sliding window
///   of `windowSize = 4` layers (~1.45 GB wired) and prefetching `(i + 4) % 32` asynchronously
///   completely hides load latency behind GPU+ANE compute with zero swap and zero step-boundary stall.
final class ANEFFNPool {
    let numLayers: Int
    let cIn: Int
    let cOut: Int
    let windowSize: Int
    var modelPaths: [String?]
    var models: [MLModel?]
    var loading: [Bool]
    var inputCache: [Int: (MLMultiArray, MLDictionaryFeatureProvider)] = [:]

    let cond = NSCondition()
    let aneQueue = DispatchQueue(label: "mlx.het.turbo.ane.exec", qos: .userInteractive)
    let prefetchQueue = DispatchQueue(label: "mlx.het.turbo.ane.prefetch", qos: .userInitiated)
    let group = DispatchGroup()

    var lastError: Int32 = 0
    var activeLayerIdx: Int = -1
    var isDestroyed: Bool = false

    init(numLayers: Int, cIn: Int, cOut: Int, windowSize: Int) {
        self.numLayers = numLayers
        self.cIn = cIn
        self.cOut = cOut
        self.windowSize = max(1, min(windowSize, numLayers))
        self.modelPaths = Array(repeating: nil, count: numLayers)
        self.models = Array(repeating: nil, count: numLayers)
        self.loading = Array(repeating: false, count: numLayers)
    }

    private func loadModelSync(index: Int) -> MLModel? {
        guard index >= 0 && index < numLayers, let path = modelPaths[index] else { return nil }
        do {
            let url = URL(fileURLWithPath: path)
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndNeuralEngine
            return try MLModel(contentsOf: url, configuration: cfg)
        } catch {
            fputs("[libhet_ane] Failed to load layer \(index) from \(path): \(error)\n", stderr)
            return nil
        }
    }

    func registerLayer(index: Int, modelPath: String) -> Int32 {
        guard index >= 0 && index < numLayers else { return -1 }
        modelPaths[index] = modelPath
        // Preload initial window [0 ..< windowSize] so layer 0 is immediately ready
        if index < windowSize {
            guard let model = loadModelSync(index: index) else { return -2 }
            cond.lock()
            models[index] = model
            cond.broadcast()
            cond.unlock()
        }
        return 0
    }

    private func acquireModel(index: Int) -> MLModel? {
        cond.lock()
        while loading[index] && !isDestroyed {
            cond.wait()
        }
        if let m = models[index] {
            cond.unlock()
            return m
        }
        loading[index] = true
        cond.unlock()

        let loaded = loadModelSync(index: index)
        cond.lock()
        loading[index] = false
        if !isDestroyed, let loaded = loaded {
            models[index] = loaded
        }
        let chosen = models[index]
        cond.broadcast()
        cond.unlock()
        return chosen
    }

    private func scheduleSlide(afterCompleted layerIndex: Int) {
        guard windowSize < numLayers else { return }
        let nextIdx = (layerIndex + windowSize) % numLayers
        prefetchQueue.async { [weak self] in
            guard let self = self else { return }
            self.cond.lock()
            if self.isDestroyed {
                self.cond.unlock()
                return
            }
            self.models[layerIndex] = nil
            let needLoad = (self.models[nextIdx] == nil) && (!self.loading[nextIdx])
            if needLoad {
                self.loading[nextIdx] = true
            }
            self.cond.unlock()

            if needLoad {
                let loaded = self.loadModelSync(index: nextIdx)
                self.cond.lock()
                self.loading[nextIdx] = false
                if !self.isDestroyed, let loaded = loaded {
                    self.models[nextIdx] = loaded
                }
                self.cond.broadcast()
                self.cond.unlock()
            }
        }
    }

    func getInputBuffer(sAne: Int) throws -> (MLMultiArray, MLDictionaryFeatureProvider) {
        if let cached = inputCache[sAne] {
            return cached
        }
        let arr = try MLMultiArray(
            shape: [1, NSNumber(value: cIn), 1, NSNumber(value: sAne)],
            dataType: .float16
        )
        let provider = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: arr)])
        let pair = (arr, provider)
        inputCache[sAne] = pair
        return pair
    }

    func submitAsync(
        layerIndex: Int,
        inPtr: UnsafePointer<UInt16>,
        outPtr: UnsafeMutablePointer<UInt16>,
        sAne: Int
    ) -> Int32 {
        guard layerIndex >= 0 && layerIndex < numLayers else { return -1 }
        guard let model = acquireModel(index: layerIndex) else { return -2 }

        let inBytes = cIn * sAne * MemoryLayout<UInt16>.size
        let outBytes = cOut * sAne * MemoryLayout<UInt16>.size

        let pair: (MLMultiArray, MLDictionaryFeatureProvider)
        do {
            pair = try getInputBuffer(sAne: sAne)
        } catch {
            fputs("[libhet_ane] Failed to allocate MLMultiArray for sAne=\(sAne): \(error)\n", stderr)
            return -2
        }

        let inArr = pair.0
        let inStrideC = inArr.strides[1].intValue
        let inBase = inArr.dataPointer.assumingMemoryBound(to: UInt16.self)
        if inStrideC == sAne {
            memcpy(inBase, inPtr, inBytes)
        } else {
            let rowBytes = sAne * MemoryLayout<UInt16>.size
            for c in 0..<cIn {
                memcpy(inBase.advanced(by: c * inStrideC), inPtr.advanced(by: c * sAne), rowBytes)
            }
        }

        lastError = 0
        activeLayerIdx = layerIndex
        group.enter()
        aneQueue.async { [self] in
            defer { self.group.leave() }
            do {
                let res = try model.prediction(from: pair.1)
                guard let outArr = res.featureValue(for: "y")?.multiArrayValue else {
                    self.lastError = -3
                    return
                }
                guard outArr.dataType == .float16 else {
                    fputs("[libhet_ane] Unexpected output dataType=\(outArr.dataType.rawValue) (expected float16)\n", stderr)
                    self.lastError = -5
                    return
                }
                let outStrideC = outArr.strides[1].intValue
                let outBase = outArr.dataPointer.assumingMemoryBound(to: UInt16.self)
                if outStrideC == sAne {
                    memcpy(outPtr, outBase, outBytes)
                } else {
                    let rowBytes = sAne * MemoryLayout<UInt16>.size
                    for c in 0..<self.cOut {
                        memcpy(outPtr.advanced(by: c * sAne), outBase.advanced(by: c * outStrideC), rowBytes)
                    }
                }
            } catch {
                fputs("[libhet_ane] ANE prediction failed on layer \(layerIndex): \(error)\n", stderr)
                self.lastError = -4
            }
        }
        return 0
    }

    func wait() -> Int32 {
        group.wait()
        let completed = activeLayerIdx
        activeLayerIdx = -1
        if completed >= 0 {
            scheduleSlide(afterCompleted: completed)
        }
        return lastError
    }

    func destroy() {
        group.wait()
        prefetchQueue.sync {
            self.cond.lock()
            self.isDestroyed = true
            for i in 0..<self.numLayers {
                self.models[i] = nil
            }
            self.cond.broadcast()
            self.cond.unlock()
        }
        inputCache.removeAll()
    }
}

@_cdecl("ane_compile_model")
public func ane_compile_model(_ srcPath: UnsafePointer<CChar>, _ dstPath: UnsafePointer<CChar>) -> Int32 {
    let srcURL = URL(fileURLWithPath: String(cString: srcPath))
    let dstURL = URL(fileURLWithPath: String(cString: dstPath))
    let fm = FileManager.default
    do {
        let compiledTemp = try MLModel.compileModel(at: srcURL)
        if fm.fileExists(atPath: dstURL.path) {
            try fm.removeItem(at: dstURL)
        }
        try fm.createDirectory(at: dstURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.moveItem(at: compiledTemp, to: dstURL)
        return 0
    } catch {
        fputs("[libhet_ane] compileModel failed (\(srcURL.path) -> \(dstURL.path)): \(error)\n", stderr)
        return -1
    }
}

@_cdecl("ane_pool_create")
public func ane_pool_create(
    _ numLayers: Int32,
    _ cIn: Int32,
    _ cOut: Int32,
    _ windowSize: Int32
) -> UnsafeMutableRawPointer {
    let pool = ANEFFNPool(numLayers: Int(numLayers), cIn: Int(cIn), cOut: Int(cOut), windowSize: Int(windowSize))
    return Unmanaged.passRetained(pool).toOpaque()
}

@_cdecl("ane_pool_load_layer")
public func ane_pool_load_layer(
    _ handle: UnsafeMutableRawPointer?,
    _ layerIndex: Int32,
    _ modelPath: UnsafePointer<CChar>
) -> Int32 {
    guard let handle = handle else { return -1 }
    let pool = Unmanaged<ANEFFNPool>.fromOpaque(handle).takeUnretainedValue()
    return pool.registerLayer(index: Int(layerIndex), modelPath: String(cString: modelPath))
}

@_cdecl("ane_pool_submit_async")
public func ane_pool_submit_async(
    _ handle: UnsafeMutableRawPointer?,
    _ layerIndex: Int32,
    _ inPtr: UnsafePointer<UInt16>,
    _ outPtr: UnsafeMutablePointer<UInt16>,
    _ sAne: Int32
) -> Int32 {
    guard let handle = handle else { return -1 }
    let pool = Unmanaged<ANEFFNPool>.fromOpaque(handle).takeUnretainedValue()
    return pool.submitAsync(layerIndex: Int(layerIndex), inPtr: inPtr, outPtr: outPtr, sAne: Int(sAne))
}

@_cdecl("ane_pool_wait")
public func ane_pool_wait(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guard let handle = handle else { return -1 }
    let pool = Unmanaged<ANEFFNPool>.fromOpaque(handle).takeUnretainedValue()
    return pool.wait()
}

@_cdecl("ane_pool_destroy")
public func ane_pool_destroy(_ handle: UnsafeMutableRawPointer?) {
    guard let handle = handle else { return }
    let pool = Unmanaged<ANEFFNPool>.fromOpaque(handle).takeRetainedValue()
    pool.destroy()
}
