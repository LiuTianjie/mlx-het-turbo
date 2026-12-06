import Foundation
import CoreML
import Metal
import MetalPerformanceShaders

let C_IN = 4096
let C_HID = 12288
let S_FULL = 4096
let FLOPS_FULL = 2.0 * Double(S_FULL) * Double(3 * C_IN * C_HID)

guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    fatalError("No Metal device")
}

func makeMat(_ rows: Int, _ cols: Int) -> (MTLBuffer, MPSMatrix) {
    let rowBytes = cols * 2
    let buf = device.makeBuffer(length: rows * rowBytes, options: .storageModeShared)!
    let desc = MPSMatrixDescriptor(rows: rows, columns: cols, rowBytes: rowBytes, dataType: .float16)
    return (buf, MPSMatrix(buffer: buf, descriptor: desc))
}

let (_, wGate) = makeMat(C_IN, C_HID)
let (_, wUp) = makeMat(C_IN, C_HID)
let (_, wDown) = makeMat(C_HID, C_IN)

func makeGpuRunner(_ s: Int) -> () -> Void {
    let (_, x) = makeMat(s, C_IN)
    let (_, h1) = makeMat(s, C_HID)
    let (_, h2) = makeMat(s, C_HID)
    let (_, y) = makeMat(s, C_IN)
    let mmGate = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: false, resultRows: s, resultColumns: C_HID, interiorColumns: C_IN, alpha: 1.0, beta: 0.0)
    let mmDown = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: false, resultRows: s, resultColumns: C_IN, interiorColumns: C_HID, alpha: 1.0, beta: 0.0)
    return {
        let cb = queue.makeCommandBuffer()!
        mmGate.encode(commandBuffer: cb, leftMatrix: x, rightMatrix: wGate, resultMatrix: h1)
        mmGate.encode(commandBuffer: cb, leftMatrix: x, rightMatrix: wUp, resultMatrix: h2)
        mmDown.encode(commandBuffer: cb, leftMatrix: h1, rightMatrix: wDown, resultMatrix: y)
        cb.commit()
        cb.waitUntilCompleted()
    }
}

let iters = 10
let gpuFull = makeGpuRunner(S_FULL)
for _ in 0..<3 { gpuFull() }
let tG0 = CFAbsoluteTimeGetCurrent()
for _ in 0..<iters { gpuFull() }
let dtGpuFull = (CFAbsoluteTimeGetCurrent() - tG0) / Double(iters)
print(String(format: "[BASELINE GPU ONLY] S=%d: %6.2f ms | %5.2f TFLOPS", S_FULL, dtGpuFull * 1000.0, FLOPS_FULL / dtGpuFull / 1e12))

let concQueue = DispatchQueue(label: "het", attributes: .concurrent)

for sAne in [1024, 1536] {
    let sGpu = S_FULL - sAne
    let gpuPart = makeGpuRunner(sGpu)
    for _ in 0..<2 { gpuPart() }
    let tgp0 = CFAbsoluteTimeGetCurrent()
    for _ in 0..<iters { gpuPart() }
    let dtGpuPart = (CFAbsoluteTimeGetCurrent() - tgp0) / Double(iters)

    for nbits in [16, 8] {
        let fname = "ffn_ane_s\(sAne)_b\(nbits).mlmodel"
        let compiledURL = try MLModel.compileModel(at: URL(fileURLWithPath: fname))
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        let aneModel = try MLModel(contentsOf: compiledURL, configuration: cfg)
        let aneIn = try MLMultiArray(shape: [1, NSNumber(value: C_IN), 1, NSNumber(value: sAne)], dataType: .float16)
        let provider = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: aneIn)])

        // Warmup
        for _ in 0..<2 { _ = try aneModel.prediction(from: provider) }

        // ANE solo
        let ta0 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<iters { _ = try aneModel.prediction(from: provider) }
        let dtAne = (CFAbsoluteTimeGetCurrent() - ta0) / Double(iters)
        let flopsAne = 2.0 * Double(sAne) * Double(3 * C_IN * C_HID)

        // Concurrent GPU(sGpu) + ANE(sAne)
        let tb0 = CFAbsoluteTimeGetCurrent()
        for _ in 0..<iters {
            let grp = DispatchGroup()
            grp.enter(); concQueue.async { gpuPart(); grp.leave() }
            grp.enter(); concQueue.async { _ = try! aneModel.prediction(from: provider); grp.leave() }
            grp.wait()
        }
        let dtBoth = (CFAbsoluteTimeGetCurrent() - tb0) / Double(iters)
        print(String(
            format: "[GPU=%4d + ANE=%4d (w%2d)] GPU=%5.1fms ANE=%5.1fms(%.2fTF) -> PARALLEL=%5.1fms | TOTAL=%5.2f TFLOPS | SPEEDUP=%.2fx",
            sGpu, sAne, nbits, dtGpuPart*1000, dtAne*1000, flopsAne/dtAne/1e12,
            dtBoth*1000, FLOPS_FULL/dtBoth/1e12, dtGpuFull/dtBoth
        ))
    }
}
