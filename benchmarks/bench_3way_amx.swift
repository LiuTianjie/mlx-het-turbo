import Foundation
import Accelerate
import CoreML
import Metal
import MetalPerformanceShaders

/// Native 3-Way Heterogeneous Apple Silicon Benchmark:
///   1. Metal GPU (MPSMatrixMultiplication FP16)
///   2. 16-Core Apple Neural Engine (CoreML INT8 Conv1x1 SwiGLU)
///   3. 10-Core Performance CPU + 2x AMX Coprocessor (Accelerate cblas_sgemm / BNNS)
///
/// Measures whether firing ALL THREE silicon accelerators simultaneously on one
/// Qwen-Image-2.1 SwiGLU FFN layer (4096 -> 12288 -> 4096, S = 2304 / 4096) delivers
/// a real net throughput win over 2-way (GPU + ANE) under sustained UMA & power load.

let C_IN = 4096
let C_HID = 12288

guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    fatalError("No Metal device")
}

func makeGpuMat(_ rows: Int, _ cols: Int) -> (MTLBuffer, MPSMatrix) {
    let rowBytes = cols * 2
    let buf = device.makeBuffer(length: rows * rowBytes, options: .storageModeShared)!
    let desc = MPSMatrixDescriptor(rows: rows, columns: cols, rowBytes: rowBytes, dataType: .float16)
    return (buf, MPSMatrix(buffer: buf, descriptor: desc))
}

let (_, wGateGpu) = makeGpuMat(C_IN, C_HID)
let (_, wUpGpu)   = makeGpuMat(C_IN, C_HID)
let (_, wDownGpu) = makeGpuMat(C_HID, C_IN)

func makeGpuRunner(_ s: Int) -> () -> Void {
    let (_, x)  = makeGpuMat(s, C_IN)
    let (_, h1) = makeGpuMat(s, C_HID)
    let (_, h2) = makeGpuMat(s, C_HID)
    let (_, y)  = makeGpuMat(s, C_IN)
    let mmUp = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: false, resultRows: s, resultColumns: C_HID, interiorColumns: C_IN, alpha: 1.0, beta: 0.0)
    let mmDn = MPSMatrixMultiplication(device: device, transposeLeft: false, transposeRight: false, resultRows: s, resultColumns: C_IN, interiorColumns: C_HID, alpha: 1.0, beta: 0.0)
    return {
        let cb = queue.makeCommandBuffer()!
        mmUp.encode(commandBuffer: cb, leftMatrix: x, rightMatrix: wGateGpu, resultMatrix: h1)
        mmUp.encode(commandBuffer: cb, leftMatrix: x, rightMatrix: wUpGpu, resultMatrix: h2)
        mmDn.encode(commandBuffer: cb, leftMatrix: h1, rightMatrix: wDownGpu, resultMatrix: y)
        cb.commit()
        cb.waitUntilCompleted()
    }
}

// CPU AMX runner via Apple Accelerate cblas_sgemm (uses both AMX coprocessors natively)
let wGateCpu = UnsafeMutablePointer<Float>.allocate(capacity: C_IN * C_HID)
let wUpCpu   = UnsafeMutablePointer<Float>.allocate(capacity: C_IN * C_HID)
let wDownCpu = UnsafeMutablePointer<Float>.allocate(capacity: C_HID * C_IN)
memset(wGateCpu, 0, C_IN * C_HID * 4)
memset(wUpCpu, 0, C_IN * C_HID * 4)
memset(wDownCpu, 0, C_HID * C_IN * 4)

func makeAmxRunner(_ s: Int) -> () -> Void {
    let x  = UnsafeMutablePointer<Float>.allocate(capacity: s * C_IN)
    let h1 = UnsafeMutablePointer<Float>.allocate(capacity: s * C_HID)
    let h2 = UnsafeMutablePointer<Float>.allocate(capacity: s * C_HID)
    let y  = UnsafeMutablePointer<Float>.allocate(capacity: s * C_IN)
    memset(x, 0, s * C_IN * 4)
    return {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(s), Int32(C_HID), Int32(C_IN), 1.0, x, Int32(C_IN), wGateCpu, Int32(C_HID), 0.0, h1, Int32(C_HID))
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(s), Int32(C_HID), Int32(C_IN), 1.0, x, Int32(C_IN), wUpCpu,   Int32(C_HID), 0.0, h2, Int32(C_HID))
        // Elementwise SwiGLU product via vDSP (~0.1ms)
        vDSP_vmul(h1, 1, h2, 1, h1, 1, vDSP_Length(s * C_HID))
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(s), Int32(C_IN), Int32(C_HID), 1.0, h1, Int32(C_HID), wDownCpu, Int32(C_IN), 0.0, y, Int32(C_IN))
    }
}

guard CommandLine.arguments.count >= 2 else {
    fatalError("Usage: bench_3way_amx <path-to-layer_00.mlmodelc>")
}
let anePath = CommandLine.arguments[1]
let cfg = MLModelConfiguration()
cfg.computeUnits = .cpuAndNeuralEngine
let aneModel = try MLModel(contentsOf: URL(fileURLWithPath: anePath), configuration: cfg)

let concQueue = DispatchQueue(label: "het3", attributes: .concurrent)
let iters = 15

func runCase(sTotal: Int, sAne: Int, sCpu: Int) throws {
    let sGpu = sTotal - sAne - sCpu
    let flopsFull = 2.0 * Double(sTotal) * Double(3 * C_IN * C_HID)

    let gpuFull = makeGpuRunner(sTotal)
    for _ in 0..<3 { gpuFull() }
    let t0 = CFAbsoluteTimeGetCurrent()
    for _ in 0..<iters { gpuFull() }
    let dtGpuFull = (CFAbsoluteTimeGetCurrent() - t0) / Double(iters)

    let gpuPart = makeGpuRunner(sGpu)
    let aneIn = try MLMultiArray(shape: [1, NSNumber(value: C_IN), 1, NSNumber(value: sAne)], dataType: .float16)
    let prov = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: aneIn)])
    for _ in 0..<2 { gpuPart(); _ = try aneModel.prediction(from: prov) }

    // 2-Way (GPU = sTotal - sAne, ANE = sAne)
    let gpu2 = makeGpuRunner(sTotal - sAne)
    for _ in 0..<2 { gpu2() }
    let t20 = CFAbsoluteTimeGetCurrent()
    for _ in 0..<iters {
        let g = DispatchGroup()
        g.enter(); concQueue.async { gpu2(); g.leave() }
        g.enter(); concQueue.async { _ = try! aneModel.prediction(from: prov); g.leave() }
        g.wait()
    }
    let dt2Way = (CFAbsoluteTimeGetCurrent() - t20) / Double(iters)

    // Measure solo parts
    let tg0 = CFAbsoluteTimeGetCurrent()
    for _ in 0..<iters { gpuPart() }
    let dtGpuPart = (CFAbsoluteTimeGetCurrent() - tg0) / Double(iters)

    let ta0 = CFAbsoluteTimeGetCurrent()
    for _ in 0..<iters { _ = try aneModel.prediction(from: prov) }
    let dtAnePart = (CFAbsoluteTimeGetCurrent() - ta0) / Double(iters)

    let amxPart = makeAmxRunner(sCpu)
    for _ in 0..<2 { amxPart() }
    let tc0 = CFAbsoluteTimeGetCurrent()
    for _ in 0..<iters { amxPart() }
    let dtAmxPart = (CFAbsoluteTimeGetCurrent() - tc0) / Double(iters)

    // 3-Way (GPU + ANE + CPU AMX simultaneously!)
    let t30 = CFAbsoluteTimeGetCurrent()
    for _ in 0..<iters {
        let g = DispatchGroup()
        g.enter(); concQueue.async { gpuPart(); g.leave() }
        g.enter(); concQueue.async { _ = try! aneModel.prediction(from: prov); g.leave() }
        g.enter(); concQueue.async { amxPart(); g.leave() }
        g.wait()
    }
    let dt3Way = (CFAbsoluteTimeGetCurrent() - t30) / Double(iters)

    print(String(format: "=== S=%d (GPU=%d + ANE=%d + AMX=%d) ===", sTotal, sGpu, sAne, sCpu))
    print(String(format: "  Solo times:  GPU=%5.1fms | ANE=%5.1fms | AMX=%5.1fms (%.2f TF)",
                 dtGpuPart*1000, dtAnePart*1000, dtAmxPart*1000, (2.0*Double(sCpu)*Double(3*C_IN*C_HID))/dtAmxPart/1e12))
    print(String(format: "  1-Way GPU:   %6.2f ms | %5.2f TFLOPS | 1.00x", dtGpuFull*1000, flopsFull/dtGpuFull/1e12))
    print(String(format: "  2-Way G+A:   %6.2f ms | %5.2f TFLOPS | %.2fx", dt2Way*1000, flopsFull/dt2Way/1e12, dtGpuFull/dt2Way))
    print(String(format: "  3-Way G+A+C: %6.2f ms | %5.2f TFLOPS | %.2fx (vs 2-way: %.2fx)", dt3Way*1000, flopsFull/dt3Way/1e12, dtGpuFull/dt3Way, dt2Way/dt3Way))
}

// Test 768x768 (S=2304, ANE=704) and 1024x1024 (S=4096, ANE=1216)
try runCase(sTotal: 2304, sAne: 704, sCpu: 256)
try runCase(sTotal: 2304, sAne: 704, sCpu: 320)
try runCase(sTotal: 4096, sAne: 1216, sCpu: 512)
