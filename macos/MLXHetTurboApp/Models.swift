import Foundation

// MARK: - Navigation & Preferences

enum AppLanguage: String, CaseIterable, Identifiable, Sendable {
    case zhHans = "zh-Hans"
    case en = "en"

    var id: String { rawValue }

    var isChinese: Bool { self == .zhHans }

    var shortLabel: String {
        switch self {
        case .zhHans: return "中文"
        case .en: return "EN"
        }
    }

    var displayName: String {
        switch self {
        case .zhHans: return "简体中文"
        case .en: return "English"
        }
    }

    func tr(_ zh: String, _ en: String) -> String {
        self == .zhHans ? zh : en
    }
}

enum WorkspaceSection: String, CaseIterable, Identifiable, Sendable {
    case canvas
    case studio
    case gallery
    case silicon
    case runtime

    var id: String { rawValue }

    var title: String { title(in: .en) }

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .canvas: return lang.tr("画布", "Canvas")
        case .studio: return lang.tr("工作台", "Studio")
        case .gallery: return lang.tr("图库", "Gallery")
        case .silicon: return lang.tr("算力", "Silicon")
        case .runtime: return lang.tr("引擎", "Engine")
        }
    }

    var symbolName: String {
        switch self {
        case .canvas: return "square.on.square"
        case .studio: return "camera.aperture"
        case .gallery: return "photo.on.rectangle.angled"
        case .silicon: return "cpu"
        case .runtime: return "bolt.horizontal.circle"
        }
    }

    var shortcutDigit: String {
        switch self {
        case .canvas: return "5"
        case .studio: return "1"
        case .gallery: return "2"
        case .silicon: return "3"
        case .runtime: return "4"
        }
    }
}

enum AppearancePreference: String, CaseIterable, Identifiable, Sendable {
    case dark
    case light
    case system

    var id: String { rawValue }

    var title: String { title(in: .en) }

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .dark: return lang.tr("深色", "Dark")
        case .light: return lang.tr("浅色冷银", "Titanium Light")
        case .system: return lang.tr("自动", "Auto")
        }
    }

    var symbolName: String {
        switch self {
        case .light: return "sun.max"
        case .dark: return "moon"
        case .system: return "circle.lefthalf.filled"
        }
    }
}

enum AccentThemePreference: String, CaseIterable, Identifiable, Sendable {
    case platinumSilver = "platinum_silver"
    case leicaVermilion = "leica_vermilion"
    case auroraCyan = "aurora_cyan"
    case opticalBlue = "optical_blue"

    var id: String { rawValue }

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .platinumSilver: return lang.tr("钛金单色", "Titanium Monochrome")
        case .leicaVermilion: return lang.tr("徕卡朱红", "Leica Vermilion")
        case .auroraCyan: return lang.tr("冰川青灰", "Glacier Cyan")
        case .opticalBlue: return lang.tr("精密光学蓝", "Optical Blue")
        }
    }
}

enum StudioAspectRatio: String, CaseIterable, Identifiable, Sendable {
    case square = "1:1"
    case landscape43 = "4:3"
    case portrait34 = "3:4"
    case widescreen169 = "16:9"
    case vertical916 = "9:16"

    var id: String { rawValue }

    var ratioValue: Double {
        switch self {
        case .square: return 1.0
        case .landscape43: return 4.0 / 3.0
        case .portrait34: return 3.0 / 4.0
        case .widescreen169: return 16.0 / 9.0
        case .vertical916: return 9.0 / 16.0
        }
    }

    func label(in lang: AppLanguage) -> String {
        switch self {
        case .square: return lang.tr("1:1 正方形", "1:1 Square")
        case .landscape43: return lang.tr("4:3 横屏", "4:3 Classic")
        case .portrait34: return lang.tr("3:4 竖屏", "3:4 Portrait")
        case .widescreen169: return lang.tr("16:9 宽屏", "16:9 Widescreen")
        case .vertical916: return lang.tr("9:16 竖屏", "9:16 Vertical")
        }
    }

    func dimensions(baseSize: Int) -> (width: Int, height: Int) {
        let base = max(512, min(1024, baseSize))
        func snap64(_ v: Double) -> Int {
            max(384, min(1280, Int((v / 64.0).rounded()) * 64))
        }
        switch self {
        case .square:
            return (base, base)
        case .landscape43:
            return (snap64(Double(base) * 1.15), snap64(Double(base) * 0.87))
        case .portrait34:
            return (snap64(Double(base) * 0.87), snap64(Double(base) * 1.15))
        case .widescreen169:
            return (snap64(Double(base) * 1.33), snap64(Double(base) * 0.75))
        case .vertical916:
            return (snap64(Double(base) * 0.75), snap64(Double(base) * 1.33))
        }
    }
}

enum PrecisionMode: String, CaseIterable, Identifiable, Sendable {
    case bf16 = "BF16"
    case q8 = "INT8 / Q8"

    var id: String { rawValue }
}

enum GallerySortOrder: String, CaseIterable, Identifiable, Sendable {
    case newest
    case fastest

    var id: String { rawValue }

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .newest: return lang.tr("最新", "Newest")
        case .fastest: return lang.tr("最快", "Fastest")
        }
    }
}

enum GalleryDisplayMode: String, CaseIterable, Identifiable, Sendable {
    case grid
    case finder

    var id: String { rawValue }

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .grid: return lang.tr("网格", "Grid")
        case .finder: return lang.tr("画廊", "Gallery")
        }
    }

    var symbolName: String {
        switch self {
        case .grid: return "square.grid.2x2"
        case .finder: return "squares.below.rectangle"
        }
    }
}

enum StudioMode: String, CaseIterable, Identifiable, Sendable {
    case create
    case edit
    case video

    var id: String { rawValue }

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .create: return lang.tr("文生图", "Image")
        case .edit: return lang.tr("标注编辑", "Edit")
        case .video: return lang.tr("音画视频", "Video")
        }
    }
}

enum AnnotationTool: String, CaseIterable, Identifiable, Sendable {
    case brush
    case box
    case eraser

    var id: String { rawValue }

    var symbolName: String {
        switch self {
        case .brush: return "paintbrush.pointed.fill"
        case .box: return "rectangle.dashed"
        case .eraser: return "eraser.fill"
        }
    }

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .brush: return lang.tr("画笔", "Brush")
        case .box: return lang.tr("框选", "Box")
        case .eraser: return lang.tr("橡皮", "Eraser")
        }
    }
}

struct NormalizedPoint: Sendable, Equatable {
    let x: Double
    let y: Double
}

struct NormalizedRect: Sendable, Equatable {
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

enum MaskAnnotationKind: Sendable, Equatable {
    case stroke(points: [NormalizedPoint], diameterFraction: Double, isEraser: Bool)
    case box(rect: NormalizedRect, isEraser: Bool)
    case invert
}

struct MaskAnnotationOp: Sendable, Equatable, Identifiable {
    let id: UUID
    let kind: MaskAnnotationKind

    init(id: UUID = UUID(), kind: MaskAnnotationKind) {
        self.id = id
        self.kind = kind
    }
}

struct EditReferenceAttachment: Sendable, Identifiable, Equatable {
    let id: UUID
    let label: String
    let pngBase64: String
    let width: Int
    let height: Int

    init(id: UUID = UUID(), label: String, pngBase64: String, width: Int, height: Int) {
        self.id = id
        self.label = label
        self.pngBase64 = pngBase64
        self.width = width
        self.height = height
    }
}

// MARK: - Model Download & App Update Contracts

struct ModelDownloadProgress: Sendable, Equatable {
    let modelID: String
    var percent: Double
    var downloadedBytes: Int64
    var totalBytes: Int64
    var speedMBps: Double
    var currentFile: String
    var filesDone: Int
    var filesTotal: Int

    var fraction: Double {
        min(max(percent / 100.0, 0.0), 1.0)
    }

    var formattedBytes: String {
        guard totalBytes > 1024 else { return "" }
        let dlGB = Double(downloadedBytes) / 1_073_741_824.0
        let totGB = Double(totalBytes) / 1_073_741_824.0
        if totGB >= 1.0 {
            return String(format: "%.2f / %.2f GB", dlGB, totGB)
        }
        let dlMB = Double(downloadedBytes) / 1_048_576.0
        let totMB = Double(totalBytes) / 1_048_576.0
        return String(format: "%.0f / %.0f MB", dlMB, totMB)
    }

    var formattedSpeed: String {
        guard speedMBps > 0.05 else { return "" }
        return String(format: "%.1f MB/s", speedMBps)
    }
}

struct ModelDownloadNDJSONEvent: Decodable, Sendable {
    let event: String
    let modelID: String?
    let percent: Double?
    let downloadedBytes: Int64?
    let totalBytes: Int64?
    let speedMBps: Double?
    let currentFile: String?
    let filesDone: Int?
    let filesTotal: Int?
    let path: String?
    let message: String?

    enum CodingKeys: String, CodingKey {
        case event
        case modelID = "model_id"
        case percent
        case downloadedBytes = "downloaded_bytes"
        case totalBytes = "total_bytes"
        case speedMBps = "speed_mbps"
        case currentFile = "current_file"
        case filesDone = "files_done"
        case filesTotal = "files_total"
        case path
        case message
    }
}

enum AppUpdateStatus: Sendable, Equatable {
    case idle
    case checking
    case upToDate(current: String)
    case available(version: String, url: URL, notes: String?)
    case failed(message: String)

    var availableVersion: String? {
        if case let .available(v, _, _) = self { return v }
        return nil
    }

    var releaseURL: URL? {
        if case let .available(_, url, _) = self { return url }
        return nil
    }
}

struct GitHubLatestReleaseDTO: Decodable, Sendable {
    let tagName: String
    let htmlURL: String
    let body: String?

    enum CodingKeys: String, CodingKey {
        case tagName = "tag_name"
        case htmlURL = "html_url"
        case body
    }
}

struct BatchDeleteGalleryRequestBody: Encodable, Sendable {
    let ids: [String]
}

struct BatchDeleteGalleryResponse: Decodable, Sendable {
    let ok: Bool
    let count: Int
}

// MARK: - Server Status & Progress Contracts

struct ServerProgress: Decodable, Sendable, Equatable {
    let step: Int
    let total: Int
    let stage: String
    let percent: Int

    enum CodingKeys: String, CodingKey {
        case step, total, stage, percent
    }

    init(step: Int = 0, total: Int = 0, stage: String = "", percent: Int = 0) {
        self.step = step
        self.total = total
        self.stage = stage
        self.percent = percent
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.step = try c.decodeIfPresent(Int.self, forKey: .step) ?? 0
        self.total = try c.decodeIfPresent(Int.self, forKey: .total) ?? 0
        self.stage = try c.decodeIfPresent(String.self, forKey: .stage) ?? ""
        self.percent = try c.decodeIfPresent(Int.self, forKey: .percent) ?? 0
    }
}

struct ServerHardware: Decodable, Sendable, Equatable {
    let chip: String
    let architecture: String
    let memoryGB: Double
    let recommendedWorkingSetGB: Double
    let metalAvailable: Bool

    enum CodingKeys: String, CodingKey {
        case chip
        case architecture
        case memoryGB = "memory_gb"
        case recommendedWorkingSetGB = "recommended_working_set_gb"
        case metalAvailable = "metal_available"
    }

    init(
        chip: String = "",
        architecture: String = "",
        memoryGB: Double = 0,
        recommendedWorkingSetGB: Double = 0,
        metalAvailable: Bool = true
    ) {
        self.chip = chip
        self.architecture = architecture
        self.memoryGB = memoryGB
        self.recommendedWorkingSetGB = recommendedWorkingSetGB
        self.metalAvailable = metalAvailable
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.chip = try c.decodeIfPresent(String.self, forKey: .chip) ?? ""
        self.architecture = try c.decodeIfPresent(String.self, forKey: .architecture) ?? ""
        self.memoryGB = try c.decodeIfPresent(Double.self, forKey: .memoryGB) ?? 0
        self.recommendedWorkingSetGB = try c.decodeIfPresent(Double.self, forKey: .recommendedWorkingSetGB) ?? 0
        self.metalAvailable = try c.decodeIfPresent(Bool.self, forKey: .metalAvailable) ?? true
    }
}

struct ServerStatusResponse: Decodable, Sendable, Equatable {
    let state: String
    let detail: String
    let activeModel: String?
    let warmupSeconds: Double?
    let elapsedSeconds: Double?
    let progress: ServerProgress
    let lastError: String?
    let mcpCommand: String?
    let aneCacheReady: Bool
    let aneActive: Bool
    let hardware: ServerHardware?

    enum CodingKeys: String, CodingKey {
        case state
        case detail
        case activeModel = "active_model"
        case warmupSeconds = "warmup_s"
        case elapsedSeconds = "elapsed_s"
        case progress
        case lastError = "last_error"
        case mcpCommand = "mcp_command"
        case aneCacheReady = "ane_cache_ready"
        case aneActive = "ane_active"
        case hardware
    }

    init(
        state: String = "offline",
        detail: String = "Local server not running",
        activeModel: String? = nil,
        warmupSeconds: Double? = nil,
        elapsedSeconds: Double? = nil,
        progress: ServerProgress = ServerProgress(),
        lastError: String? = nil,
        mcpCommand: String? = nil,
        aneCacheReady: Bool = false,
        aneActive: Bool = false,
        hardware: ServerHardware? = nil
    ) {
        self.state = state
        self.detail = detail
        self.activeModel = activeModel
        self.warmupSeconds = warmupSeconds
        self.elapsedSeconds = elapsedSeconds
        self.progress = progress
        self.lastError = lastError
        self.mcpCommand = mcpCommand
        self.aneCacheReady = aneCacheReady
        self.aneActive = aneActive
        self.hardware = hardware
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.state = try c.decodeIfPresent(String.self, forKey: .state) ?? "idle"
        self.detail = try c.decodeIfPresent(String.self, forKey: .detail) ?? ""
        self.activeModel = try c.decodeIfPresent(String.self, forKey: .activeModel)
        self.warmupSeconds = try c.decodeIfPresent(Double.self, forKey: .warmupSeconds)
        self.elapsedSeconds = try c.decodeIfPresent(Double.self, forKey: .elapsedSeconds)
        self.progress = try c.decodeIfPresent(ServerProgress.self, forKey: .progress) ?? ServerProgress()
        self.lastError = try c.decodeIfPresent(String.self, forKey: .lastError)
        self.mcpCommand = try c.decodeIfPresent(String.self, forKey: .mcpCommand)
        self.aneCacheReady = try c.decodeIfPresent(Bool.self, forKey: .aneCacheReady) ?? false
        self.aneActive = try c.decodeIfPresent(Bool.self, forKey: .aneActive) ?? false
        self.hardware = try c.decodeIfPresent(ServerHardware.self, forKey: .hardware)
    }
}

// MARK: - Apple Silicon Hardware & Calibration Contracts

struct CalibratedChipProfile: Codable, Sendable, Equatable {
    let schemaVersion: Int
    let deviceName: String
    let architecture: String
    let generation: Int
    let tier: String
    let memoryGB: Double
    let aneFormat: String
    let gpuBF16TFLOPS: Double
    let gpuQ8TFLOPS: Double
    let aneQKVTFLOPS: Double
    let aneFFNTFLOPS: Double
    let dualANESpeedup: Double
    let dualANERecommended: Bool
    let bf16QKVANEFrac: Double
    let bf16FFNANEFrac: Double
    let q8QKVANEFrac: Double
    let q8FFNANEFrac: Double
    let enable512: Bool
    let calibratedAt: Int
    let calibrationSeconds: Double

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case deviceName = "device_name"
        case architecture
        case generation
        case tier
        case memoryGB = "memory_gb"
        case aneFormat = "ane_format"
        case gpuBF16TFLOPS = "gpu_bf16_tflops"
        case gpuQ8TFLOPS = "gpu_q8_tflops"
        case aneQKVTFLOPS = "ane_qkv_tflops"
        case aneFFNTFLOPS = "ane_ffn_tflops"
        case dualANESpeedup = "dual_ane_speedup"
        case dualANERecommended = "dual_ane_recommended"
        case bf16QKVANEFrac = "bf16_qkv_ane_frac"
        case bf16FFNANEFrac = "bf16_ffn_ane_frac"
        case q8QKVANEFrac = "q8_qkv_ane_frac"
        case q8FFNANEFrac = "q8_ffn_ane_frac"
        case enable512 = "enable_512"
        case calibratedAt = "calibrated_at"
        case calibrationSeconds = "calibration_s"
    }

    var aneFormatDisplay: String {
        if aneFormat.lowercased().contains("mil") {
            return "CoreML 9 MIL"
        }
        if aneFormat.lowercased().contains("nnv7") {
            return "NNv7 SRAM-Chunked"
        }
        return aneFormat.isEmpty ? "CoreML ANE" : aneFormat
    }

    func qkvANEFraction(for mode: PrecisionMode) -> Double {
        let raw = mode == .bf16 ? bf16QKVANEFrac : q8QKVANEFrac
        return min(max(raw, 0.05), 0.95)
    }

    func ffnANEFraction(for mode: PrecisionMode) -> Double {
        let raw = mode == .bf16 ? bf16FFNANEFrac : q8FFNANEFrac
        return min(max(raw, 0.05), 0.95)
    }
}

struct DetectedChipInfo: Decodable, Sendable, Equatable {
    let deviceName: String
    let architecture: String
    let gpuFamilyNum: Int
    let generation: Int
    let tier: String
    let memoryGB: Double
    let recommendedWorkingSetGB: Double
    let hasGPUNAX: Bool
    let hasDualANE: Bool
    let prefersMIL: Bool
    let preferBF16ForNAX: Bool

    enum CodingKeys: String, CodingKey {
        case deviceName = "device_name"
        case architecture
        case gpuFamilyNum = "gpu_family_num"
        case generation
        case tier
        case memoryGB = "memory_gb"
        case recommendedWorkingSetGB = "recommended_working_set_gb"
        case hasGPUNAX = "has_gpu_nax"
        case hasDualANE = "has_dual_ane"
        case prefersMIL = "prefers_mil"
        case preferBF16ForNAX = "prefer_bf16_for_nax"
    }

    static func synthesize(
        chipName: String,
        memoryGB: Double,
        calibrated: CalibratedChipProfile?
    ) -> DetectedChipInfo {
        let name = calibrated?.deviceName.isEmpty == false ? calibrated!.deviceName : chipName
        let arch = calibrated?.architecture.isEmpty == false ? calibrated!.architecture : "arm64"
        let gen = calibrated?.generation ?? parseGeneration(from: name)
        let tier = calibrated?.tier ?? parseTier(from: name)
        let gpuFamily = gen > 0 ? (12 + gen) : 0
        let totalMem = calibrated?.memoryGB ?? memoryGB
        let hasNAX = gen >= 5 || gpuFamily >= 17
        let hasDual = gen >= 6 || gpuFamily >= 18 || tier == "ultra"
        let prefersMIL = gen >= 4 || gpuFamily >= 16

        return DetectedChipInfo(
            deviceName: name,
            architecture: arch,
            gpuFamilyNum: gpuFamily,
            generation: gen,
            tier: tier,
            memoryGB: totalMem,
            recommendedWorkingSetGB: round(totalMem * 0.75 * 10) / 10,
            hasGPUNAX: hasNAX,
            hasDualANE: hasDual,
            prefersMIL: prefersMIL,
            preferBF16ForNAX: hasNAX && totalMem >= 23.0
        )
    }

    var shortBadge: String {
        let genStr = generation > 0 ? "M\(generation)" : "Apple"
        let tierStr = tier == "base" ? "" : " \(tier.capitalized)"
        return "\(genStr)\(tierStr)"
    }

    var aneCores: Int {
        if generation >= 6 && tier == "ultra" { return 64 }
        if hasDualANE { return 32 }
        return 16
    }

    private static func parseGeneration(from name: String) -> Int {
        let lower = name.lowercased()
        for g in (1...9).reversed() {
            if lower.contains("m\(g)") { return g }
        }
        return 0
    }

    private static func parseTier(from name: String) -> String {
        let lower = name.lowercased()
        if lower.contains("ultra") { return "ultra" }
        if lower.contains("max") { return "max" }
        if lower.contains("pro") { return "pro" }
        return "base"
    }
}

struct VideoHetPolicyDTO: Decodable, Sendable, Equatable {
    let archName: String
    let chipLabel: String
    let useBF16GPU: Bool
    let aneFormat: String
    let tileSize: Int
    let cAneFFN: Int
    let cGpuFFN: Int
    let cAneQKV: Int
    let cGpuQKV: Int
    let ffnSramChunks: Int
    let aneWindowSize: Int
    let streamTextEncoderFromSSD: Bool
    let streamDitGPUFromSSD: Bool
    let estimatedAneDiskGB: Double
    let estimatedGPUWeightsGB: Double
    let dualANEStream: Bool
    let executionMode: String

    enum CodingKeys: String, CodingKey {
        case archName = "arch_name"
        case chipLabel = "chip_label"
        case useBF16GPU = "use_bf16_gpu"
        case aneFormat = "ane_format"
        case tileSize = "tile_size"
        case cAneFFN = "c_ane_ffn"
        case cGpuFFN = "c_gpu_ffn"
        case cAneQKV = "c_ane_qkv"
        case cGpuQKV = "c_gpu_qkv"
        case ffnSramChunks = "ffn_sram_chunks"
        case aneWindowSize = "ane_window_size"
        case streamTextEncoderFromSSD = "stream_text_encoder_from_ssd"
        case streamDitGPUFromSSD = "stream_dit_gpu_from_ssd"
        case estimatedAneDiskGB = "estimated_ane_disk_gb"
        case estimatedGPUWeightsGB = "estimated_gpu_weights_gb"
        case dualANEStream = "dual_ane_stream"
        case executionMode = "execution_mode"
    }

    init(
        archName: String = "minimax-h3",
        chipLabel: String = "",
        useBF16GPU: Bool = false,
        aneFormat: String = "nnv7_sram_chunked",
        tileSize: Int = 2048,
        cAneFFN: Int = 6144,
        cGpuFFN: Int = 8192,
        cAneQKV: Int = 7680,
        cGpuQKV: Int = 13824,
        ffnSramChunks: Int = 3,
        aneWindowSize: Int = 3,
        streamTextEncoderFromSSD: Bool = true,
        streamDitGPUFromSSD: Bool = false,
        estimatedAneDiskGB: Double = 7.06,
        estimatedGPUWeightsGB: Double = 13.33,
        dualANEStream: Bool = false,
        executionMode: String = "GPU Fast-Q8 + 16c ANE Ring(w=3)"
    ) {
        self.archName = archName
        self.chipLabel = chipLabel
        self.useBF16GPU = useBF16GPU
        self.aneFormat = aneFormat
        self.tileSize = tileSize
        self.cAneFFN = cAneFFN
        self.cGpuFFN = cGpuFFN
        self.cAneQKV = cAneQKV
        self.cGpuQKV = cGpuQKV
        self.ffnSramChunks = ffnSramChunks
        self.aneWindowSize = aneWindowSize
        self.streamTextEncoderFromSSD = streamTextEncoderFromSSD
        self.streamDitGPUFromSSD = streamDitGPUFromSSD
        self.estimatedAneDiskGB = estimatedAneDiskGB
        self.estimatedGPUWeightsGB = estimatedGPUWeightsGB
        self.dualANEStream = dualANEStream
        self.executionMode = executionMode
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.archName = try c.decodeIfPresent(String.self, forKey: .archName) ?? "minimax-h3"
        self.chipLabel = try c.decodeIfPresent(String.self, forKey: .chipLabel) ?? ""
        self.useBF16GPU = try c.decodeIfPresent(Bool.self, forKey: .useBF16GPU) ?? false
        self.aneFormat = try c.decodeIfPresent(String.self, forKey: .aneFormat) ?? "nnv7_sram_chunked"
        self.tileSize = try c.decodeIfPresent(Int.self, forKey: .tileSize) ?? 2048
        self.cAneFFN = try c.decodeIfPresent(Int.self, forKey: .cAneFFN) ?? 0
        self.cGpuFFN = try c.decodeIfPresent(Int.self, forKey: .cGpuFFN) ?? 14336
        self.cAneQKV = try c.decodeIfPresent(Int.self, forKey: .cAneQKV) ?? 0
        self.cGpuQKV = try c.decodeIfPresent(Int.self, forKey: .cGpuQKV) ?? 21504
        self.ffnSramChunks = try c.decodeIfPresent(Int.self, forKey: .ffnSramChunks) ?? 0
        self.aneWindowSize = try c.decodeIfPresent(Int.self, forKey: .aneWindowSize) ?? 3
        self.streamTextEncoderFromSSD = try c.decodeIfPresent(Bool.self, forKey: .streamTextEncoderFromSSD) ?? true
        self.streamDitGPUFromSSD = try c.decodeIfPresent(Bool.self, forKey: .streamDitGPUFromSSD) ?? false
        self.estimatedAneDiskGB = try c.decodeIfPresent(Double.self, forKey: .estimatedAneDiskGB) ?? 0
        self.estimatedGPUWeightsGB = try c.decodeIfPresent(Double.self, forKey: .estimatedGPUWeightsGB) ?? 0
        self.dualANEStream = try c.decodeIfPresent(Bool.self, forKey: .dualANEStream) ?? false
        self.executionMode = try c.decodeIfPresent(String.self, forKey: .executionMode) ?? ""
    }

    var ffnANEFraction: Double {
        let tot = cAneFFN + cGpuFFN
        return tot > 0 ? Double(cAneFFN) / Double(tot) : 0.0
    }

    var qkvANEFraction: Double {
        let tot = cAneQKV + cGpuQKV
        return tot > 0 ? Double(cAneQKV) / Double(tot) : 0.0
    }

    static func synthesize(for chip: DetectedChipInfo) -> VideoHetPolicyDTO {
        let isHighMem = chip.memoryGB >= 60.0
        let useBF16 = isHighMem || (chip.hasGPUNAX && chip.memoryGB >= 48.0)
        let dual = chip.hasDualANE
        let ffnAne: Int
        let qkvAne: Int
        if chip.generation >= 5 && chip.tier == "ultra" {
            ffnAne = chip.generation >= 6 ? 4096 : 2048
            qkvAne = chip.generation >= 6 ? 4096 : 3072
        } else if chip.generation >= 5 && chip.tier == "max" {
            ffnAne = 4096
            qkvAne = chip.generation >= 6 ? 5632 : 4096
        } else if chip.generation == 4 && chip.tier == "base" {
            ffnAne = 12288
            qkvAne = 16384
        } else {
            ffnAne = 6144
            qkvAne = 7680
        }
        let win = isHighMem ? 50 : (chip.memoryGB >= 24.0 ? 3 : 2)
        let gpuTag = (chip.hasGPUNAX ? "GPU-NAX" : "GPU") + (useBF16 ? " BF16" : " Fast-Q8")
        let aneTag = dual ? "\(chip.aneCores)c Dual-ANE" : "16c ANE"
        let resTag = win >= 50 ? "Resident" : "Ring(w=\(win))"
        return VideoHetPolicyDTO(
            archName: "minimax-h3",
            chipLabel: chip.deviceName,
            useBF16GPU: useBF16,
            aneFormat: chip.prefersMIL ? "mlprogram_sram_chunked" : "nnv7_sram_chunked",
            tileSize: 2048,
            cAneFFN: ffnAne,
            cGpuFFN: 14336 - ffnAne,
            cAneQKV: qkvAne,
            cGpuQKV: 21504 - qkvAne,
            ffnSramChunks: ffnAne / 2048,
            aneWindowSize: win,
            streamTextEncoderFromSSD: chip.memoryGB < 96.0,
            streamDitGPUFromSSD: chip.memoryGB < 20.0 && chip.generation <= 3,
            estimatedAneDiskGB: 7.06,
            estimatedGPUWeightsGB: useBF16 ? 24.5 : 13.33,
            dualANEStream: dual,
            executionMode: "\(gpuTag) + \(aneTag) \(resTag)"
        )
    }
}

struct HardwareAPIResponse: Decodable, Sendable, Equatable {
    let chip: DetectedChipInfo?
    let chipLabel: String?
    let calibrated: CalibratedChipProfile?
    let videoPolicy: VideoHetPolicyDTO?
    let status: ServerStatusResponse?

    enum CodingKeys: String, CodingKey {
        case chip
        case chipLabel = "chip_label"
        case calibrated
        case videoPolicy = "video_policy"
        case status
    }
}

struct CalibrateAPIResponse: Decodable, Sendable, Equatable {
    let ok: Bool
    let profile: CalibratedChipProfile?
}

// MARK: - Model Registry Contracts

struct ModelSizeSpec: Decodable, Sendable, Equatable, Hashable {
    let width: Int
    let height: Int

    var label: String { "\(width)x\(height)" }
}

struct QualityPresetSpec: Decodable, Sendable, Equatable, Identifiable {
    let id: String
    let label: String
    let description: String
    let computeSteps: [Int]
    let totalSteps: Int

    enum CodingKeys: String, CodingKey {
        case id, label, description
        case computeSteps = "compute_steps"
        case totalSteps = "total_steps"
    }

    init(
        id: String,
        label: String,
        description: String = "",
        computeSteps: [Int] = [],
        totalSteps: Int = 8
    ) {
        self.id = id
        self.label = label
        self.description = description
        self.computeSteps = computeSteps
        self.totalSteps = totalSteps
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(String.self, forKey: .id)
        self.label = try c.decodeIfPresent(String.self, forKey: .label) ?? id.capitalized
        self.description = try c.decodeIfPresent(String.self, forKey: .description) ?? ""
        self.computeSteps = try c.decodeIfPresent([Int].self, forKey: .computeSteps) ?? []
        self.totalSteps = try c.decodeIfPresent(Int.self, forKey: .totalSteps) ?? computeSteps.count
    }
}

enum ANECacheStatus: String, Sendable, Equatable {
    case mil = "MIL"
    case nnv7 = "NNv7"
    case notCompiled = "Not Compiled"
    case gpuOnly = "Metal GPU"

    var isReady: Bool {
        self == .mil || self == .nnv7
    }

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .mil: return "MIL"
        case .nnv7: return "NNv7"
        case .notCompiled: return lang.tr("未编译", "Not Compiled")
        case .gpuOnly: return lang.tr("纯 GPU", "Metal GPU")
        }
    }
}

struct ModelRecord: Decodable, Sendable, Equatable, Identifiable {
    let id: String
    let name: String
    let tagline: String
    let hfRepo: String
    let parameters: String
    let downloaded: Bool
    let modelSource: String?
    let modelPath: String?
    let active: Bool
    let defaultWidth: Int
    let defaultHeight: Int
    let supportedSizes: [ModelSizeSpec]
    let defaultPreset: String
    let presets: [QualityPresetSpec]
    let optimizations: [String]
    let capabilities: [String]
    let modality: String
    var aneCacheStatus: ANECacheStatus

    enum CodingKeys: String, CodingKey {
        case id, name, tagline
        case hfRepo = "hf_repo"
        case parameters, downloaded
        case modelSource = "model_source"
        case modelPath = "model_path"
        case active
        case defaultWidth = "default_width"
        case defaultHeight = "default_height"
        case supportedSizes = "supported_sizes"
        case defaultPreset = "default_preset"
        case presets, optimizations, capabilities, modality
    }

    init(
        id: String,
        name: String,
        tagline: String,
        hfRepo: String,
        parameters: String,
        downloaded: Bool,
        modelSource: String? = nil,
        modelPath: String? = nil,
        active: Bool,
        defaultWidth: Int = 768,
        defaultHeight: Int = 768,
        supportedSizes: [ModelSizeSpec] = [
            ModelSizeSpec(width: 512, height: 512),
            ModelSizeSpec(width: 768, height: 768),
            ModelSizeSpec(width: 1024, height: 1024)
        ],
        defaultPreset: String = "balanced",
        presets: [QualityPresetSpec] = [],
        optimizations: [String] = [],
        capabilities: [String] = ["txt2img"],
        modality: String = "image",
        aneCacheStatus: ANECacheStatus = .notCompiled
    ) {
        self.id = id
        self.name = name
        self.tagline = tagline
        self.hfRepo = hfRepo
        self.parameters = parameters
        self.downloaded = downloaded
        self.modelSource = modelSource
        self.modelPath = modelPath
        self.active = active
        self.defaultWidth = defaultWidth
        self.defaultHeight = defaultHeight
        self.supportedSizes = supportedSizes
        self.defaultPreset = defaultPreset
        self.presets = presets
        self.optimizations = optimizations
        self.capabilities = capabilities
        self.modality = modality
        self.aneCacheStatus = aneCacheStatus
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(String.self, forKey: .id)
        self.name = try c.decodeIfPresent(String.self, forKey: .name) ?? id
        self.tagline = try c.decodeIfPresent(String.self, forKey: .tagline) ?? ""
        self.hfRepo = try c.decodeIfPresent(String.self, forKey: .hfRepo) ?? ""
        self.parameters = try c.decodeIfPresent(String.self, forKey: .parameters) ?? ""
        self.downloaded = try c.decodeIfPresent(Bool.self, forKey: .downloaded) ?? false
        self.modelSource = try c.decodeIfPresent(String.self, forKey: .modelSource)
        self.modelPath = try c.decodeIfPresent(String.self, forKey: .modelPath)
        self.active = try c.decodeIfPresent(Bool.self, forKey: .active) ?? false
        self.defaultWidth = try c.decodeIfPresent(Int.self, forKey: .defaultWidth) ?? 768
        self.defaultHeight = try c.decodeIfPresent(Int.self, forKey: .defaultHeight) ?? 768
        self.supportedSizes = try c.decodeIfPresent([ModelSizeSpec].self, forKey: .supportedSizes) ?? []
        self.defaultPreset = try c.decodeIfPresent(String.self, forKey: .defaultPreset) ?? "balanced"
        self.presets = try c.decodeIfPresent([QualityPresetSpec].self, forKey: .presets) ?? []
        self.optimizations = try c.decodeIfPresent([String].self, forKey: .optimizations) ?? []
        let defaultCaps: [String]
        if self.id == "qwen-image-2.1-turbo" {
            defaultCaps = ["txt2img", "edit", "inpaint", "auto_mask", "multi_ref"]
        } else if self.id == "minimax-h3-turbo" {
            defaultCaps = ["txt2vid", "audio_video"]
        } else {
            defaultCaps = ["txt2img"]
        }
        self.capabilities = try c.decodeIfPresent([String].self, forKey: .capabilities) ?? defaultCaps
        self.modality = try c.decodeIfPresent(String.self, forKey: .modality) ?? (self.id == "minimax-h3-turbo" ? "video" : "image")
        self.aneCacheStatus = .notCompiled
    }

    var supportsEdit: Bool {
        capabilities.contains("edit")
    }

    var isVideoModel: Bool {
        modality == "video" || capabilities.contains("txt2vid")
    }

    var diskStatusLabel: String { diskStatusLabel(in: .en) }

    func diskStatusLabel(in lang: AppLanguage) -> String {
        guard downloaded else { return lang.tr("未下载", "Missing") }
        switch (modelSource ?? "").lowercased() {
        case "hf_cache": return lang.tr("HF 缓存", "HF Cache")
        case "custom": return lang.tr("自定义", "Custom")
        default: return lang.tr("本地", "Local")
        }
    }

    func localizedTagline(in lang: AppLanguage) -> String {
        guard lang.isChinese else { return tagline }
        switch id {
        case "z-image-turbo":
            return "6B DiT — 4 步原生中英双语生图，适配 16 / 36 GB 内存。"
        case "qwen-image-2.1-turbo":
            return "7B DiT — 写实质感、建筑材质与精准中英文字体排版。"
        case "minimax-h3-turbo":
            return "33.1B 音画一体 DiT — 电影级 960×544 视频 + 32 kHz 立体声，官方 Sol-H3-VAE 无缝解码。"
        case "flux1-schnell-turbo":
            return "12B MMDiT — 2 步极速草图与 4 步高速整流生成。"
        default:
            return tagline
        }
    }

    var shortName: String {
        switch id {
        case "z-image-turbo": return "Z-Image-Turbo"
        case "qwen-image-2.1-turbo": return "Qwen-Image-2.1"
        case "minimax-h3-turbo": return "MiniMax-H3"
        case "flux1-schnell-turbo": return "FLUX.1-schnell"
        default: return name
        }
    }
}

struct ModelsAPIResponse: Decodable, Sendable {
    let models: [ModelRecord]
    let status: ServerStatusResponse?
}

// MARK: - Generation & Gallery Contracts

struct GenerationTelemetry: Codable, Sendable, Equatable {
    let textEncodeSeconds: Double
    let ditSeconds: Double
    let vaeSeconds: Double
    let totalSeconds: Double
    let peakMemoryGB: Double
    let computedSteps: Int
    let totalSteps: Int
    let perStepSeconds: [Double]
    let backend: String?
    let vaeEncodeSeconds: Double
    let prefixCacheSeconds: Double
    let prefixCacheHit: Bool
    let audioVAESeconds: Double

    enum CodingKeys: String, CodingKey {
        case textEncodeSeconds = "text_encode_s"
        case ditSeconds = "dit_s"
        case vaeSeconds = "vae_s"
        case totalSeconds = "total_s"
        case peakMemoryGB = "peak_memory_gb"
        case computedSteps = "computed_steps"
        case totalSteps = "total_steps"
        case perStepSeconds = "per_step_s"
        case backend
        case vaeEncodeSeconds = "vae_encode_s"
        case prefixCacheSeconds = "prefix_cache_s"
        case prefixCacheHit = "prefix_cache_hit"
        case audioVAESeconds = "audio_vae_s"
    }

    init(
        textEncodeSeconds: Double = 0,
        ditSeconds: Double = 0,
        vaeSeconds: Double = 0,
        totalSeconds: Double = 0,
        peakMemoryGB: Double = 0,
        computedSteps: Int = 0,
        totalSteps: Int = 0,
        perStepSeconds: [Double] = [],
        backend: String? = nil,
        vaeEncodeSeconds: Double = 0,
        prefixCacheSeconds: Double = 0,
        prefixCacheHit: Bool = false,
        audioVAESeconds: Double = 0
    ) {
        self.textEncodeSeconds = textEncodeSeconds
        self.ditSeconds = ditSeconds
        self.vaeSeconds = vaeSeconds
        self.totalSeconds = totalSeconds
        self.peakMemoryGB = peakMemoryGB
        self.computedSteps = computedSteps
        self.totalSteps = totalSteps
        self.perStepSeconds = perStepSeconds
        self.backend = backend
        self.vaeEncodeSeconds = vaeEncodeSeconds
        self.prefixCacheSeconds = prefixCacheSeconds
        self.prefixCacheHit = prefixCacheHit
        self.audioVAESeconds = audioVAESeconds
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.textEncodeSeconds = try c.decodeIfPresent(Double.self, forKey: .textEncodeSeconds) ?? 0
        self.ditSeconds = try c.decodeIfPresent(Double.self, forKey: .ditSeconds) ?? 0
        self.vaeSeconds = try c.decodeIfPresent(Double.self, forKey: .vaeSeconds) ?? 0
        self.totalSeconds = try c.decodeIfPresent(Double.self, forKey: .totalSeconds) ?? 0
        self.peakMemoryGB = try c.decodeIfPresent(Double.self, forKey: .peakMemoryGB) ?? 0
        self.computedSteps = try c.decodeIfPresent(Int.self, forKey: .computedSteps) ?? 0
        self.totalSteps = try c.decodeIfPresent(Int.self, forKey: .totalSteps) ?? 0
        self.perStepSeconds = try c.decodeIfPresent([Double].self, forKey: .perStepSeconds) ?? []
        self.backend = try c.decodeIfPresent(String.self, forKey: .backend)
        self.vaeEncodeSeconds = try c.decodeIfPresent(Double.self, forKey: .vaeEncodeSeconds) ?? 0
        self.prefixCacheSeconds = try c.decodeIfPresent(Double.self, forKey: .prefixCacheSeconds) ?? 0
        self.prefixCacheHit = try c.decodeIfPresent(Bool.self, forKey: .prefixCacheHit) ?? false
        self.audioVAESeconds = try c.decodeIfPresent(Double.self, forKey: .audioVAESeconds) ?? 0
    }

    var backendLabel: String {
        if let backend, !backend.isEmpty {
            return backend
        }
        return "Metal GPU + ANE"
    }
}

struct GalleryItem: Codable, Sendable, Equatable, Identifiable {
    let id: String
    let filename: String
    let url: String
    let createdAt: Int64
    let modelID: String
    let presetID: String
    let prompt: String
    let width: Int
    let height: Int
    let seed: Int
    let telemetry: GenerationTelemetry
    let mode: String?
    let sourceImageID: String?
    let beforeFilename: String?
    let beforeURL: String?
    let maskUsed: Bool?
    let strength: Double?
    let rewrittenPrompt: String?
    let mediaType: String?
    let posterFilename: String?
    let posterURL: String?
    let numFrames: Int?
    let fps: Int?
    let durationSeconds: Double?
    let hasAudio: Bool?
    let audioSampleRate: Int?
    let audioPrompt: String?
    var localFilePath: String?
    var localPosterPath: String?

    enum CodingKeys: String, CodingKey {
        case id, filename, url
        case createdAt = "created_at"
        case modelID = "model_id"
        case presetID = "preset_id"
        case prompt, width, height, seed, telemetry, mode
        case sourceImageID = "source_image_id"
        case beforeFilename = "before_filename"
        case beforeURL = "before_url"
        case maskUsed = "mask_used"
        case strength
        case rewrittenPrompt = "rewritten_prompt"
        case mediaType = "media_type"
        case posterFilename = "poster_filename"
        case posterURL = "poster_url"
        case numFrames = "num_frames"
        case fps
        case durationSeconds = "duration_s"
        case hasAudio = "has_audio"
        case audioSampleRate = "audio_sample_rate"
        case audioPrompt = "audio_prompt"
    }

    init(
        id: String,
        filename: String,
        url: String,
        createdAt: Int64,
        modelID: String,
        presetID: String,
        prompt: String,
        width: Int,
        height: Int,
        seed: Int,
        telemetry: GenerationTelemetry,
        mode: String? = nil,
        sourceImageID: String? = nil,
        beforeFilename: String? = nil,
        beforeURL: String? = nil,
        maskUsed: Bool? = nil,
        strength: Double? = nil,
        rewrittenPrompt: String? = nil,
        mediaType: String? = nil,
        posterFilename: String? = nil,
        posterURL: String? = nil,
        numFrames: Int? = nil,
        fps: Int? = nil,
        durationSeconds: Double? = nil,
        hasAudio: Bool? = nil,
        audioSampleRate: Int? = nil,
        audioPrompt: String? = nil,
        localFilePath: String? = nil,
        localPosterPath: String? = nil
    ) {
        self.id = id
        self.filename = filename
        self.url = url
        self.createdAt = createdAt
        self.modelID = modelID
        self.presetID = presetID
        self.prompt = prompt
        self.width = width
        self.height = height
        self.seed = seed
        self.telemetry = telemetry
        self.mode = mode
        self.sourceImageID = sourceImageID
        self.beforeFilename = beforeFilename
        self.beforeURL = beforeURL
        self.maskUsed = maskUsed
        self.strength = strength
        self.rewrittenPrompt = rewrittenPrompt
        self.mediaType = mediaType
        self.posterFilename = posterFilename
        self.posterURL = posterURL
        self.numFrames = numFrames
        self.fps = fps
        self.durationSeconds = durationSeconds
        self.hasAudio = hasAudio
        self.audioSampleRate = audioSampleRate
        self.audioPrompt = audioPrompt
        self.localFilePath = localFilePath
        self.localPosterPath = localPosterPath
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(String.self, forKey: .id)
        self.filename = try c.decodeIfPresent(String.self, forKey: .filename) ?? "\(id).png"
        self.url = try c.decodeIfPresent(String.self, forKey: .url) ?? "/outputs/\(id).png"
        self.createdAt = try c.decodeIfPresent(Int64.self, forKey: .createdAt) ?? 0
        self.modelID = try c.decodeIfPresent(String.self, forKey: .modelID) ?? "qwen-image-2.1-turbo"
        self.presetID = try c.decodeIfPresent(String.self, forKey: .presetID) ?? "balanced"
        self.prompt = try c.decodeIfPresent(String.self, forKey: .prompt) ?? ""
        self.width = try c.decodeIfPresent(Int.self, forKey: .width) ?? 768
        self.height = try c.decodeIfPresent(Int.self, forKey: .height) ?? 768
        self.seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 0
        self.telemetry = try c.decodeIfPresent(GenerationTelemetry.self, forKey: .telemetry) ?? GenerationTelemetry()
        self.mode = try c.decodeIfPresent(String.self, forKey: .mode)
        self.sourceImageID = try c.decodeIfPresent(String.self, forKey: .sourceImageID)
        self.beforeFilename = try c.decodeIfPresent(String.self, forKey: .beforeFilename)
        self.beforeURL = try c.decodeIfPresent(String.self, forKey: .beforeURL)
        self.maskUsed = try c.decodeIfPresent(Bool.self, forKey: .maskUsed)
        self.strength = try c.decodeIfPresent(Double.self, forKey: .strength)
        self.rewrittenPrompt = try c.decodeIfPresent(String.self, forKey: .rewrittenPrompt)
        self.mediaType = try c.decodeIfPresent(String.self, forKey: .mediaType)
        self.posterFilename = try c.decodeIfPresent(String.self, forKey: .posterFilename)
        self.posterURL = try c.decodeIfPresent(String.self, forKey: .posterURL)
        self.numFrames = try c.decodeIfPresent(Int.self, forKey: .numFrames)
        self.fps = try c.decodeIfPresent(Int.self, forKey: .fps)
        self.durationSeconds = try c.decodeIfPresent(Double.self, forKey: .durationSeconds)
        self.hasAudio = try c.decodeIfPresent(Bool.self, forKey: .hasAudio)
        self.audioSampleRate = try c.decodeIfPresent(Int.self, forKey: .audioSampleRate)
        self.audioPrompt = try c.decodeIfPresent(String.self, forKey: .audioPrompt)
        self.localFilePath = nil
        self.localPosterPath = nil
    }

    var isVideo: Bool {
        if let mt = mediaType?.lowercased(), mt == "video" { return true }
        return filename.lowercased().hasSuffix(".mp4")
    }

    var isEditResult: Bool {
        guard let m = mode?.lowercased() else { return false }
        return m == "edit" || m == "inpaint"
    }

    var modelDisplayName: String {
        switch modelID {
        case "z-image-turbo": return "Z-Image-Turbo"
        case "qwen-image-2.1-turbo": return "Qwen-Image-2.1"
        case "minimax-h3-turbo": return "MiniMax-H3"
        case "flux1-schnell-turbo": return "FLUX.1-schnell"
        default: return modelID
        }
    }

    var resolutionLabel: String { "\(width)x\(height)" }

    var aspectRatio: Double {
        guard height > 0 else { return 1.0 }
        return min(max(Double(width) / Double(height), 0.52), 2.1)
    }

    func humanReadableTitle(in lang: AppLanguage) -> String {
        let clean = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !clean.isEmpty { return clean }
        return "\(modelDisplayName) · \(resolutionLabel)"
    }

    func localMediaURL(repoRoot: URL?) -> URL? {
        let fm = FileManager.default
        if let path = localFilePath, fm.fileExists(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        if let repoRoot {
            let candidate = repoRoot.appendingPathComponent("outputs").appendingPathComponent(filename)
            if fm.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        return nil
    }

    func localBeforeURL(repoRoot: URL?) -> URL? {
        guard let repoRoot else { return nil }
        let fm = FileManager.default
        let outputsDir = repoRoot.appendingPathComponent("outputs")
        if let bf = beforeFilename, !bf.isEmpty {
            let cand = outputsDir.appendingPathComponent(bf)
            if fm.fileExists(atPath: cand.path) {
                return cand
            }
        }
        let implicitBefore = outputsDir.appendingPathComponent("\(id).before.png")
        if fm.fileExists(atPath: implicitBefore.path) {
            return implicitBefore
        }
        if let sid = sourceImageID, !sid.isEmpty {
            let cand = outputsDir.appendingPathComponent("\(sid).png")
            if fm.fileExists(atPath: cand.path) {
                return cand
            }
        }
        return nil
    }

    var createdDate: Date? {
        guard createdAt > 0 else { return nil }
        return Date(timeIntervalSince1970: Double(createdAt) / 1000.0)
    }
}

struct GalleryAPIResponse: Decodable, Sendable {
    let items: [GalleryItem]
}

struct GenerateRequestBody: Encodable, Sendable {
    let prompt: String
    let modelID: String
    let presetID: String
    let width: Int
    let height: Int
    let seed: Int?

    enum CodingKeys: String, CodingKey {
        case prompt
        case modelID = "model_id"
        case presetID = "preset_id"
        case width, height, seed
    }
}

struct GenerateVideoRequestBody: Encodable, Sendable {
    let prompt: String
    let audioPrompt: String?
    let modelID: String
    let presetID: String
    let width: Int
    let height: Int
    let numFrames: Int
    let fps: Int
    let seed: Int?

    enum CodingKeys: String, CodingKey {
        case prompt
        case audioPrompt = "audio_prompt"
        case modelID = "model_id"
        case presetID = "preset_id"
        case width, height
        case numFrames = "num_frames"
        case fps, seed
    }
}

struct LoadModelRequestBody: Encodable, Sendable {
    let modelID: String

    enum CodingKeys: String, CodingKey {
        case modelID = "model_id"
    }
}

struct EditImageRequestBody: Encodable, Sendable {
    let prompt: String
    let sourceImageBase64: String?
    let sourceImageID: String?
    let referenceImagesBase64: [String]
    let maskImageBase64: String?
    let maskFeather: Int
    let strength: Double
    let modelID: String
    let presetID: String
    let width: Int?
    let height: Int?
    let seed: Int?

    enum CodingKeys: String, CodingKey {
        case prompt
        case sourceImageBase64 = "source_image_b64"
        case sourceImageID = "source_image_id"
        case referenceImagesBase64 = "reference_images_b64"
        case maskImageBase64 = "mask_image_b64"
        case maskFeather = "mask_feather"
        case strength
        case modelID = "model_id"
        case presetID = "preset_id"
        case width, height, seed
    }
}

struct AutoMaskRequestBody: Encodable, Sendable {
    let query: String
    let sourceImageBase64: String?
    let sourceImageID: String?
    let modelID: String
    let width: Int
    let height: Int

    enum CodingKeys: String, CodingKey {
        case query
        case sourceImageBase64 = "source_image_b64"
        case sourceImageID = "source_image_id"
        case modelID = "model_id"
        case width, height
    }
}

struct AutoMaskAPIResponse: Decodable, Sendable {
    let ok: Bool
    let query: String
    let bbox: [Double]
    let maskBase64: String
    let width: Int
    let height: Int
    let elapsedSeconds: Double

    enum CodingKeys: String, CodingKey {
        case ok, query, bbox
        case maskBase64 = "mask_b64"
        case width, height
        case elapsedSeconds = "elapsed_s"
    }
}

struct EnhancePromptRequestBody: Encodable, Sendable {
    let prompt: String
    let sourceImageBase64: String?
    let sourceImageID: String?
    let referenceImagesBase64: [String]
    let maskImageBase64: String?
    let modelID: String

    enum CodingKeys: String, CodingKey {
        case prompt
        case sourceImageBase64 = "source_image_b64"
        case sourceImageID = "source_image_id"
        case referenceImagesBase64 = "reference_images_b64"
        case maskImageBase64 = "mask_image_b64"
        case modelID = "model_id"
    }
}

struct EnhancePromptAPIResponse: Decodable, Sendable {
    let ok: Bool
    let originalPrompt: String
    let rewrittenPrompt: String
    let elapsedSeconds: Double

    enum CodingKeys: String, CodingKey {
        case ok
        case originalPrompt = "original_prompt"
        case rewrittenPrompt = "rewritten_prompt"
        case elapsedSeconds = "elapsed_s"
    }
}

// MARK: - Offline Local Repo, Chip Profile, Models & Gallery Discovery

enum LocalRepoDiscovery {
    static func resolveRepoRoot() -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = []

        if let envRoot = ProcessInfo.processInfo.environment["MLX_HET_TURBO_ROOT"], !envRoot.isEmpty {
            candidates.append(URL(fileURLWithPath: envRoot))
        }

        // Walk upward from current executable (supports .../macos/MLXHetTurboApp/build/MLX Het Turbo.app/Contents/MacOS/...)
        var cursor = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL.deletingLastPathComponent()
        for _ in 0..<8 {
            candidates.append(cursor)
            let parent = cursor.deletingLastPathComponent()
            if parent.path == cursor.path { break }
            cursor = parent
        }

        candidates.append(URL(fileURLWithPath: fm.currentDirectoryPath))
        let home = fm.homeDirectoryForCurrentUser
        candidates.append(home.appendingPathComponent("mlx-het-turbo"))
        candidates.append(managedRuntimeRoot())
        candidates.append(home.appendingPathComponent("Library/Application Support/MLXHetTurbo/workspace", isDirectory: true))
        candidates.append(home.appendingPathComponent("Projects/mlx-het-turbo"))
        candidates.append(home.appendingPathComponent("Developer/mlx-het-turbo"))
        candidates.append(home.appendingPathComponent("code/mlx-het-turbo"))
        candidates.append(home.appendingPathComponent("Desktop/mlx-het-turbo"))

        // Reject stale older checkouts that predate Picavinci's `--no-preload` and `download-model` CLI contract!
        func isCompatibleWorkspace(_ dir: URL) -> Bool {
            let pyproject = dir.appendingPathComponent("pyproject.toml")
            let cliFile = dir.appendingPathComponent("src/mlx_het_turbo/cli.py")
            guard fm.fileExists(atPath: pyproject.path),
                  let cliText = try? String(contentsOf: cliFile, encoding: .utf8) else {
                return false
            }
            return cliText.contains("--no-preload") && cliText.contains("download-model")
        }

        // Prefer a compatible workspace that has a COMPLETE .venv (both python AND installed mlx-het-turbo entry point!)
        for dir in candidates {
            let venvPy = dir.appendingPathComponent(".venv/bin/python")
            let venvCLI = dir.appendingPathComponent(".venv/bin/mlx-het-turbo")
            if isCompatibleWorkspace(dir)
                && fm.isExecutableFile(atPath: venvPy.path)
                && fm.isExecutableFile(atPath: venvCLI.path) {
                return dir.standardizedFileURL
            }
        }
        for dir in candidates {
            if isCompatibleWorkspace(dir) {
                return dir.standardizedFileURL
            }
        }
        return nil
    }

    /// Standard space-free user-writable managed runtime workspace for standalone DMG users (no manual git clone needed).
    static func managedRuntimeRoot() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".picavinci/runtime", isDirectory: true)
    }

    static func chipProfileURL() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/mlx-het-turbo/chip_profile.json")
    }

    static func readCalibratedProfile() -> CalibratedChipProfile? {
        let url = chipProfileURL()
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(CalibratedChipProfile.self, from: data)
    }

    static func resolveMCPCommand(repoRoot: URL?) -> String {
        let fm = FileManager.default
        if let repoRoot {
            let venvBin = repoRoot.appendingPathComponent(".venv/bin/mlx-het-turbo")
            if fm.isExecutableFile(atPath: venvBin.path) {
                return venvBin.path
            }
        }
        return "mlx-het-turbo"
    }

    static func detectANECacheStatus(for modelID: String, repoRoot: URL?) -> ANECacheStatus {
        guard let repoRoot else {
            return modelID == "flux1-schnell-turbo" ? .gpuOnly : .notCompiled
        }
        let fm = FileManager.default
        let cacheSubdir: String
        switch modelID {
        case "qwen-image-2.1-turbo":
            cacheSubdir = "models/Qwen-Image-2.1-Turbo-ane-int8"
        case "z-image-turbo":
            cacheSubdir = "models/z-image-turbo-ane-int8"
        case "minimax-h3-turbo":
            let h3Root = repoRoot.appendingPathComponent("models/MiniMax-H3-int8")
            if let subdirs = try? fm.contentsOfDirectory(at: h3Root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
                for sub in subdirs where sub.lastPathComponent.hasPrefix("MiniMax-H3-ane-int8") {
                    let f0 = sub.appendingPathComponent("ffn_00.mlmodelc")
                    if fm.fileExists(atPath: f0.path) {
                        if fm.fileExists(atPath: f0.appendingPathComponent("model.mil").path) {
                            return .mil
                        }
                        return .nnv7
                    }
                }
            }
            return .notCompiled
        case "flux1-schnell-turbo":
            return .gpuOnly
        default:
            return .notCompiled
        }

        let dir = repoRoot.appendingPathComponent(cacheSubdir)
        guard let entries = try? fm.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else {
            return .notCompiled
        }

        let compiled = entries.filter { $0.pathExtension == "mlmodelc" }
        guard !compiled.isEmpty else { return .notCompiled }

        // Check first compiled package for CoreML 9 MIL vs NNv7 Espresso net
        for pkg in compiled.prefix(4) {
            if fm.fileExists(atPath: pkg.appendingPathComponent("model.mil").path) {
                return .mil
            }
            if fm.fileExists(atPath: pkg.appendingPathComponent("model.espresso.net").path) {
                return .nnv7
            }
        }
        return .nnv7
    }

    static func hfHubCacheDir() -> URL {
        let env = ProcessInfo.processInfo.environment
        if let hub = env["HUGGINGFACE_HUB_CACHE"], !hub.isEmpty {
            return URL(fileURLWithPath: (hub as NSString).expandingTildeInPath)
        }
        if let hfHome = env["HF_HOME"], !hfHome.isEmpty {
            return URL(fileURLWithPath: (hfHome as NSString).expandingTildeInPath).appendingPathComponent("hub")
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub")
    }

    private static func componentWeightsComplete(_ compDir: URL) -> Bool {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: compDir.path, isDirectory: &isDir), isDir.boolValue else {
            return false
        }
        let indexURL = compDir.appendingPathComponent("model.safetensors.index.json")
        if fm.fileExists(atPath: indexURL.path),
           let data = try? Data(contentsOf: indexURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let weightMap = obj["weight_map"] as? [String: String],
           !weightMap.isEmpty {
            let shards = Set(weightMap.values)
            for shard in shards {
                let shardURL = compDir.appendingPathComponent(shard)
                let resolved = shardURL.resolvingSymlinksInPath()
                guard let attrs = try? fm.attributesOfItem(atPath: resolved.path),
                      let sz = attrs[.size] as? NSNumber,
                      sz.int64Value > 0 else {
                    return false
                }
            }
            return true
        }
        guard let entries = try? fm.contentsOfDirectory(at: compDir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else {
            return false
        }
        var hasSafetensors = false
        for entry in entries {
            if entry.lastPathComponent.hasSuffix(".incomplete") {
                return false
            }
            if entry.pathExtension == "safetensors" {
                let resolved = entry.resolvingSymlinksInPath()
                if let attrs = try? fm.attributesOfItem(atPath: resolved.path),
                   let sz = attrs[.size] as? NSNumber,
                   sz.int64Value > 0 {
                    hasSafetensors = true
                }
            }
        }
        return hasSafetensors
    }

    private static func looksLikeModelSnapshot(_ dir: URL) -> Bool {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else {
            return false
        }
        // 1. Split Comfy/MiniMax-H3 layout (`diffusion_models` + `vae` + `text_encoders`)
        var dmIsDir: ObjCBool = false
        if fm.fileExists(atPath: dir.appendingPathComponent("diffusion_models").path, isDirectory: &dmIsDir), dmIsDir.boolValue {
            return componentWeightsComplete(dir.appendingPathComponent("diffusion_models"))
                && componentWeightsComplete(dir.appendingPathComponent("vae"))
                && componentWeightsComplete(dir.appendingPathComponent("text_encoders"))
        }
        // 2. Standard mflux / Diffusers layout (`transformer` + `vae` + `text_encoder[_2]`)
        let diffusersMarkers = ["transformer", "vae", "text_encoder", "text_encoder_2", "tokenizer"]
        let isDiffusers = diffusersMarkers.contains { marker in
            var mDir: ObjCBool = false
            return fm.fileExists(atPath: dir.appendingPathComponent(marker).path, isDirectory: &mDir) && mDir.boolValue
        }
        if isDiffusers {
            let hasTE = componentWeightsComplete(dir.appendingPathComponent("text_encoder"))
                || componentWeightsComplete(dir.appendingPathComponent("text_encoder_2"))
            return componentWeightsComplete(dir.appendingPathComponent("transformer"))
                && componentWeightsComplete(dir.appendingPathComponent("vae"))
                && hasTE
        }
        return componentWeightsComplete(dir)
    }

    static func resolveModelLocation(
        localDir: String,
        hfRepo: String,
        repoRoot: URL?,
        customModelsDir: String?
    ) -> (path: String?, source: String) {
        let fm = FileManager.default
        if let repoRoot {
            let localPath = repoRoot.appendingPathComponent("models").appendingPathComponent(localDir)
            if looksLikeModelSnapshot(localPath) {
                return (localPath.path, "local")
            }
        }

        let repoLeaf = hfRepo.split(separator: "/").last.map(String.init) ?? ""
        var customRoots: [String] = []
        if let customModelsDir, !customModelsDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            customRoots.append(customModelsDir)
        }
        if let envCustom = ProcessInfo.processInfo.environment["MLX_HET_TURBO_MODELS_DIR"], !envCustom.isEmpty {
            customRoots.append(contentsOf: envCustom.split(separator: ":").map(String.init))
        }
        let legacyModels = fm.homeDirectoryForCurrentUser.appendingPathComponent("mlx-het-turbo/models").path
        if fm.fileExists(atPath: legacyModels), !customRoots.contains(legacyModels) {
            customRoots.append(legacyModels)
        }
        for rawRoot in customRoots {
            let expanded = (rawRoot.trimmingCharacters(in: .whitespacesAndNewlines) as NSString).expandingTildeInPath
            let base = URL(fileURLWithPath: expanded)
            var candidates: [URL] = [base.appendingPathComponent(localDir)]
            if !repoLeaf.isEmpty && repoLeaf != localDir {
                candidates.append(base.appendingPathComponent(repoLeaf))
            }
            if base.lastPathComponent == localDir || (!repoLeaf.isEmpty && base.lastPathComponent == repoLeaf) {
                candidates.append(base)
            }
            for cand in candidates where looksLikeModelSnapshot(cand) {
                return (cand.path, "custom")
            }
        }

        if hfRepo.contains("/") {
            let cacheFolder = "models--" + hfRepo.replacingOccurrences(of: "/", with: "--")
            let repoCache = hfHubCacheDir().appendingPathComponent(cacheFolder)
            let snapshotsDir = repoCache.appendingPathComponent("snapshots")
            let refMain = repoCache.appendingPathComponent("refs/main")
            if let revRaw = try? String(contentsOf: refMain, encoding: .utf8) {
                let rev = revRaw.trimmingCharacters(in: .whitespacesAndNewlines)
                if !rev.isEmpty {
                    let snap = snapshotsDir.appendingPathComponent(rev)
                    if looksLikeModelSnapshot(snap) {
                        return (snap.path, "hf_cache")
                    }
                }
            }
            if let snaps = try? fm.contentsOfDirectory(
                at: snapshotsDir,
                includingPropertiesForKeys: [.contentModificationDateKey],
                options: [.skipsHiddenFiles]
            ) {
                let sorted = snaps.sorted { lhs, rhs in
                    let lDate = (try? lhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    let rDate = (try? rhs.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    return lDate > rDate
                }
                for snap in sorted where looksLikeModelSnapshot(snap) {
                    return (snap.path, "hf_cache")
                }
            }
        }

        return (nil, "missing")
    }

    static func scanLocalModels(
        repoRoot: URL?,
        activeModelID: String? = nil,
        customModelsDir: String? = nil
    ) -> [ModelRecord] {
        let zLoc = resolveModelLocation(
            localDir: "z-image-turbo-mflux-q8",
            hfRepo: "mflux-community/z-image-turbo-mflux-q8",
            repoRoot: repoRoot,
            customModelsDir: customModelsDir
        )
        let qLoc = resolveModelLocation(
            localDir: "Qwen-Image-2.1-Turbo-mflux-8bit",
            hfRepo: "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit",
            repoRoot: repoRoot,
            customModelsDir: customModelsDir
        )
        let fLoc = resolveModelLocation(
            localDir: "flux1-schnell-mflux-q8",
            hfRepo: "mflux-community/FLUX.1-schnell-8bit",
            repoRoot: repoRoot,
            customModelsDir: customModelsDir
        )
        let h3Loc = resolveModelLocation(
            localDir: "MiniMax-H3-int8",
            hfRepo: "Comfy-Org/MiniMax-H3",
            repoRoot: repoRoot,
            customModelsDir: customModelsDir
        )
        let h3Ready: Bool = {
            guard let p = h3Loc.path else { return false }
            let base = URL(fileURLWithPath: p)
            let fm = FileManager.default
            return fm.fileExists(atPath: base.appendingPathComponent("diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors").path)
        }()

        return [
            ModelRecord(
                id: "minimax-h3-turbo",
                name: "MiniMax-H3 Turbo",
                tagline: "33.1B Cinema Audio-Video DiT — 960x544 24fps video + 32 kHz stereo audio with Sol-H3-VAE.",
                hfRepo: "Comfy-Org/MiniMax-H3",
                parameters: "33.1B AV DiT + Qwen3-VL-32B",
                downloaded: h3Ready,
                modelSource: h3Ready ? h3Loc.source : "missing",
                modelPath: h3Ready ? h3Loc.path : nil,
                active: activeModelID == "minimax-h3-turbo",
                defaultWidth: 960,
                defaultHeight: 544,
                supportedSizes: [
                    ModelSizeSpec(width: 832, height: 480),
                    ModelSizeSpec(width: 960, height: 544),
                    ModelSizeSpec(width: 1280, height: 704)
                ],
                defaultPreset: "fast",
                presets: [
                    QualityPresetSpec(id: "fast", label: "Turbo 4-Step", description: "Official 4step v1.3 + Sol-H3-VAE (100% Full Attn)", computeSteps: [0, 1, 2, 3], totalSteps: 4),
                    QualityPresetSpec(id: "exact", label: "Authentic 8-Step", description: "Official 8step v1.2 + Sol-H3-VAE (100% Full Attn)", computeSteps: [0, 1, 2, 3, 4, 5, 6, 7], totalSteps: 8)
                ],
                optimizations: [
                    "True Concurrent GPU+ANE QKV & SwiGLU (Dual-ANE 32c/64c on Ultra/M6)",
                    "Bit-exact Fast-Q8 dequantize+BF16 GEMM (Metal 4 GPU-NAX on M5/M6)",
                    "Zero-swap 50L NVMe FlashQwen3-VL-32B + 24L Sol-H3-VAE + 32 kHz BigVGAN"
                ],
                capabilities: ["txt2vid", "audio_video"],
                modality: "video",
                aneCacheStatus: detectANECacheStatus(for: "minimax-h3-turbo", repoRoot: repoRoot)
            ),
            ModelRecord(
                id: "z-image-turbo",
                name: "Z-Image-Turbo",
                tagline: "6B DiT — sub-10s native 4-step & 9-step bilingual synthesis on Apple Silicon.",
                hfRepo: "mflux-community/z-image-turbo-mflux-q8",
                parameters: "6.0B DiT + Qwen3-4B",
                downloaded: zLoc.path != nil,
                modelSource: zLoc.source,
                modelPath: zLoc.path,
                active: activeModelID == "z-image-turbo",
                defaultWidth: 768,
                defaultHeight: 768,
                defaultPreset: "fast",
                presets: [
                    QualityPresetSpec(id: "fast", label: "Fast", description: "Native 4-step schedule", computeSteps: [0, 1, 2, 3], totalSteps: 4),
                    QualityPresetSpec(id: "balanced", label: "Balanced", description: "Native 6-step schedule", computeSteps: [0, 1, 2, 3, 4, 5], totalSteps: 6),
                    QualityPresetSpec(id: "exact", label: "Exact", description: "Full 9-step schedule", computeSteps: [0, 1, 2, 3, 4, 5, 6, 7, 8], totalSteps: 9)
                ],
                optimizations: [
                    "Zero-copy IOSurface Metal GPU + 16-core ANE QKV+FFN (30L)",
                    "Read-only NVMe text offload (0 SSD writes, 32-entry LRU)",
                    "Pure NHWC FP16 + 4-way tiled mid-attn VAE"
                ],
                aneCacheStatus: detectANECacheStatus(for: "z-image-turbo", repoRoot: repoRoot)
            ),
            ModelRecord(
                id: "qwen-image-2.1-turbo",
                name: "Qwen-Image-2.1-Turbo",
                tagline: "7B DiT — photorealism, architectural materials, and bilingual typography.",
                hfRepo: "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit",
                parameters: "7.0B DiT + Qwen3-VL",
                downloaded: qLoc.path != nil,
                modelSource: qLoc.source,
                modelPath: qLoc.path,
                active: activeModelID == "qwen-image-2.1-turbo",
                defaultWidth: 768,
                defaultHeight: 768,
                defaultPreset: "balanced",
                presets: [
                    QualityPresetSpec(id: "fast", label: "Fast", description: "4-of-8 SigmaTaylorSeer", computeSteps: [0, 2, 5, 7], totalSteps: 8),
                    QualityPresetSpec(id: "balanced", label: "Balanced", description: "6-of-8 detail schedule", computeSteps: [0, 1, 3, 5, 6, 7], totalSteps: 8),
                    QualityPresetSpec(id: "exact", label: "Exact", description: "Full 8-step zero-loss", computeSteps: [0, 1, 2, 3, 4, 5, 6, 7], totalSteps: 8)
                ],
                optimizations: [
                    "Zero-copy IOSurface Metal GPU + 16-core ANE QKV+SwiGLU (32L)",
                    "Read-only NVMe Qwen3-VL stream (frees 8.8 GB unified RAM)",
                    "Scale-equivariant NHWC FP16 + fused RMSNorm VAE"
                ],
                capabilities: ["txt2img", "edit", "inpaint", "auto_mask", "multi_ref"],
                aneCacheStatus: detectANECacheStatus(for: "qwen-image-2.1-turbo", repoRoot: repoRoot)
            ),
            ModelRecord(
                id: "flux1-schnell-turbo",
                name: "FLUX.1-schnell Turbo",
                tagline: "12B MMDiT — fast 2-step turbo & 4-step rectified-flow synthesis.",
                hfRepo: "mflux-community/FLUX.1-schnell-8bit",
                parameters: "12.0B DiT + T5-XXL + CLIP-L",
                downloaded: fLoc.path != nil,
                modelSource: fLoc.source,
                modelPath: fLoc.path,
                active: activeModelID == "flux1-schnell-turbo",
                defaultWidth: 768,
                defaultHeight: 768,
                defaultPreset: "fast",
                presets: [
                    QualityPresetSpec(id: "fast", label: "Fast", description: "4-step rectified flow", computeSteps: [0, 1, 2, 3], totalSteps: 4),
                    QualityPresetSpec(id: "balanced", label: "Turbo", description: "2-step interactive draft", computeSteps: [0, 1], totalSteps: 2)
                ],
                optimizations: [
                    "Adaptive Metal buffer-pool & wired working-set governance",
                    "Auto 4-bit T5-XXL compression on <=24 GB Macs",
                    "Native LoRA + zero-recompile HetLoRAOverlay residual hooks"
                ],
                aneCacheStatus: .gpuOnly
            )
        ]
    }

    static func scanLocalGallery(repoRoot: URL?, limit: Int = 60) -> [GalleryItem] {
        guard let repoRoot else { return [] }
        let outputsDir = repoRoot.appendingPathComponent("outputs")
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(
            at: outputsDir,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        let jsonFiles = files
            .filter { $0.pathExtension.lowercased() == "json" }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }

        let decoder = JSONDecoder()
        var results: [GalleryItem] = []
        results.reserveCapacity(min(limit, jsonFiles.count))

        for jsonURL in jsonFiles {
            if results.count >= limit { break }
            guard let data = try? Data(contentsOf: jsonURL),
                  var item = try? decoder.decode(GalleryItem.self, from: data) else {
                continue
            }
            let mediaURL = outputsDir.appendingPathComponent(item.filename)
            if fm.fileExists(atPath: mediaURL.path) {
                item.localFilePath = mediaURL.path
                if let pf = item.posterFilename {
                    let pURL = outputsDir.appendingPathComponent(pf)
                    if fm.fileExists(atPath: pURL.path) {
                        item.localPosterPath = pURL.path
                    }
                }
                results.append(item)
            }
        }
        return results
    }
}
