import AppKit
import Darwin
import Foundation
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Main Application State Store

@MainActor
final class EngineStore: ObservableObject {
    // Navigation & Chrome
    lazy var designBoard = DesignBoard()
    @Published var selectedWorkspace: WorkspaceSection = .canvas
    @Published var showInspector: Bool = false
    @Published var showPreferences: Bool = false
    @Published var showGlancePopover: Bool = false
    @Published var isTextInputFocused: Bool = false
    @Published var appearance: AppearancePreference = .dark {
        didSet {
            UserDefaults.standard.set(appearance.rawValue, forKey: "MLXHetTurboAppearance")
        }
    }
    @Published var accentTheme: AccentThemePreference = .platinumSilver {
        didSet {
            UserDefaults.standard.set(accentTheme.rawValue, forKey: "PicavinciAccentThemeV2")
        }
    }
    @Published var language: AppLanguage = .zhHans {
        didSet {
            UserDefaults.standard.set(language.rawValue, forKey: "MLXHetTurboLanguage")
        }
    }
    @Published var autoCheckUpdates: Bool = true {
        didSet {
            UserDefaults.standard.set(autoCheckUpdates, forKey: "MLXHetTurboAutoCheckUpdates")
            sparkleUpdater?.automaticallyChecksForUpdates = autoCheckUpdates
        }
    }
    @Published var canvasZoomActual: Bool = false
    @Published var canvasZoomScale: CGFloat = 1.0
    @Published var precisionMode: PrecisionMode = .bf16

    // App Version & Sparkle 2 Native Updater State
    @Published var updateStatus: AppUpdateStatus = .idle
    private var sparkleUpdater: SparkleUpdaterBridge?

    // Live Hardware & Host Mach Telemetry
    @Published var memory: MachMemorySnapshot = .empty
    @Published var memoryHistory: [Double] = []
    @Published var localChipName: String = "Apple Silicon"
    @Published var hardwareModel: String = "Mac"
    @Published var logicalCPUCount: Int = 0
    @Published var detectedChip: DetectedChipInfo?
    @Published var calibratedProfile: CalibratedChipProfile?
    @Published var videoPolicy: VideoHetPolicyDTO?

    // Server Connection, Engine & Built-In Model Downloader State
    @Published var serverURL: URL = URL(string: "http://127.0.0.1:8088")!
    @Published var repoRoot: URL?
    @Published var customModelsDir: String?
    @Published var isServerOnline: Bool = false
    @Published var isStartingServer: Bool = false
    @Published var isStoppingServer: Bool = false
    @Published var isBootstrappingRuntime: Bool = false
    @Published var bootstrapProgress: Double = 0.0
    @Published var bootstrapStatusMessage: String = ""
    @Published var isCalibrating: Bool = false
    @Published var isMutatingModel: Bool = false
    @Published var loadingModelID: String? = nil
    @Published var modelLoadStartedAt: Date? = nil
    @Published var serverStatus: ServerStatusResponse = ServerStatusResponse()
    @Published var models: [ModelRecord] = []
    @Published var modelDownloads: [String: ModelDownloadProgress] = [:]

    // Studio Composer State
    @Published var studioMode: StudioMode = .create
    @Published var promptText: String = ""
    @Published var editPromptText: String = ""
    @Published var videoPromptText: String = ""
    @Published var videoAudioPromptText: String = ""
    @Published var selectedModelID: String = "qwen-image-2.1-turbo"
    @Published var selectedSize: Int = 768
    @Published var selectedAspectRatio: StudioAspectRatio = .square
    @Published var selectedPresetID: String = "balanced"
    @Published var selectedVideoSize: ModelSizeSpec = ModelSizeSpec(width: 960, height: 544)
    @Published var selectedVideoFrames: Int = 73
    @Published var selectedVideoPresetID: String = "fast"
    @Published var seedText: String = ""
    @Published var isGenerating: Bool = false
    @Published var generationStartedAt: Date?

    // Studio Annotation & Image Edit State
    @Published var editSourceImage: NSImage?
    @Published var editSourceItemID: String?
    @Published var editSourceBase64: String?
    @Published var editSourceLabel: String = ""
    @Published var editReferenceAttachments: [EditReferenceAttachment] = []
    @Published var editBeforeCompareImage: NSImage?
    @Published var editResultItem: GalleryItem?
    @Published var isComparingBefore: Bool = false
    @Published var splitCompareFraction: Double = 0.5
    @Published var isMaskVisible: Bool = true
    @Published var showEditResultPreview: Bool = false
    @Published var annotationTool: AnnotationTool = .brush
    @Published var brushDiameterPx: Double = 46.0
    @Published var editStrength: Double = 1.0
    @Published var editMaskFeather: Int = 8
    @Published var autoMaskQuery: String = ""
    @Published var isRunningAutoMask: Bool = false
    @Published var isEnhancingPrompt: Bool = false
    @Published var showAutoMaskPopover: Bool = false
    @Published var showEditFineTunePopover: Bool = false
    @Published var maskBaseCGImage: CGImage?
    @Published var maskOps: [MaskAnnotationOp] = []
    @Published var maskRevision: Int = 0
    private var maskUndoHistory: [(CGImage?, [MaskAnnotationOp])] = []
    private var maskRedoHistory: [(CGImage?, [MaskAnnotationOp])] = []
    private var refThumbCache: [UUID: NSImage] = [:]

    // Gallery & Curation Management
    @Published var galleryItems: [GalleryItem] = []
    @Published var activeStudioItem: GalleryItem?
    @Published var activeCreateItem: GalleryItem?
    @Published var activeVideoItem: GalleryItem?
    @Published var selectedGalleryItemID: String?
    @Published var showGalleryInspector: Bool = false
    @Published var galleryColumnCount: Int = 4 {
        didSet {
            UserDefaults.standard.set(galleryColumnCount, forKey: "PicavinciGalleryColumns")
        }
    }
    @Published var galleryDisplayMode: GalleryDisplayMode = .grid {
        didSet {
            UserDefaults.standard.set(galleryDisplayMode.rawValue, forKey: "MLXHetTurboGalleryMode")
        }
    }
    @Published var lightboxItemID: String?
    @Published var showFinderInspector: Bool = true
    @Published var gallerySearchQuery: String = ""
    @Published var galleryModelFilter: String = "all"
    @Published var gallerySortOrder: GallerySortOrder = .newest
    @Published var isGallerySelectionMode: Bool = false
    @Published var selectedGalleryIDs: Set<String> = []

    // Non-Intrusive Corner Toast Notice
    @Published var noticeMessage: String?
    @Published var noticeIsError: Bool = false

    private var pollingTask: Task<Void, Never>?
    private var noticeTask: Task<Void, Never>?
    private var updateCheckTask: Task<Void, Never>?
    private var spawnedServerProcess: Process?
    private var serverKeepalivePipe: Pipe?
    private var downloadProcesses: [String: Process] = [:]
    private var downloadKeepalivePipes: [String: Pipe] = [:]
    private var downloadTasks: [String: Task<Void, Never>] = [:]
    private var cancelledDownloadIDs: Set<String> = []
    private var pendingDownloadModelID: String? = nil
    private let imageCache = NSCache<NSString, NSImage>()
    @Published var loadedThumbnails: [String: NSImage] = [:]
    private var pendingThumbnailIDs: Set<String> = []
    private var thumbnailDecodeQueue: [GalleryItem] = []
    private var activeThumbnailDecodes: Int = 0
    private var bufferedDecodedThumbnails: [String: NSImage] = [:]
    private var thumbnailFlushTask: Task<Void, Never>?
    private var lastGalleryPollDate: Date = .distantPast
    private var lastHardwarePollDate: Date = .distantPast

    static let githubRepositoryWebURL = URL(string: "https://github.com/LiuTianjie/mlx-het-turbo")!

    private let fastSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 3.5
        cfg.timeoutIntervalForResource = 6.0
        return URLSession(configuration: cfg)
    }()

    private let longSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 360.0
        cfg.timeoutIntervalForResource = 360.0
        return URLSession(configuration: cfg)
    }()

    private let longVideoSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 1800.0
        cfg.timeoutIntervalForResource = 1800.0
        return URLSession(configuration: cfg)
    }()

    init(autoStartPolling: Bool = true) {
        self.imageCache.countLimit = 100

        if let savedLang = UserDefaults.standard.string(forKey: "MLXHetTurboLanguage"),
           let parsedLang = AppLanguage(rawValue: savedLang) {
            self.language = parsedLang
        } else {
            self.language = .zhHans
        }

        if let savedApp = UserDefaults.standard.string(forKey: "MLXHetTurboAppearance"),
           let parsedApp = AppearancePreference(rawValue: savedApp) {
            self.appearance = parsedApp
        } else {
            self.appearance = .dark
        }

        if let savedAccent = UserDefaults.standard.string(forKey: "PicavinciAccentThemeV2"),
           let parsedAccent = AccentThemePreference(rawValue: savedAccent) {
            self.accentTheme = parsedAccent
        } else {
            self.accentTheme = .platinumSilver
        }

        let savedCols = UserDefaults.standard.integer(forKey: "PicavinciGalleryColumns")
        if (2...5).contains(savedCols) {
            self.galleryColumnCount = savedCols
        }

        if UserDefaults.standard.object(forKey: "MLXHetTurboAutoCheckUpdates") != nil {
            self.autoCheckUpdates = UserDefaults.standard.bool(forKey: "MLXHetTurboAutoCheckUpdates")
        } else {
            self.autoCheckUpdates = true
        }

        if let savedGalleryMode = UserDefaults.standard.string(forKey: "MLXHetTurboGalleryMode"),
           let parsedGalleryMode = GalleryDisplayMode(rawValue: savedGalleryMode) {
            self.galleryDisplayMode = parsedGalleryMode
        }

        self.repoRoot = LocalRepoDiscovery.resolveRepoRoot()
        let savedModelsDir = UserDefaults.standard.string(forKey: "MLXHetTurboCustomModelsDir")
        self.customModelsDir = (savedModelsDir?.isEmpty == false) ? savedModelsDir : nil
        self.localChipName = SystemTelemetry.readLocalChipName()
        self.hardwareModel = SystemTelemetry.readHardwareModel()
        self.logicalCPUCount = SystemTelemetry.readLogicalCPUCount()

        refreshLocalSnapshot()

        self.sparkleUpdater = SparkleUpdaterBridge(
            startUpdater: autoStartPolling,
            onUpdateFound: { [weak self] version, url, notes in
                guard let self else { return }
                let target = url ?? Self.githubRepositoryWebURL
                self.updateStatus = .available(version: version, url: target, notes: notes)
            },
            onUpToDate: { [weak self] in
                guard let self else { return }
                self.updateStatus = .upToDate(current: self.currentAppVersion)
            }
        )
        self.sparkleUpdater?.automaticallyChecksForUpdates = self.autoCheckUpdates

        if autoStartPolling {
            startPolling()
            if autoCheckUpdates {
                scheduleInitialUpdateCheck()
            }
        }
    }

    // MARK: - Derived Properties

    var currentAppVersion: String {
        if let ver = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String, !ver.isEmpty {
            return ver
        }
        return "0.6.5"
    }

    var needsRuntimeBootstrap: Bool {
        repoRoot == nil || resolvePythonCLI() == nil
    }

    /// Ensures macOS GUI child processes always inherit Homebrew/uv/local PATHs + bundled ANE bridge & source!
    static func enrichedEnvironment(customModelsDir: String? = nil) -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let extraPaths = [
            "/opt/homebrew/bin",
            "/opt/homebrew/sbin",
            "/usr/local/bin",
            "\(home)/.local/bin",
            "\(home)/.cargo/bin",
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin"
        ]
        let existing = env["PATH"] ?? ""
        let merged = (extraPaths + existing.split(separator: ":").map(String.init))
            .reduce(into: [String]()) { acc, item in
                if !item.isEmpty && !acc.contains(item) { acc.append(item) }
            }
        env["PATH"] = merged.joined(separator: ":")
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_DISABLE_XET"] = "1"
        // Preserve user's custom model dirs AND auto-reuse weights from legacy `~/mlx-het-turbo/models` if present!
        var modelRoots: [String] = []
        if let customModelsDir, !customModelsDir.isEmpty {
            modelRoots.append(customModelsDir)
        }
        if let existingModelsEnv = env["MLX_HET_TURBO_MODELS_DIR"], !existingModelsEnv.isEmpty {
            modelRoots.append(contentsOf: existingModelsEnv.split(separator: ":").map(String.init))
        }
        let legacyModelsDir = "\(home)/mlx-het-turbo/models"
        if FileManager.default.fileExists(atPath: legacyModelsDir) {
            modelRoots.append(legacyModelsDir)
        }
        let uniqueModelRoots = modelRoots.reduce(into: [String]()) { acc, item in
            if !item.isEmpty && !acc.contains(item) { acc.append(item) }
        }
        if !uniqueModelRoots.isEmpty {
            env["MLX_HET_TURBO_MODELS_DIR"] = uniqueModelRoots.joined(separator: ":")
        }
        if let fwURL = Bundle.main.privateFrameworksURL?.appendingPathComponent("libhet_ane.dylib"),
           FileManager.default.fileExists(atPath: fwURL.path) {
            env["MLX_HET_ANE_DYLIB"] = fwURL.path
            env["MLX_HET_PREBUILT_ANE_DYLIB"] = fwURL.path
        }
        if let resURL = Bundle.main.resourceURL?.appendingPathComponent("runtime_src"),
           FileManager.default.fileExists(atPath: resURL.appendingPathComponent("pyproject.toml").path) {
            env["MLX_HET_BUNDLED_SRC"] = resURL.path
        }
        return env
    }

    func L(_ zh: String, _ en: String) -> String {
        language.tr(zh, en)
    }

    func toggleLanguage() {
        language = language.isChinese ? .en : .zhHans
    }

    var preferredColorScheme: ColorScheme? {
        switch appearance {
        case .light: return .light
        case .dark: return .dark
        case .system: return nil
        }
    }

    var effectiveChip: DetectedChipInfo {
        if let detectedChip {
            return detectedChip
        }
        return DetectedChipInfo.synthesize(
            chipName: localChipName,
            memoryGB: memory.totalGB > 0 ? memory.totalGB : 36.0,
            calibrated: calibratedProfile
        )
    }

    var effectiveVideoPolicy: VideoHetPolicyDTO {
        if let videoPolicy {
            return videoPolicy
        }
        return VideoHetPolicyDTO.synthesize(for: effectiveChip)
    }

    var activeModelRecord: ModelRecord? {
        if let activeID = serverStatus.activeModel {
            return models.first(where: { $0.id == activeID })
        }
        return models.first(where: { $0.id == selectedModelID })
    }

    var selectedModelRecord: ModelRecord? {
        models.first(where: { $0.id == selectedModelID })
    }

    var effectiveComposerModelID: String {
        studioMode == .video ? "minimax-h3-turbo" : selectedModelID
    }

    var effectiveComposerModelRecord: ModelRecord? {
        models.first(where: { $0.id == effectiveComposerModelID })
    }

    var filteredGalleryItems: [GalleryItem] {
        let filtered = galleryItems.filter { item in
            let matchesModel = (galleryModelFilter == "all") || (item.modelID == galleryModelFilter)
            let trimmed = gallerySearchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { return matchesModel }
            let q = trimmed.lowercased()
            return matchesModel && (
                item.prompt.lowercased().contains(q)
                || item.modelDisplayName.lowercased().contains(q)
                || String(item.seed).contains(q)
                || item.resolutionLabel.lowercased().contains(q)
            )
        }

        switch gallerySortOrder {
        case .newest:
            return filtered.sorted { $0.createdAt > $1.createdAt }
        case .fastest:
            return filtered.sorted {
                let lhs = $0.telemetry.totalSeconds > 0 ? $0.telemetry.totalSeconds : .greatestFiniteMagnitude
                let rhs = $1.telemetry.totalSeconds > 0 ? $1.telemetry.totalSeconds : .greatestFiniteMagnitude
                return lhs < rhs
            }
        }
    }

    var selectedGalleryItem: GalleryItem? {
        if let id = selectedGalleryItemID, let match = galleryItems.first(where: { $0.id == id }) {
            return match
        }
        return nil
    }

    var lightboxItem: GalleryItem? {
        guard let id = lightboxItemID else { return nil }
        return filteredGalleryItems.first(where: { $0.id == id })
            ?? galleryItems.first(where: { $0.id == id })
    }

    var activeFinderItem: GalleryItem? {
        let items = filteredGalleryItems
        if let id = selectedGalleryItemID, let match = items.first(where: { $0.id == id }) {
            return match
        }
        return items.first
    }

    func openLightbox(for item: GalleryItem) {
        selectedGalleryItemID = item.id
        NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .default)
        withAnimation(.spring(response: 0.34, dampingFraction: 0.86)) {
            lightboxItemID = item.id
        }
    }

    func closeLightbox() {
        withAnimation(.spring(response: 0.26, dampingFraction: 0.90)) {
            lightboxItemID = nil
        }
    }

    func stepLightbox(delta: Int) {
        let items = filteredGalleryItems
        guard !items.isEmpty else { return }
        guard let currentID = lightboxItemID,
              let idx = items.firstIndex(where: { $0.id == currentID }) else {
            openLightbox(for: items[0])
            return
        }
        let nextIdx = (idx + delta + items.count) % items.count
        let target = items[nextIdx]
        selectedGalleryItemID = target.id
        NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .default)
        withAnimation(.spring(response: 0.26, dampingFraction: 0.88)) {
            lightboxItemID = target.id
        }
    }

    func stepFinderSelection(delta: Int) {
        let items = filteredGalleryItems
        guard !items.isEmpty else { return }
        guard let currentID = activeFinderItem?.id,
              let idx = items.firstIndex(where: { $0.id == currentID }) else {
            selectedGalleryItemID = items[0].id
            return
        }
        let nextIdx = max(0, min(items.count - 1, idx + delta))
        NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .default)
        withAnimation(.spring(response: 0.26, dampingFraction: 0.88)) {
            selectedGalleryItemID = items[nextIdx].id
        }
    }

    var mcpCommandPath: String {
        if let fromServer = serverStatus.mcpCommand, !fromServer.isEmpty {
            return fromServer
        }
        return LocalRepoDiscovery.resolveMCPCommand(repoRoot: repoRoot)
    }

    var openAIBaseURLString: String {
        "\(serverURL.absoluteString)/v1"
    }

    var mcpConfigJSON: String {
        let escaped = mcpCommandPath.replacingOccurrences(of: "\"", with: "\\\"")
        return """
        {
          "mcpServers": {
            "mlx-het-turbo": {
              "command": "\(escaped)",
              "args": ["mcp"]
            }
          }
        }
        """
    }

    var openAICurlSnippet: String {
        """
        curl -s \(openAIBaseURLString)/images/generations \\
          -H "Content-Type: application/json" \\
          -d '{
            "model": "\(selectedModelID)",
            "prompt": "Warm morning light on concrete gallery",
            "size": "\(selectedSize)x\(selectedSize)",
            "quality": "\(selectedPresetID)"
          }'
        """
    }

    var localizedServerDetail: String {
        let raw = serverStatus.detail.trimmingCharacters(in: .whitespacesAndNewlines)
        guard language.isChinese else { return raw }
        if raw.isEmpty || raw == "Local server not running" {
            return "本地推理服务尚未启动"
        }
        if raw.contains("select a model to load") || raw == "Engine initialized" {
            return "引擎已在线 — 请选择要加载的模型"
        }
        if raw.hasPrefix("Completed in ") {
            let dur = raw.replacingOccurrences(of: "Completed in ", with: "")
            return "最近一次生成完成，耗时 \(dur)"
        }
        if let range = raw.range(of: " ready (") {
            let modelPart = String(raw[..<range.lowerBound])
            let suffix = String(raw[range.upperBound...])
                .replacingOccurrences(of: " warm-up)", with: "")
                .replacingOccurrences(of: ")", with: "")
            return "\(modelPart) 已就绪（预热 \(suffix)）"
        }
        if raw.lowercased() == "ready" {
            return "推理管线已就绪"
        }
        return raw
    }

    var engineStateLabel: String {
        if isStartingServer { return L("正在启动", "Starting") }
        if isStoppingServer { return L("正在停止", "Stopping") }
        if !isServerOnline { return L("服务未启动", "Engine Offline") }
        switch serverStatus.state.lowercased() {
        case "ready": return L("引擎就绪", "Ready")
        case "generating": return L("正在生成", "Generating")
        case "loading": return L("加载权重", "Loading")
        case "warming": return L("预热管线", "Warming")
        case "error": return L("运行异常", "Error")
        default: return L("空闲待命", "Idle")
        }
    }

    var isBusyGenerating: Bool {
        isGenerating || isRunningAutoMask || isEnhancingPrompt || serverStatus.state.lowercased() == "generating"
    }

    var canUndoMask: Bool {
        !maskUndoHistory.isEmpty
    }

    var canRedoMask: Bool {
        !maskRedoHistory.isEmpty
    }

    var hasActiveMask: Bool {
        maskBaseCGImage != nil || !maskOps.isEmpty
    }

    var activeStudioPromptText: String {
        switch studioMode {
        case .create: return promptText
        case .edit: return editPromptText
        case .video: return videoPromptText
        }
    }

    var canTriggerPrimaryStudioAction: Bool {
        guard !isBusyGenerating else { return false }
        let trimmed = activeStudioPromptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        if studioMode == .edit {
            return editSourceImage != nil
        }
        return true
    }

    func referenceThumbnail(for attachment: EditReferenceAttachment) -> NSImage? {
        if let cached = refThumbCache[attachment.id] {
            return cached
        }
        if let data = Data(base64Encoded: attachment.pngBase64), let img = NSImage(data: data) {
            refThumbCache[attachment.id] = img
            return img
        }
        return nil
    }

    // MARK: - Local Offline Data Hydration

    func refreshLocalSnapshot() {
        if let snap = SystemTelemetry.readMemorySnapshot() {
            self.memory = snap
            appendMemorySample(snap.usedGB)
        }
        if let localProfile = LocalRepoDiscovery.readCalibratedProfile() {
            self.calibratedProfile = localProfile
        }
        if self.detectedChip == nil {
            self.detectedChip = DetectedChipInfo.synthesize(
                chipName: localChipName,
                memoryGB: memory.totalGB,
                calibrated: calibratedProfile
            )
        }

        if models.isEmpty || !isServerOnline {
            self.models = LocalRepoDiscovery.scanLocalModels(
                repoRoot: repoRoot,
                activeModelID: serverStatus.activeModel,
                customModelsDir: customModelsDir
            )
        }

        let localGallery = LocalRepoDiscovery.scanLocalGallery(repoRoot: repoRoot, limit: 200)
        if !isServerOnline || galleryItems.isEmpty {
            self.galleryItems = localGallery
            if activeStudioItem == nil {
                selectInitialStudioArtwork(from: localGallery)
            }
        }
    }

    private func selectInitialStudioArtwork(from items: [GalleryItem]) {
        if activeCreateItem == nil {
            activeCreateItem = items.first(where: { !$0.isVideo })
        }
        if activeVideoItem == nil {
            activeVideoItem = items.first(where: { $0.isVideo })
        }
        if studioMode == .video {
            guard let firstVid = activeVideoItem else { return }
            activeStudioItem = firstVid
            if videoPromptText.isEmpty {
                videoPromptText = firstVid.prompt
            }
            if videoAudioPromptText.isEmpty, let ap = firstVid.audioPrompt {
                videoAudioPromptText = ap
            }
            return
        }
        guard let firstImg = activeCreateItem else { return }
        activeStudioItem = firstImg
        if promptText.isEmpty {
            promptText = firstImg.prompt
        }
        if firstImg.modelID != "minimax-h3-turbo" {
            selectedModelID = firstImg.modelID
        }
        selectedSize = snapSupportedSize(firstImg.width)
        selectedPresetID = normalizedPreset(firstImg.presetID)
        seedText = String(firstImg.seed)
    }

    private func snapSupportedSize(_ raw: Int) -> Int {
        if raw <= 576 { return 512 }
        if raw <= 896 { return 768 }
        return 1024
    }

    private func normalizedPreset(_ raw: String) -> String {
        switch raw.lowercased() {
        case "fast", "turbo": return "fast"
        case "exact": return "exact"
        default: return "balanced"
        }
    }

    // MARK: - Polling Lifecycle

    func startPolling() {
        pollingTask?.cancel()
        pollingTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { break }
                await self.pollOnce(forceAll: false)
                let delayMs: Int = (self.isBusyGenerating || self.isStartingServer || self.loadingModelID != nil) ? 550 : 1500
                try? await Task.sleep(for: .milliseconds(delayMs))
            }
        }
    }

    private func appendMemorySample(_ usedGB: Double) {
        guard usedGB > 0 else { return }
        if memoryHistory.isEmpty {
            // Seed a calm, natural 60-sample baseline around live reading so sparkline renders immediately
            memoryHistory = (0..<60).map { idx in
                let wave = sin(Double(idx) * 0.21) * 0.14 + cos(Double(idx) * 0.09) * 0.08
                return max(0.5, usedGB + wave)
            }
            memoryHistory[memoryHistory.count - 1] = usedGB
        } else {
            memoryHistory.append(usedGB)
            if memoryHistory.count > 60 {
                memoryHistory.removeFirst(memoryHistory.count - 60)
            }
        }
    }

    func stopPolling() {
        pollingTask?.cancel()
        pollingTask = nil
    }

    func refreshAllNow() {
        Task {
            await pollOnce(forceAll: true)
            showNotice(L("状态已刷新", "Telemetry refreshed"), isError: false)
        }
    }

    func pollOnce(forceAll: Bool) async {
        if let snap = SystemTelemetry.readMemorySnapshot() {
            let needsLiveWave = (selectedWorkspace == .silicon || showGlancePopover || memoryHistory.isEmpty)
            let memoryDeltaSignificant = abs(snap.usedGB - memory.usedGB) >= 0.05
                || abs(snap.availableGB - memory.availableGB) >= 0.05
                || snap.pressure != memory.pressure
            if needsLiveWave || memoryDeltaSignificant || forceAll {
                self.memory = snap
                appendMemorySample(snap.usedGB)
            }
        }

        do {
            let status: ServerStatusResponse = try await getJSON("/api/status", session: fastSession)
            if !self.isServerOnline { self.isServerOnline = true }
            if self.isStartingServer { self.isStartingServer = false }
            if self.serverStatus != status { self.serverStatus = status }

            let now = Date()
            if forceAll || models.isEmpty || now.timeIntervalSince(lastHardwarePollDate) > 6.0 {
                await fetchModelsFromServer()
                await fetchHardwareFromServer()
                lastHardwarePollDate = now
            }
            if forceAll || now.timeIntervalSince(lastGalleryPollDate) > 4.0 {
                await fetchGalleryFromServer()
                lastGalleryPollDate = now
            }
        } catch {
            if self.isServerOnline { self.isServerOnline = false }
            if !isStartingServer {
                let offlineStatus = ServerStatusResponse(
                    state: "offline",
                    detail: L("本地服务未启动", "Local engine offline"),
                    activeModel: nil,
                    aneCacheReady: models.contains(where: { $0.aneCacheStatus.isReady })
                )
                if self.serverStatus != offlineStatus {
                    self.serverStatus = offlineStatus
                }
            }
            if forceAll {
                refreshLocalSnapshot()
            }
        }
    }

    private func fetchModelsFromServer() async {
        do {
            let resp: ModelsAPIResponse = try await getJSON("/api/models", session: fastSession)
            let root = self.repoRoot
            let enriched: [ModelRecord] = await Task.detached(priority: .utility) {
                var copy = resp.models
                for idx in copy.indices {
                    copy[idx].aneCacheStatus = LocalRepoDiscovery.detectANECacheStatus(
                        for: copy[idx].id,
                        repoRoot: root
                    )
                }
                return copy
            }.value
            if self.models != enriched {
                self.models = enriched
            }
        } catch {
            // Keep existing local list
        }
    }

    private func fetchHardwareFromServer() async {
        do {
            let resp: HardwareAPIResponse = try await getJSON("/api/hardware", session: fastSession)
            if let chip = resp.chip, self.detectedChip != chip {
                self.detectedChip = chip
            }
            if let cal = resp.calibrated, self.calibratedProfile != cal {
                self.calibratedProfile = cal
            }
            if let vp = resp.videoPolicy, self.videoPolicy != vp {
                self.videoPolicy = vp
            }
        } catch {
            // Keep local profile fallback
        }
    }

    private func fetchGalleryFromServer() async {
        do {
            let resp: GalleryAPIResponse = try await getJSON("/api/gallery?limit=160", session: fastSession)
            let root = self.repoRoot
            let resolved: [GalleryItem] = await Task.detached(priority: .utility) {
                let fm = FileManager.default
                return resp.items.map { item in
                    var copy = item
                    if let root {
                        let candidate = root.appendingPathComponent("outputs").appendingPathComponent(item.filename)
                        if fm.fileExists(atPath: candidate.path) {
                            copy.localFilePath = candidate.path
                        }
                        if let pf = item.posterFilename {
                            let pCand = root.appendingPathComponent("outputs").appendingPathComponent(pf)
                            if fm.fileExists(atPath: pCand.path) {
                                copy.localPosterPath = pCand.path
                            }
                        }
                    }
                    return copy
                }
            }.value
            if self.galleryItems != resolved {
                self.galleryItems = resolved
            }
            if studioMode != .edit && activeStudioItem == nil && !resolved.isEmpty {
                selectInitialStudioArtwork(from: resolved)
            }
            if let selID = selectedGalleryItemID, !resolved.contains(where: { $0.id == selID }) {
                selectedGalleryItemID = nil
                showGalleryInspector = false
            }
        } catch {
            // Keep local gallery fallback
        }
    }

    // MARK: - Automatic & Manual Update Check

    private func scheduleInitialUpdateCheck() {
        updateCheckTask?.cancel()
        updateCheckTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2.0))
            guard !Task.isCancelled, let self else { return }
            await self.performUpdateCheck(silent: true)
        }
    }

    func checkForUpdates(silent: Bool = false) {
        if let sparkle = sparkleUpdater, sparkle.isAvailable {
            if silent {
                // Silent Sparkle background check + quiet GitHub metadata fallback for sidebar pill
                sparkle.checkForUpdatesInBackground()
            } else {
                // Native Sparkle 2 in-app interactive update flow (download, EdDSA verify, Install & Relaunch)
                sparkle.checkForUpdatesInteractive()
                return
            }
        }
        updateCheckTask?.cancel()
        updateCheckTask = Task { [weak self] in
            guard let self else { return }
            await self.performUpdateCheck(silent: silent)
        }
    }

    func installUpdateInApp() {
        if let sparkle = sparkleUpdater, sparkle.isAvailable {
            sparkle.checkForUpdatesInteractive()
            return
        }
        openUpdateURL()
    }

    private func performUpdateCheck(silent: Bool) async {
        if !silent {
            updateStatus = .checking
        }
        let current = currentAppVersion

        // 1. Try GitHub Releases latest endpoint
        if let releaseURL = URL(string: "https://api.github.com/repos/LiuTianjie/mlx-het-turbo/releases/latest") {
            var req = URLRequest(url: releaseURL)
            req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
            req.setValue("MLXHetTurboApp/\(current)", forHTTPHeaderField: "User-Agent")
            if let (data, resp) = try? await fastSession.data(for: req),
               let http = resp as? HTTPURLResponse,
               http.statusCode == 200,
               let release = try? JSONDecoder().decode(GitHubLatestReleaseDTO.self, from: data) {
                let cleanRemote = Self.cleanVersionString(release.tagName)
                let targetURL = URL(string: release.htmlURL) ?? Self.githubRepositoryWebURL
                if Self.isVersion(cleanRemote, newerThan: current) {
                    updateStatus = .available(version: cleanRemote, url: targetURL, notes: release.body)
                    if !silent {
                        showNotice(L("发现新版本 v\(cleanRemote)", "New version v\(cleanRemote) available"), isError: false)
                    }
                } else {
                    updateStatus = .upToDate(current: current)
                    if !silent {
                        showNotice(L("当前已是最新版本 v\(current)", "You're up to date (v\(current))"), isError: false)
                    }
                }
                return
            }
        }

        // 2. Fallback: Check main branch pyproject.toml version
        if let rawTomlURL = URL(string: "https://raw.githubusercontent.com/LiuTianjie/mlx-het-turbo/main/pyproject.toml") {
            var req = URLRequest(url: rawTomlURL)
            req.setValue("MLXHetTurboApp/\(current)", forHTTPHeaderField: "User-Agent")
            if let (data, resp) = try? await fastSession.data(for: req),
               let http = resp as? HTTPURLResponse,
               http.statusCode == 200,
               let text = String(data: data, encoding: .utf8),
               let remoteVer = Self.parsePyprojectVersion(from: text) {
                let cleanRemote = Self.cleanVersionString(remoteVer)
                if Self.isVersion(cleanRemote, newerThan: current) {
                    updateStatus = .available(version: cleanRemote, url: Self.githubRepositoryWebURL, notes: nil)
                    if !silent {
                        showNotice(L("发现新版本 v\(cleanRemote)", "New version v\(cleanRemote) available"), isError: false)
                    }
                } else {
                    updateStatus = .upToDate(current: current)
                    if !silent {
                        showNotice(L("当前已是最新版本 v\(current)", "You're up to date (v\(current))"), isError: false)
                    }
                }
                return
            }
        }

        if !silent {
            let errMsg = L("无法连接更新服务器", "Unable to reach update server")
            updateStatus = .failed(message: errMsg)
            showNotice(errMsg, isError: true)
        }
    }

    func openUpdateURL() {
        let target = updateStatus.releaseURL ?? Self.githubRepositoryWebURL
        NSWorkspace.shared.open(target)
    }

    private static func cleanVersionString(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("v") || s.hasPrefix("V") {
            s.removeFirst()
        }
        return s
    }

    private static func parsePyprojectVersion(from content: String) -> String? {
        for line in content.splitlines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("version") && trimmed.contains("=") {
                let parts = trimmed.split(separator: "=", maxSplits: 1)
                if parts.count == 2 {
                    let rhs = parts[1].trimmingCharacters(in: .whitespaces)
                        .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
                    if !rhs.isEmpty { return rhs }
                }
            }
        }
        return nil
    }

    private static func isVersion(_ remote: String, newerThan current: String) -> Bool {
        let rParts = remote.split(separator: ".").map { Int($0.prefix(while: \.isNumber)) ?? 0 }
        let cParts = current.split(separator: ".").map { Int($0.prefix(while: \.isNumber)) ?? 0 }
        let count = max(rParts.count, cParts.count)
        for i in 0..<count {
            let rv = i < rParts.count ? rParts[i] : 0
            let cv = i < cParts.count ? cParts[i] : 0
            if rv != cv { return rv > cv }
        }
        return false
    }

    // MARK: - Built-in Streaming Model Downloader

    /// Require BOTH `.venv/bin/python` AND `.venv/bin/mlx-het-turbo` inside `repoRoot`
    /// so an interrupted half-built `.venv` (or stale global binary) never masquerades as a ready runtime.
    private func resolvePythonCLI() -> (executable: URL, prefixArgs: [String])? {
        guard let repoRoot else { return nil }
        let venvPython = repoRoot.appendingPathComponent(".venv/bin/python")
        let venvInstalledMarker = repoRoot.appendingPathComponent(".venv/bin/mlx-het-turbo")
        if FileManager.default.isExecutableFile(atPath: venvPython.path)
            && FileManager.default.isExecutableFile(atPath: venvInstalledMarker.path) {
            return (venvPython, ["-m", "mlx_het_turbo.cli"])
        }
        return nil
    }

    /// Keep managed `~/.picavinci/runtime` Python backend in sync with the installed `Picavinci.app` version automatically.
    private func syncBundledRuntimeSourceIfManaged() {
        guard let repoRoot else { return }
        let managed = LocalRepoDiscovery.managedRuntimeRoot().standardizedFileURL
        guard repoRoot.standardizedFileURL.path == managed.path else { return }
        guard let bundledSrc = Bundle.main.resourceURL?.appendingPathComponent("runtime_src"),
              FileManager.default.fileExists(atPath: bundledSrc.appendingPathComponent("src/mlx_het_turbo").path) else {
            return
        }
        let stampFile = repoRoot.appendingPathComponent(".picavinci_app_version")
        let installedVer = (try? String(contentsOf: stampFile, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines)
        if installedVer == currentAppVersion { return }
        let fm = FileManager.default
        let dstPkg = repoRoot.appendingPathComponent("src/mlx_het_turbo")
        try? fm.createDirectory(at: repoRoot.appendingPathComponent("src"), withIntermediateDirectories: true)
        try? fm.removeItem(at: dstPkg)
        try? fm.copyItem(at: bundledSrc.appendingPathComponent("src/mlx_het_turbo"), to: dstPkg)
        try? fm.removeItem(at: repoRoot.appendingPathComponent("pyproject.toml"))
        try? fm.copyItem(at: bundledSrc.appendingPathComponent("pyproject.toml"), to: repoRoot.appendingPathComponent("pyproject.toml"))
        try? currentAppVersion.write(to: stampFile, atomically: true, encoding: .utf8)
    }

    func openLogsFolder() {
        let logDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/MLXHetTurboApp", isDirectory: true)
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(logDir)
    }

    func isDownloadingModel(_ modelID: String) -> Bool {
        modelDownloads[modelID] != nil
    }

    func downloadModel(_ modelID: String) {
        guard modelDownloads[modelID] == nil else { return }
        guard let cli = resolvePythonCLI() else {
            pendingDownloadModelID = modelID
            showNotice(
                L("正在自动初始化本地引擎，完成后将自动开始下载模型…", "Initializing local engine — model download will start automatically..."),
                isError: false
            )
            bootstrapLocalRuntime()
            return
        }

        cancelledDownloadIDs.remove(modelID)
        modelDownloads[modelID] = ModelDownloadProgress(
            modelID: modelID,
            percent: 0.0,
            downloadedBytes: 0,
            totalBytes: 0,
            speedMBps: 0.0,
            currentFile: L("正在连接 Hugging Face…", "Connecting to Hugging Face..."),
            filesDone: 0,
            filesTotal: 0
        )

        let proc = Process()
        proc.executableURL = cli.executable
        if let repoRoot {
            proc.currentDirectoryURL = repoRoot
        }
        var args = cli.prefixArgs
        if let repoRoot {
            args.append(contentsOf: ["--root", repoRoot.path])
        }
        args.append(contentsOf: ["download-model", "--model", modelID, "--json-progress"])
        proc.arguments = args
        let keepalivePipe = Self.makeClosableKeepalivePipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = keepalivePipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        var dlEnv = Self.enrichedEnvironment(customModelsDir: customModelsDir)
        dlEnv["MLX_HET_PARENT_PID"] = "\(ProcessInfo.processInfo.processIdentifier)"
        dlEnv["MLX_HET_WATCH_STDIN_EOF"] = "1"
        proc.environment = dlEnv

        do {
            try proc.run()
            try? keepalivePipe.fileHandleForReading.close()
        } catch {
            try? keepalivePipe.fileHandleForWriting.close()
            try? keepalivePipe.fileHandleForReading.close()
            modelDownloads.removeValue(forKey: modelID)
            showNotice(L("启动下载失败：\(error.localizedDescription)", "Failed to start download: \(error.localizedDescription)"), isError: true)
            return
        }

        downloadProcesses[modelID] = proc
        downloadKeepalivePipes[modelID] = keepalivePipe
        let handle = outPipe.fileHandleForReading

        let streamTask = Task.detached { [weak self] in
            let decoder = JSONDecoder()
            var finishedViaEvent = false
            do {
                for try await line in handle.bytes.lines {
                    let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !trimmed.isEmpty,
                          let data = trimmed.data(using: .utf8),
                          let evt = try? decoder.decode(ModelDownloadNDJSONEvent.self, from: data) else {
                        continue
                    }

                    if evt.event == "progress" {
                        await MainActor.run {
                            guard let self, self.modelDownloads[modelID] != nil else { return }
                            self.modelDownloads[modelID] = ModelDownloadProgress(
                                modelID: modelID,
                                percent: evt.percent ?? 0.0,
                                downloadedBytes: evt.downloadedBytes ?? 0,
                                totalBytes: evt.totalBytes ?? 0,
                                speedMBps: evt.speedMBps ?? 0.0,
                                currentFile: evt.currentFile ?? "",
                                filesDone: evt.filesDone ?? 0,
                                filesTotal: evt.filesTotal ?? 0
                            )
                        }
                    } else if evt.event == "done" {
                        finishedViaEvent = true
                        await MainActor.run {
                            guard let self else { return }
                            self.finishModelDownload(modelID: modelID, errorMessage: nil)
                        }
                    } else if evt.event == "error" {
                        finishedViaEvent = true
                        let msg = evt.message ?? "Download error"
                        await MainActor.run {
                            guard let self else { return }
                            self.finishModelDownload(modelID: modelID, errorMessage: msg)
                        }
                    }
                }
            } catch {
                // Stream closed or cancelled
            }

            proc.waitUntilExit()
            if !finishedViaEvent {
                let code = proc.terminationStatus
                await MainActor.run {
                    guard let self else { return }
                    if self.cancelledDownloadIDs.contains(modelID) {
                        self.cancelledDownloadIDs.remove(modelID)
                        return
                    }
                    if code == 0 {
                        self.finishModelDownload(modelID: modelID, errorMessage: nil)
                    } else {
                        self.finishModelDownload(
                            modelID: modelID,
                            errorMessage: self.L("下载中断（代码 \(code)）", "Download interrupted (code \(code))")
                        )
                    }
                }
            }
        }

        downloadTasks[modelID] = streamTask
    }

    func cancelModelDownload(_ modelID: String) {
        cancelledDownloadIDs.insert(modelID)
        if let pipe = downloadKeepalivePipes.removeValue(forKey: modelID) {
            try? pipe.fileHandleForWriting.close()
        }
        if let proc = downloadProcesses.removeValue(forKey: modelID), proc.isRunning {
            proc.terminate()
        }
        downloadTasks.removeValue(forKey: modelID)?.cancel()
        withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
            _ = modelDownloads.removeValue(forKey: modelID)
        }
        showNotice(L("已暂停下载，下次可断点续传", "Download paused (resumable)"), isError: false)
    }

    private func finishModelDownload(modelID: String, errorMessage: String?) {
        if let pipe = downloadKeepalivePipes.removeValue(forKey: modelID) {
            try? pipe.fileHandleForWriting.close()
        }
        downloadProcesses.removeValue(forKey: modelID)
        downloadTasks.removeValue(forKey: modelID)
        withAnimation(.spring(response: 0.3, dampingFraction: 0.85)) {
            _ = modelDownloads.removeValue(forKey: modelID)
        }
        refreshLocalSnapshot()
        if isServerOnline {
            Task { await fetchModelsFromServer() }
        }
        if let errorMessage {
            showNotice(L("下载失败：\(errorMessage)", "Download failed: \(errorMessage)"), isError: true)
        } else {
            let displayName = models.first(where: { $0.id == modelID })?.shortName ?? modelID
            showNotice(L("\(displayName) 下载完成", "\(displayName) ready"), isError: false)
        }
    }

    // MARK: - Engine Actions

    func generateImage() {
        let trimmed = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            showNotice(L("请输入画面描述后再生成", "Enter a prompt before generating"), isError: true)
            return
        }
        guard !isGenerating else { return }

        if let record = selectedModelRecord, !record.downloaded {
            showNotice(L("\(record.shortName) 尚未下载，可先一键拉取权重", "\(record.shortName) is not downloaded yet"), isError: true)
            return
        }

        if !isServerOnline {
            showNotice(L("推理服务未启动，请先启动本地引擎", "Engine offline — start the local engine first"), isError: true)
            return
        }

        let parsedSeed: Int? = {
            let s = seedText.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !s.isEmpty, let val = Int(s), val >= 0 else { return nil }
            return val
        }()

        let presetForAPI: String = {
            if selectedModelID == "flux1-schnell-turbo" && selectedPresetID == "exact" {
                return "fast"
            }
            return selectedPresetID
        }()

        let dims = selectedAspectRatio.dimensions(baseSize: selectedSize)
        let reqBody = GenerateRequestBody(
            prompt: trimmed,
            modelID: selectedModelID,
            presetID: presetForAPI,
            width: dims.width,
            height: dims.height,
            seed: parsedSeed
        )

        isGenerating = true
        generationStartedAt = Date()
        Task {
            defer {
                self.isGenerating = false
                self.generationStartedAt = nil
            }
            do {
                var item: GalleryItem = try await postJSON("/api/generate", body: reqBody, session: longSession)
                if let repoRoot {
                    let candidate = repoRoot.appendingPathComponent("outputs").appendingPathComponent(item.filename)
                    if FileManager.default.fileExists(atPath: candidate.path) {
                        item.localFilePath = candidate.path
                    }
                }
                withAnimation(.spring(response: 0.42, dampingFraction: 0.86)) {
                    self.activeCreateItem = item
                    if self.studioMode == .create {
                        self.activeStudioItem = item
                    }
                    self.seedText = String(item.seed)
                    self.galleryItems.removeAll(where: { $0.id == item.id })
                    self.galleryItems.insert(item, at: 0)
                    self.selectedGalleryItemID = item.id
                }
                NSHapticFeedbackManager.defaultPerformer.perform(.levelChange, performanceTime: .default)
                let sec = String(format: "%.2fs", item.telemetry.totalSeconds)
                showNotice(L("生成完成 · \(sec)", "Completed in \(sec)"), isError: false)
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("生成失败：\(error.localizedDescription)", "Generation failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func calibrateSilicon() {
        guard !isCalibrating else { return }
        if !isServerOnline {
            showNotice(L("请先启动引擎服务后再执行算力标定", "Start the local engine first to calibrate Silicon"), isError: true)
            return
        }
        isCalibrating = true
        Task {
            defer { self.isCalibrating = false }
            do {
                let resp: CalibrateAPIResponse = try await postEmpty("/api/calibrate", session: longSession)
                if let profile = resp.profile {
                    self.calibratedProfile = profile
                    let sec = String(format: "%.2fs", profile.calibrationSeconds)
                    showNotice(L("已完成 \(profile.deviceName) 标定（\(sec)）", "Calibrated \(profile.deviceName) in \(sec)"), isError: false)
                } else {
                    showNotice(L("芯片算力标定完成", "Calibration completed"), isError: false)
                }
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("标定失败：\(error.localizedDescription)", "Calibration failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func loadModel(_ modelID: String) {
        guard !isMutatingModel else { return }
        isMutatingModel = true
        loadingModelID = modelID
        modelLoadStartedAt = Date()
        Task {
            defer {
                self.isMutatingModel = false
                self.loadingModelID = nil
                self.modelLoadStartedAt = nil
            }
            if !self.isServerOnline {
                if !self.isStartingServer {
                    self.startServer()
                }
                for _ in 0..<30 {
                    try? await Task.sleep(for: .milliseconds(500))
                    await self.pollOnce(forceAll: true)
                    if self.isServerOnline { break }
                }
                guard self.isServerOnline else {
                    self.showNotice(self.L("本地引擎启动超时，请检查日志后重试", "Local engine failed to start in time"), isError: true)
                    return
                }
            }
            do {
                let status: ServerStatusResponse = try await postJSON(
                    "/api/models/load",
                    body: LoadModelRequestBody(modelID: modelID),
                    session: longSession
                )
                self.serverStatus = status
                if modelID != "minimax-h3-turbo" {
                    self.selectedModelID = modelID
                }
                let short = models.first(where: { $0.id == modelID })?.shortName ?? modelID
                NSHapticFeedbackManager.defaultPerformer.perform(.generic, performanceTime: .default)
                showNotice(L("\(short) 已加载就绪", "Loaded \(short)"), isError: false)
                await pollOnce(forceAll: true)
            } catch {
                let rawErr = error.localizedDescription
                let lowerErr = rawErr.lowercased()
                let isIncompleteWeights = lowerErr.contains("weightloader")
                    || lowerErr.contains("safetensors")
                    || lowerErr.contains("no such file")
                    || lowerErr.contains("filenotfounderror")
                    || rawErr.contains("未下载完整")
                if isIncompleteWeights, let idx = self.models.firstIndex(where: { $0.id == modelID }) {
                    let old = self.models[idx]
                    self.models[idx] = ModelRecord(
                        id: old.id,
                        name: old.name,
                        tagline: old.tagline,
                        hfRepo: old.hfRepo,
                        parameters: old.parameters,
                        downloaded: false,
                        modelSource: "missing",
                        modelPath: nil,
                        active: false,
                        defaultWidth: old.defaultWidth,
                        defaultHeight: old.defaultHeight,
                        supportedSizes: old.supportedSizes,
                        defaultPreset: old.defaultPreset,
                        presets: old.presets,
                        optimizations: old.optimizations,
                        capabilities: old.capabilities,
                        modality: old.modality,
                        aneCacheStatus: old.aneCacheStatus
                    )
                }
                showNotice(
                    L("加载失败：\(sanitizeErrorMessage(rawErr))", "Failed to load model: \(sanitizeErrorMessage(rawErr))"),
                    isError: true
                )
                if !isIncompleteWeights {
                    await pollOnce(forceAll: true)
                }
            }
        }
    }

    func unloadModel() {
        guard !isMutatingModel else { return }
        if !isServerOnline { return }
        isMutatingModel = true
        Task {
            defer { self.isMutatingModel = false }
            do {
                let status: ServerStatusResponse = try await postEmpty("/api/models/unload", session: fastSession)
                self.serverStatus = status
                showNotice(L("已卸载常驻模型并释放内存", "Model unloaded and memory freed"), isError: false)
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("卸载失败：\(error.localizedDescription)", "Unload failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func chooseCustomModelsFolder() {
        let panel = NSOpenPanel()
        panel.title = L("选择模型权重目录", "Select Models Folder")
        panel.message = L("选择存放本地或 Hugging Face 模型权重的文件夹。", "Choose a folder containing local or Hugging Face model weights.")
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        customModelsDir = url.path
        UserDefaults.standard.set(url.path, forKey: "MLXHetTurboCustomModelsDir")
        refreshLocalSnapshot()
        showNotice(L("模型目录已设为 \(url.lastPathComponent)", "Models folder set to \(url.lastPathComponent)"), isError: false)
    }

    func clearCustomModelsFolder() {
        customModelsDir = nil
        UserDefaults.standard.removeObject(forKey: "MLXHetTurboCustomModelsDir")
        refreshLocalSnapshot()
        showNotice(L("已恢复默认模型扫描目录", "Restored default model discovery"), isError: false)
    }

    /// One-click zero-terminal bootstrap for brand-new Apple Silicon Macs downloading the standalone DMG.
    /// Installs Python 3.13 + MLX + CoreML 9 ANE + Swift IOSurface bridge + 4s Auto-Nash calibration,
    /// then immediately launches the local engine on-demand.
    func bootstrapLocalRuntime() {
        guard !isBootstrappingRuntime else { return }
        isBootstrappingRuntime = true
        bootstrapProgress = 0.06
        bootstrapStatusMessage = L("正在准备本机 Apple Silicon 异构运行环境…", "Preparing local Apple Silicon heterogeneous runtime...")

        let targetDir: URL = {
            if let existing = repoRoot, !existing.path.contains(" ") {
                return existing
            }
            return LocalRepoDiscovery.managedRuntimeRoot()
        }()
        let logDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/MLXHetTurboApp")
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        let logURL = logDir.appendingPathComponent("bootstrap.log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)

        let bundledInstaller = Bundle.main.url(forResource: "install", withExtension: "sh")
        let localInstaller = targetDir.appendingPathComponent("scripts/install.sh")
        var env = Self.enrichedEnvironment(customModelsDir: customModelsDir)
        env["MLX_HET_TURBO_DIR"] = targetDir.path

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/bash")
        if let bundled = bundledInstaller, FileManager.default.fileExists(atPath: bundled.path) {
            proc.arguments = [bundled.path]
        } else if FileManager.default.fileExists(atPath: localInstaller.path) {
            proc.arguments = [localInstaller.path]
        } else {
            let cmd = "mkdir -p \"\(targetDir.deletingLastPathComponent().path)\" && curl -fsSL --connect-timeout 20 --retry 2 https://raw.githubusercontent.com/LiuTianjie/mlx-het-turbo/main/scripts/install.sh | bash"
            proc.arguments = ["-c", cmd]
        }
        proc.environment = env

        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe

        do {
            try proc.run()
        } catch {
            isBootstrappingRuntime = false
            bootstrapProgress = 0
            showNotice(L("无法启动环境配置：\(error.localizedDescription)", "Failed to start setup: \(error.localizedDescription)"), isError: true)
            return
        }

        let handle = pipe.fileHandleForReading
        Task.detached { [weak self] in
            let logHandle = try? FileHandle(forWritingTo: logURL)
            var lastMeaningfulError: String = ""
            do {
                for try await rawLine in handle.bytes.lines {
                    let clean = rawLine
                        .replacingOccurrences(of: #"\u{001B}\[[0-9;]*m"#, with: "", options: .regularExpression)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if let data = (clean + "\n").data(using: .utf8) {
                        _ = try? logHandle?.write(contentsOf: data)
                    }
                    guard !clean.isEmpty else { continue }
                    let lower = clean.lowercased()
                    if lower.contains("error") || lower.contains("failed") || lower.contains("could not resolve") || lower.contains("timed out") {
                        lastMeaningfulError = clean
                    }
                    await MainActor.run { [weak self] in
                        guard let self else { return }
                        if lower.contains("installing bundled") || lower.contains("cloning") || lower.contains("updating existing") || lower.contains("fetching mlx-het-turbo") {
                            self.bootstrapProgress = max(self.bootstrapProgress, 0.16)
                            self.bootstrapStatusMessage = self.L("正在准备 mlx-het-turbo 核心运行库…", "Preparing mlx-het-turbo core runtime...")
                        } else if lower.contains("installing uv") {
                            self.bootstrapProgress = max(self.bootstrapProgress, 0.25)
                            self.bootstrapStatusMessage = self.L("正在安装高速包管理器 uv…", "Installing uv runtime manager...")
                        } else if lower.contains("python 3.13") || lower.contains("provisioning python") {
                            self.bootstrapProgress = max(self.bootstrapProgress, 0.40)
                            self.bootstrapStatusMessage = self.L("正在配置 Python 3.13（CoreML 9 MIL 必需）…", "Provisioning Python 3.13 for CoreML 9 MIL...")
                        } else if lower.contains("selected fast pypi mirror") {
                            self.bootstrapProgress = max(self.bootstrapProgress, 0.48)
                            self.bootstrapStatusMessage = self.L("已自动切换高速 PyPI 镜像，正在解析依赖…", "Selected fast PyPI mirror — resolving packages...")
                        } else if lower.contains("installing mlx-het-turbo") {
                            self.bootstrapProgress = max(self.bootstrapProgress, 0.56)
                            self.bootstrapStatusMessage = self.L("正在下载并安装 MLX、CoreMLTools 9 与音视频依赖（首次约 1-2 分钟）…", "Downloading MLX, CoreMLTools 9 & media packages (~1-2 min)...")
                        } else if lower.contains("resolved ") && lower.contains("packages") {
                            self.bootstrapProgress = max(self.bootstrapProgress, 0.64)
                            self.bootstrapStatusMessage = self.L("依赖解析完成，正在下载并解压核心包…", "Dependencies resolved — downloading wheels...")
                        } else if lower.contains("installed ") && lower.contains("packages") {
                            self.bootstrapProgress = max(self.bootstrapProgress, 0.76)
                            self.bootstrapStatusMessage = self.L("Python 推理依赖安装完成，正在装载 ANE 桥接…", "Python dependencies installed — configuring ANE bridge...")
                        } else if lower.contains("pre-compiled signed swift") || lower.contains("compiling native swift") {
                            self.bootstrapProgress = max(self.bootstrapProgress, 0.80)
                            self.bootstrapStatusMessage = self.L("正在装载零拷贝 Swift IOSurface ANE 桥接库…", "Configuring zero-copy Swift IOSurface ANE bridge...")
                        } else if lower.contains("auto-nash") || lower.contains("calibrat") {
                            self.bootstrapProgress = max(self.bootstrapProgress, 0.90)
                            self.bootstrapStatusMessage = self.L("正在为 \(self.effectiveChip.shortBadge) 运行 4 秒 Auto-Nash 芯片标定…", "Running 4s Auto-Nash calibration for \(self.effectiveChip.shortBadge)...")
                        } else if lower.contains("installation complete") {
                            self.bootstrapProgress = 1.0
                            self.bootstrapStatusMessage = self.L("环境配置与本机芯片标定完成！", "Setup and silicon calibration complete!")
                        }
                    }
                }
            } catch {
                // Stream closed
            }
            try? logHandle?.close()
            proc.waitUntilExit()
            let exitCode = proc.terminationStatus
            let finalErr = lastMeaningfulError
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isBootstrappingRuntime = false
                if exitCode == 0 {
                    self.repoRoot = LocalRepoDiscovery.resolveRepoRoot() ?? targetDir
                    try? self.currentAppVersion.write(
                        to: (self.repoRoot ?? targetDir).appendingPathComponent(".picavinci_app_version"),
                        atomically: true,
                        encoding: .utf8
                    )
                    self.refreshLocalSnapshot()
                    self.showNotice(
                        self.L("本机异构引擎已自动适配并标定完成，正在启动服务…", "Apple Silicon runtime configured & calibrated — starting engine..."),
                        isError: false
                    )
                    let queuedModel = self.pendingDownloadModelID
                    self.pendingDownloadModelID = nil
                    self.startServer()
                    if let queuedModel {
                        self.downloadModel(queuedModel)
                    }
                } else {
                    self.pendingDownloadModelID = nil
                    let detail = finalErr.isEmpty
                        ? self.L("请检查网络连接，可在「设置 → 开发者」打开安装日志", "Check network connection; open logs in Settings → Developer")
                        : finalErr
                    self.showNotice(
                        self.L("环境初始化失败：\(detail)", "Setup failed: \(detail)"),
                        isError: true
                    )
                }
            }
        }
    }

    func startServer() {
        guard !isStartingServer, !isServerOnline else { return }
        if needsRuntimeBootstrap {
            bootstrapLocalRuntime()
            return
        }
        syncBundledRuntimeSourceIfManaged()
        guard let repoRoot, let cli = resolvePythonCLI() else {
            bootstrapLocalRuntime()
            return
        }

        isStartingServer = true
        let logDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/MLXHetTurboApp")
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        let logURL = logDir.appendingPathComponent("server.log")
        if !FileManager.default.fileExists(atPath: logURL.path) {
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
        }

        let proc = Process()
        proc.executableURL = cli.executable
        proc.currentDirectoryURL = repoRoot
        // Start cleanly without forcing a heavy model into unified memory — let the user pick!
        proc.arguments = cli.prefixArgs + [
            "serve",
            "--host", "127.0.0.1",
            "--port", "8088",
            "--no-preload"
        ]
        // Attach a kernel-monitored keepalive pipe (FD_CLOEXEC on write end) + parent PID env so that
        // even a hard Force Quit (SIGKILL / Opt+Cmd+Esc) immediately triggers Python engine shutdown & RAM release.
        let keepalivePipe = Self.makeClosableKeepalivePipe()
        proc.standardInput = keepalivePipe

        var serverEnv = Self.enrichedEnvironment(customModelsDir: customModelsDir)
        serverEnv["MLX_HET_PARENT_PID"] = "\(ProcessInfo.processInfo.processIdentifier)"
        serverEnv["MLX_HET_WATCH_STDIN_EOF"] = "1"
        proc.environment = serverEnv

        do {
            // Truncate old server.log on each fresh launch so failure diagnostics always show the current error
            try? "".write(to: logURL, atomically: true, encoding: .utf8)
            if let handle = try? FileHandle(forWritingTo: logURL) {
                proc.standardOutput = handle
                proc.standardError = handle
            }
            try proc.run()
            // Close the read end in the parent so ONLY the child owns fd 0; parent keeps write end open until exit.
            try? keepalivePipe.fileHandleForReading.close()
            if let oldPipe = self.serverKeepalivePipe {
                try? oldPipe.fileHandleForWriting.close()
            }
            self.serverKeepalivePipe = keepalivePipe
            self.spawnedServerProcess = proc
            showNotice(L("正在启动本地推理引擎…", "Starting local inference engine..."), isError: false)
            Task {
                for _ in 0..<25 {
                    try? await Task.sleep(for: .milliseconds(500))
                    if !proc.isRunning {
                        let tailErr = Self.readLastLogErrorLine(from: logURL)
                        self.isStartingServer = false
                        let lowerErr = tailErr.lowercased()
                        if lowerErr.contains("no module named") || lowerErr.contains("finding module specification") {
                            self.showNotice(
                                self.L("检测到依赖尚未安装完整，正在自动补全运行环境…", "Incomplete Python environment detected — auto-repairing now..."),
                                isError: false
                            )
                            self.bootstrapLocalRuntime()
                            return
                        }
                        self.showNotice(
                            tailErr.isEmpty
                                ? self.L("本地引擎异常退出，可在「设置 → 开发者」打开日志查看", "Engine exited unexpectedly — open logs in Settings → Developer")
                                : self.L("引擎启动失败：\(tailErr)", "Engine failed: \(tailErr)"),
                            isError: true
                        )
                        return
                    }
                    await pollOnce(forceAll: true)
                    if self.isServerOnline { break }
                }
                self.isStartingServer = false
            }
        } catch {
            try? keepalivePipe.fileHandleForWriting.close()
            try? keepalivePipe.fileHandleForReading.close()
            self.isStartingServer = false
            showNotice(L("启动失败：\(error.localizedDescription)", "Failed to launch engine: \(error.localizedDescription)"), isError: true)
        }
    }

    private static func makeClosableKeepalivePipe() -> Pipe {
        let pipe = Pipe()
        // Prevent any future unrelated child process from inheriting our write FD (guarantees instant EOF on SIGKILL).
        _ = fcntl(pipe.fileHandleForWriting.fileDescriptor, F_SETFD, FD_CLOEXEC)
        return pipe
    }

    private static func readLastLogErrorLine(from url: URL) -> String {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return "" }
        let lines = text
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        if let errLine = lines.last(where: { $0.lowercased().contains("error") || $0.lowercased().contains("exception") }) {
            return errLine
        }
        return lines.last ?? ""
    }

    func stopServer() {
        guard !isStoppingServer else { return }
        isStoppingServer = true
        Task {
            defer { self.isStoppingServer = false }
            if isServerOnline {
                _ = try? await postEmptyRaw("/api/shutdown", session: fastSession)
            }
            if let pipe = serverKeepalivePipe {
                try? pipe.fileHandleForWriting.close()
                serverKeepalivePipe = nil
            }
            if let proc = spawnedServerProcess, proc.isRunning {
                proc.terminate()
            }
            spawnedServerProcess = nil
            try? await Task.sleep(for: .milliseconds(450))
            await pollOnce(forceAll: true)
            showNotice(L("引擎已停止，统一内存已释放", "Engine stopped and memory released"), isError: false)
        }
    }

    /// Synchronous teardown invoked by `DesktopAppDelegate.applicationWillTerminate` (Cmd+Q / Dock Quit).
    /// Force Quit (SIGKILL) is independently handled by the kernel closing `serverKeepalivePipe` -> instant Python shutdown.
    func terminateEngineOnAppQuit() {
        stopPolling()
        updateCheckTask?.cancel()
        thumbnailFlushTask?.cancel()

        for (_, pipe) in downloadKeepalivePipes {
            try? pipe.fileHandleForWriting.close()
        }
        downloadKeepalivePipes.removeAll()
        for (_, task) in downloadTasks {
            task.cancel()
        }
        downloadTasks.removeAll()
        for (_, proc) in downloadProcesses where proc.isRunning {
            proc.terminate()
        }
        downloadProcesses.removeAll()

        let proc = spawnedServerProcess
        let shouldShutdownServer = (proc?.isRunning == true)

        if shouldShutdownServer {
            let shutdownURL = serverURL.appendingPathComponent("api/shutdown")
            var req = URLRequest(url: shutdownURL)
            req.httpMethod = "POST"
            req.timeoutInterval = 1.5
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 1.5
            cfg.timeoutIntervalForResource = 1.5
            let session = URLSession(configuration: cfg)
            let sem = DispatchSemaphore(value: 0)
            session.dataTask(with: req) { _, _, _ in
                sem.signal()
            }.resume()
            _ = sem.wait(timeout: .now() + 1.5)
            session.invalidateAndCancel()
        }

        if let pipe = serverKeepalivePipe {
            try? pipe.fileHandleForWriting.close()
            serverKeepalivePipe = nil
        }

        if let proc, proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(0.6)
            while proc.isRunning && Date() < deadline {
                usleep(25_000)
            }
        }
        spawnedServerProcess = nil
    }

    func openWebStudio() {
        NSWorkspace.shared.open(serverURL)
    }

    // MARK: - Studio Annotation & Image Editing Actions

    func performPrimaryStudioAction() {
        switch studioMode {
        case .create:
            generateImage()
        case .edit:
            runEditImage()
        case .video:
            generateVideo()
        }
    }

    func generateVideo() {
        let trimmed = videoPromptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isGenerating else { return }

        if !isServerOnline {
            showNotice(L("推理服务未启动，请先启动本地引擎", "Engine offline — start the local engine first"), isError: true)
            return
        }

        let parsedSeed: Int? = {
            let s = seedText.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !s.isEmpty, let val = Int(s), val >= 0 else { return nil }
            return val
        }()
        let trimmedAudio = videoAudioPromptText.trimmingCharacters(in: .whitespacesAndNewlines)
        let reqBody = GenerateVideoRequestBody(
            prompt: trimmed,
            audioPrompt: trimmedAudio.isEmpty ? nil : trimmedAudio,
            modelID: "minimax-h3-turbo",
            presetID: selectedVideoPresetID,
            width: selectedVideoSize.width,
            height: selectedVideoSize.height,
            numFrames: selectedVideoFrames,
            fps: 24,
            seed: parsedSeed
        )

        isGenerating = true
        generationStartedAt = Date()
        showNotice(L("开始生成 MiniMax-H3 音画视频（全程 100% Full Attention）…", "Generating MiniMax-H3 audio-video clip (100% Full Attention)..."), isError: false)
        Task {
            defer {
                self.isGenerating = false
                self.generationStartedAt = nil
            }
            do {
                var item: GalleryItem = try await postJSON("/api/generate/video", body: reqBody, session: longVideoSession)
                if let repoRoot {
                    let outDir = repoRoot.appendingPathComponent("outputs")
                    let mp4Cand = outDir.appendingPathComponent(item.filename)
                    if FileManager.default.fileExists(atPath: mp4Cand.path) {
                        item.localFilePath = mp4Cand.path
                    }
                    if let pf = item.posterFilename {
                        let pCand = outDir.appendingPathComponent(pf)
                        if FileManager.default.fileExists(atPath: pCand.path) {
                            item.localPosterPath = pCand.path
                        }
                    }
                }
                withAnimation(.spring(response: 0.40, dampingFraction: 0.86)) {
                    self.activeVideoItem = item
                    if self.studioMode == .video {
                        self.activeStudioItem = item
                    }
                    self.seedText = String(item.seed)
                    self.galleryItems.removeAll(where: { $0.id == item.id })
                    self.galleryItems.insert(item, at: 0)
                    self.selectedGalleryItemID = item.id
                }
                NSHapticFeedbackManager.defaultPerformer.perform(.levelChange, performanceTime: .default)
                let sec = String(format: "%.1fs", item.telemetry.totalSeconds)
                showNotice(L("音画视频生成完成 · \(sec)", "Audio-Video complete in \(sec)"), isError: false)
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("视频生成失败：\(error.localizedDescription)", "Video generation failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func loadModelAndAlignMode(_ modelID: String) {
        if modelID == "minimax-h3-turbo" {
            if studioMode != .video {
                switchStudioMode(.video)
            }
        } else {
            selectedModelID = modelID
            if studioMode == .video {
                switchStudioMode(.create)
            }
        }
        loadModel(modelID)
    }

    var canToggleEditCompare: Bool {
        guard let result = editResultItem, !result.isVideo else { return false }
        return editBeforeCompareImage != nil
    }

    func switchStudioMode(_ mode: StudioMode) {
        withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
            studioMode = mode
            isComparingBefore = false
        }
        if mode == .edit {
            ensureEditCapableModelSelected()
            // Preserve any active Retouch session verbatim when switching tabs back & forth!
            if editSourceImage != nil || editResultItem != nil {
                if showEditResultPreview && !canToggleEditCompare {
                    showEditResultPreview = false
                }
                if let result = editResultItem, !result.isVideo {
                    activeStudioItem = result
                } else if let sid = editSourceItemID,
                          let srcItem = galleryItems.first(where: { $0.id == sid && !$0.isVideo }) {
                    activeStudioItem = srcItem
                } else {
                    activeStudioItem = nil
                }
            } else {
                // First time entering Retouch with an empty canvas: seed from active image or latest image
                let candidate: GalleryItem? = {
                    if let cur = activeCreateItem, !cur.isVideo { return cur }
                    if let cur = activeStudioItem, !cur.isVideo { return cur }
                    return galleryItems.first(where: { !$0.isVideo })
                }()
                if let candidate {
                    if (candidate.isEditResult || candidate.sourceImageID != nil || candidate.beforeFilename != nil),
                       let beforeImg = resolveBeforeCompareImage(for: candidate) {
                        editSourceImage = beforeImg
                        editSourceItemID = candidate.sourceImageID
                        editSourceBase64 = nil
                        editSourceLabel = candidate.filename
                        editBeforeCompareImage = beforeImg
                        editResultItem = candidate
                        activeStudioItem = candidate
                        if editPromptText.isEmpty {
                            editPromptText = candidate.prompt
                        }
                        showEditResultPreview = true
                        splitCompareFraction = 0.5
                    } else {
                        loadGalleryItemAsEditSource(candidate, clearPrompt: false)
                        editResultItem = nil
                        editBeforeCompareImage = nil
                        showEditResultPreview = false
                        activeStudioItem = candidate
                    }
                } else {
                    activeStudioItem = nil
                }
            }
        } else if mode == .video {
            let vid = activeVideoItem ?? galleryItems.first(where: { $0.isVideo })
            activeVideoItem = vid
            activeStudioItem = vid
            if let vid {
                if videoPromptText.isEmpty {
                    videoPromptText = vid.prompt
                }
                if videoAudioPromptText.isEmpty, let ap = vid.audioPrompt {
                    videoAudioPromptText = ap
                }
            }
        } else {
            if selectedModelID == "minimax-h3-turbo" {
                if let imgModel = models.first(where: { !$0.isVideoModel && $0.downloaded })
                    ?? models.first(where: { !$0.isVideoModel }) {
                    selectedModelID = imgModel.id
                } else {
                    selectedModelID = "qwen-image-2.1-turbo"
                }
            }
            let img = activeCreateItem ?? galleryItems.first(where: { !$0.isVideo })
            activeCreateItem = img
            activeStudioItem = img
        }
    }

    func enterEditMode(with item: GalleryItem) {
        guard !item.isVideo else { return }
        ensureEditCapableModelSelected()
        let isEditedWork = item.isEditResult || item.sourceImageID != nil || item.beforeFilename != nil
        if isEditedWork, let beforeImg = resolveBeforeCompareImage(for: item) {
            editSourceImage = beforeImg
            editSourceItemID = item.sourceImageID
            editSourceBase64 = nil
            editSourceLabel = item.filename
            selectedSize = snapSupportedSize(max(item.width, item.height))
            editPromptText = item.prompt
            resetMaskState()
            withAnimation(.spring(response: 0.34, dampingFraction: 0.86)) {
                lightboxItemID = nil
                editResultItem = item
                activeStudioItem = item
                studioMode = .edit
                selectedWorkspace = .studio
                editBeforeCompareImage = beforeImg
                showEditResultPreview = true
                isComparingBefore = false
                splitCompareFraction = 0.5
            }
            showNotice(L("已恢复精修前后对比，可拖拽卷帘或切换微调遮罩", "Restored before/after comparison"), isError: false)
            return
        }

        loadGalleryItemAsEditSource(item, clearPrompt: false)
        withAnimation(.spring(response: 0.34, dampingFraction: 0.86)) {
            lightboxItemID = nil
            editResultItem = nil
            activeStudioItem = item
            studioMode = .edit
            selectedWorkspace = .studio
            editBeforeCompareImage = nil
            showEditResultPreview = false
            isComparingBefore = false
            splitCompareFraction = 0.5
        }
        showNotice(L("已载入局部精修，可涂抹或框选区域重绘", "Loaded into Local Retouch"), isError: false)
    }

    func resolveBeforeCompareURL(for item: GalleryItem) -> URL? {
        if let direct = item.localBeforeURL(repoRoot: repoRoot) {
            return direct
        }
        if let sid = item.sourceImageID,
           let srcItem = galleryItems.first(where: { $0.id == sid }),
           let srcURL = srcItem.localMediaURL(repoRoot: repoRoot) {
            return srcURL
        }
        return nil
    }

    func hasBeforeCompareImage(for item: GalleryItem) -> Bool {
        guard !item.isVideo else { return false }
        return resolveBeforeCompareURL(for: item) != nil
    }

    func resolveBeforeCompareImage(for item: GalleryItem) -> NSImage? {
        guard !item.isVideo else { return nil }
        let cacheKey = "\(item.id)#before" as NSString
        if let cached = imageCache.object(forKey: cacheKey) {
            return cached
        }
        if let url = resolveBeforeCompareURL(for: item),
           let img = NSImage(contentsOf: url) {
            imageCache.setObject(img, forKey: cacheKey)
            return img
        }
        if let sid = item.sourceImageID,
           let srcItem = galleryItems.first(where: { $0.id == sid }),
           let img = loadImage(for: srcItem) {
            imageCache.setObject(img, forKey: cacheKey)
            return img
        }
        return nil
    }

    func promoteActiveResultToEditSource() {
        guard let result = editResultItem, !result.isVideo else { return }
        loadGalleryItemAsEditSource(result, clearPrompt: false)
        withAnimation(.spring(response: 0.26, dampingFraction: 0.86)) {
            showEditResultPreview = false
            isComparingBefore = false
            editResultItem = nil
            editBeforeCompareImage = nil
            activeStudioItem = result
        }
        showNotice(L("已切换为当前结果，可继续多轮精修", "Result promoted as new source for iterative editing"), isError: false)
    }

    func returnToEditCanvas() {
        withAnimation(.spring(response: 0.24, dampingFraction: 0.86)) {
            showEditResultPreview = false
            isComparingBefore = false
        }
    }

    func showEditComparePreview() {
        guard canToggleEditCompare, let result = editResultItem else { return }
        withAnimation(.spring(response: 0.26, dampingFraction: 0.86)) {
            activeStudioItem = result
            showEditResultPreview = true
            isComparingBefore = false
        }
    }

    private func ensureEditCapableModelSelected() {
        if let current = selectedModelRecord, current.supportsEdit {
            return
        }
        if let editModel = models.first(where: { $0.downloaded && $0.supportsEdit })
            ?? models.first(where: { $0.supportsEdit }) {
            selectedModelID = editModel.id
        } else {
            selectedModelID = "qwen-image-2.1-turbo"
        }
    }

    private func loadGalleryItemAsEditSource(_ item: GalleryItem, clearPrompt: Bool) {
        guard let img = loadImage(for: item) else { return }
        editSourceImage = img
        editSourceItemID = item.id
        editSourceBase64 = nil
        editSourceLabel = item.filename
        selectedSize = snapSupportedSize(max(item.width, item.height))
        if clearPrompt {
            editPromptText = ""
        }
        resetMaskState()
    }

    func importEditSourceFromDisk() {
        let panel = NSOpenPanel()
        panel.title = L("选择要编辑的图片", "Choose Image to Edit")
        panel.allowedContentTypes = [.png, .jpeg, .webP, .tiff, .heic]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        importEditSource(from: url)
    }

    func importEditSource(from url: URL) {
        guard let img = NSImage(contentsOf: url),
              let encoded = Self.encodeImageAsPNG(img) else {
            showNotice(L("无法读取该图片文件", "Unable to read image file"), isError: true)
            return
        }
        ensureEditCapableModelSelected()
        withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
            editSourceImage = img
            editSourceItemID = nil
            editSourceBase64 = encoded.base64
            editSourceLabel = url.lastPathComponent
            selectedSize = snapSupportedSize(max(encoded.width, encoded.height))
            studioMode = .edit
            selectedWorkspace = .studio
            editResultItem = nil
            activeStudioItem = nil
            showEditResultPreview = false
            isComparingBefore = false
            editBeforeCompareImage = nil
            resetMaskState()
        }
        showNotice(L("已导入 \(url.lastPathComponent)", "Imported \(url.lastPathComponent)"), isError: false)
    }

    func addReferenceImageFromDisk() {
        guard editReferenceAttachments.count < 4 else {
            showNotice(L("最多支持添加 4 张参考图", "Up to 4 reference images supported"), isError: false)
            return
        }
        let panel = NSOpenPanel()
        panel.title = L("添加参考图（风格 / 物体 / 人物）", "Add Reference Images")
        panel.allowedContentTypes = [.png, .jpeg, .webP, .tiff, .heic]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        guard panel.runModal() == .OK else { return }
        var added = 0
        for url in panel.urls {
            if editReferenceAttachments.count >= 4 { break }
            guard let img = NSImage(contentsOf: url),
                  let encoded = Self.encodeImageAsPNG(img) else { continue }
            let att = EditReferenceAttachment(
                label: url.lastPathComponent,
                pngBase64: encoded.base64,
                width: encoded.width,
                height: encoded.height
            )
            refThumbCache[att.id] = img
            editReferenceAttachments.append(att)
            added += 1
        }
        if added > 0 {
            showNotice(L("已添加 \(added) 张参考图", "Added \(added) reference image(s)"), isError: false)
        }
    }

    func removeReferenceAttachment(_ id: UUID) {
        editReferenceAttachments.removeAll { $0.id == id }
        refThumbCache.removeValue(forKey: id)
    }

    func clearEditSource() {
        withAnimation(.spring(response: 0.25, dampingFraction: 0.86)) {
            editSourceImage = nil
            editSourceItemID = nil
            editSourceBase64 = nil
            editSourceLabel = ""
            editReferenceAttachments.removeAll()
            refThumbCache.removeAll()
            editBeforeCompareImage = nil
            showEditResultPreview = false
            isComparingBefore = false
            resetMaskState()
        }
    }

    var editSourcePixelSize: (width: Int, height: Int) {
        guard let img = editSourceImage else { return (selectedSize, selectedSize) }
        if let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil),
           cg.width > 0, cg.height > 0 {
            return (cg.width, cg.height)
        }
        let w = Int(img.size.width.rounded())
        let h = Int(img.size.height.rounded())
        return (max(w, selectedSize), max(h, selectedSize))
    }

    private func resetMaskState() {
        maskBaseCGImage = nil
        maskOps.removeAll()
        maskUndoHistory.removeAll()
        maskRedoHistory.removeAll()
        maskRevision &+= 1
    }

    func pushMaskUndoSnapshot() {
        maskUndoHistory.append((maskBaseCGImage, maskOps))
        maskRedoHistory.removeAll()
        if maskUndoHistory.count > 30 {
            maskUndoHistory.removeFirst()
        }
    }

    func appendMaskOp(_ op: MaskAnnotationOp) {
        maskOps.append(op)
        maskRevision &+= 1
    }

    func undoMask() {
        guard let prev = maskUndoHistory.popLast() else { return }
        maskRedoHistory.append((maskBaseCGImage, maskOps))
        maskBaseCGImage = prev.0
        maskOps = prev.1
        maskRevision &+= 1
    }

    func redoMask() {
        guard let next = maskRedoHistory.popLast() else { return }
        maskUndoHistory.append((maskBaseCGImage, maskOps))
        maskBaseCGImage = next.0
        maskOps = next.1
        maskRevision &+= 1
    }

    func clearMask() {
        guard hasActiveMask else { return }
        pushMaskUndoSnapshot()
        maskBaseCGImage = nil
        maskOps.removeAll()
        maskRevision &+= 1
    }

    func invertMask() {
        pushMaskUndoSnapshot()
        maskOps.append(MaskAnnotationOp(kind: .invert))
        maskRevision &+= 1
    }

    func adjustBrushDiameter(delta: Double) {
        brushDiameterPx = min(max(brushDiameterPx + delta, 12.0), 120.0)
    }

    func renderCompositeMaskCGImage(width: Int, height: Int) -> CGImage? {
        Self.compositeMask(width: width, height: height, base: maskBaseCGImage, operations: maskOps)
    }

    // Studio and the canvas share the rasterizer, but retain separate selections and undo histories.
    nonisolated static func compositeMask(width: Int, height: Int, base: CGImage?,
                                          operations: [MaskAnnotationOp]) -> CGImage? {
        guard base != nil || !operations.isEmpty, width > 0, height > 0 else { return nil }
        let colorSpace = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }

        let fullRect = CGRect(x: 0, y: 0, width: width, height: height)
        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(fullRect)

        // Flip to top-left origin so normalized SwiftUI (x, y) coordinates map 1:1
        ctx.saveGState()
        ctx.translateBy(x: 0, y: CGFloat(height))
        ctx.scaleBy(x: 1, y: -1)

        if let base {
            // Draw base mask upright in flipped coordinates
            ctx.saveGState()
            ctx.translateBy(x: 0, y: CGFloat(height))
            ctx.scaleBy(x: 1, y: -1)
            ctx.draw(base, in: fullRect)
            ctx.restoreGState()
        }

        let wF = CGFloat(width)
        let hF = CGFloat(height)
        for op in operations {
            switch op.kind {
            case let .stroke(points, diameterFraction, isEraser):
                guard !points.isEmpty else { continue }
                let lineW = max(2.0, CGFloat(diameterFraction) * max(wF, hF))
                ctx.setLineCap(.round)
                ctx.setLineJoin(.round)
                ctx.setLineWidth(lineW)
                ctx.setStrokeColor(gray: isEraser ? 0.0 : 1.0, alpha: 1.0)
                ctx.setFillColor(gray: isEraser ? 0.0 : 1.0, alpha: 1.0)
                if points.count == 1 {
                    let pt = CGPoint(x: CGFloat(points[0].x) * wF, y: CGFloat(points[0].y) * hF)
                    let r = lineW / 2.0
                    ctx.fillEllipse(in: CGRect(x: pt.x - r, y: pt.y - r, width: lineW, height: lineW))
                } else {
                    ctx.beginPath()
                    ctx.move(to: CGPoint(x: CGFloat(points[0].x) * wF, y: CGFloat(points[0].y) * hF))
                    for pt in points.dropFirst() {
                        ctx.addLine(to: CGPoint(x: CGFloat(pt.x) * wF, y: CGFloat(pt.y) * hF))
                    }
                    ctx.strokePath()
                }
            case let .box(rect, isEraser):
                let cgRect = CGRect(
                    x: CGFloat(rect.x) * wF,
                    y: CGFloat(rect.y) * hF,
                    width: CGFloat(rect.width) * wF,
                    height: CGFloat(rect.height) * hF
                )
                ctx.setFillColor(gray: isEraser ? 0.0 : 1.0, alpha: 1.0)
                ctx.fill(cgRect)
            case .invert:
                if let ptr = ctx.data {
                    let buf = ptr.assumingMemoryBound(to: UInt8.self)
                    let total = width * height
                    for i in 0..<total {
                        buf[i] = 255 &- buf[i]
                    }
                }
            }
        }
        ctx.restoreGState()

        // Verify at least one non-zero pixel exists so fully-erased masks revert cleanly to full-image edit
        if let ptr = ctx.data {
            let buf = ptr.assumingMemoryBound(to: UInt8.self)
            let total = width * height
            var anyPainted = false
            var idx = 0
            while idx < total {
                if buf[idx] > 4 {
                    anyPainted = true
                    break
                }
                idx += 1
            }
            if !anyPainted { return nil }
        }
        return ctx.makeImage()
    }

    private func exportGrayscaleMaskBase64(width: Int, height: Int) -> String? {
        guard let cg = renderCompositeMaskCGImage(width: width, height: height) else { return nil }
        let rep = NSBitmapImageRep(cgImage: cg)
        guard let png = rep.representation(using: .png, properties: [:]) else { return nil }
        return "data:image/png;base64," + png.base64EncodedString()
    }

    private static func encodeImageAsPNG(_ img: NSImage) -> (base64: String, width: Int, height: Int)? {
        guard let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            guard let tiff = img.tiffRepresentation,
                  let rep = NSBitmapImageRep(data: tiff),
                  let png = rep.representation(using: .png, properties: [:]) else { return nil }
            return (png.base64EncodedString(), rep.pixelsWide, rep.pixelsHigh)
        }
        let rep = NSBitmapImageRep(cgImage: cg)
        guard let png = rep.representation(using: .png, properties: [:]) else { return nil }
        return (png.base64EncodedString(), cg.width, cg.height)
    }

    func runEditImage() {
        let trimmed = editPromptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            showNotice(L("请输入自然语言编辑指令", "Describe how you want to edit this image"), isError: true)
            return
        }
        guard let sourceImg = editSourceImage else {
            showNotice(L("请先导入源图片或从图库选择作品", "Import an image or select one from Gallery first"), isError: true)
            return
        }
        guard !isGenerating else { return }
        guard isServerOnline else {
            showNotice(L("推理服务未启动，请先启动本地引擎", "Engine offline — start the local engine first"), isError: true)
            return
        }

        ensureEditCapableModelSelected()
        let parsedSeed: Int? = {
            let s = seedText.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !s.isEmpty, let val = Int(s), val >= 0 else { return nil }
            return val
        }()

        let px = editSourcePixelSize
        let maskB64 = exportGrayscaleMaskBase64(width: max(px.width, 256), height: max(px.height, 256))
        let sourceB64Payload: String? = {
            if let b64 = editSourceBase64 { return b64 }
            if editSourceItemID == nil, let enc = Self.encodeImageAsPNG(sourceImg) { return enc.base64 }
            return nil
        }()

        let reqBody = EditImageRequestBody(
            prompt: trimmed,
            sourceImageBase64: sourceB64Payload,
            sourceImageID: sourceB64Payload == nil ? editSourceItemID : nil,
            referenceImagesBase64: editReferenceAttachments.map(\.pngBase64),
            maskImageBase64: maskB64,
            maskFeather: editMaskFeather,
            strength: editStrength,
            modelID: selectedModelID,
            presetID: selectedPresetID,
            width: selectedSize,
            height: selectedSize,
            seed: parsedSeed
        )

        let beforeSnapshot = sourceImg
        isGenerating = true
        generationStartedAt = Date()
        Task {
            defer {
                self.isGenerating = false
                self.generationStartedAt = nil
            }
            do {
                var item: GalleryItem = try await postJSON("/api/edit", body: reqBody, session: longSession)
                if let repoRoot {
                    let candidate = repoRoot.appendingPathComponent("outputs").appendingPathComponent(item.filename)
                    if FileManager.default.fileExists(atPath: candidate.path) {
                        item.localFilePath = candidate.path
                    }
                }
                withAnimation(.spring(response: 0.38, dampingFraction: 0.86)) {
                    self.editResultItem = item
                    self.editBeforeCompareImage = beforeSnapshot
                    self.showEditResultPreview = true
                    self.isComparingBefore = false
                    self.splitCompareFraction = 0.5
                    if self.studioMode == .edit {
                        self.activeStudioItem = item
                    }
                    self.seedText = String(item.seed)
                    self.galleryItems.removeAll(where: { $0.id == item.id })
                    self.galleryItems.insert(item, at: 0)
                    self.selectedGalleryItemID = item.id
                }
                NSHapticFeedbackManager.defaultPerformer.perform(.levelChange, performanceTime: .default)
                let sec = String(format: "%.1fs", item.telemetry.totalSeconds)
                let hitTag = item.telemetry.prefixCacheHit ? L(" · Prefix-KV 命中", " · Prefix-KV Hit") : ""
                showNotice(L("编辑完成 · \(sec)\(hitTag)", "Edit complete · \(sec)\(hitTag)"), isError: false)
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("编辑失败：\(error.localizedDescription)", "Edit failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func runAutoMask() {
        let query = autoMaskQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty, let sourceImg = editSourceImage, !isBusyGenerating else { return }
        guard isServerOnline else {
            showNotice(L("推理服务未启动，请先启动本地引擎", "Start the local engine first"), isError: true)
            return
        }
        ensureEditCapableModelSelected()
        let sourceB64Payload: String? = {
            if let b64 = editSourceBase64 { return b64 }
            if editSourceItemID == nil, let enc = Self.encodeImageAsPNG(sourceImg) { return enc.base64 }
            return nil
        }()
        let w = max(256, min(1024, Int(sourceImg.size.width > 0 ? sourceImg.size.width : CGFloat(selectedSize))))
        let h = max(256, min(1024, Int(sourceImg.size.height > 0 ? sourceImg.size.height : CGFloat(selectedSize))))

        let req = AutoMaskRequestBody(
            query: query,
            sourceImageBase64: sourceB64Payload,
            sourceImageID: sourceB64Payload == nil ? editSourceItemID : nil,
            modelID: selectedModelID,
            width: w,
            height: h
        )
        isRunningAutoMask = true
        showAutoMaskPopover = false
        showNotice(L("正在用 Qwen3-VL 定位“\(query)”…", "Locating \"\(query)\" with Qwen3-VL..."), isError: false)
        Task {
            defer { self.isRunningAutoMask = false }
            do {
                let resp: AutoMaskAPIResponse = try await postJSON("/api/auto-mask", body: req, session: longSession)
                let rawB64: String
                if let comma = resp.maskBase64.firstIndex(of: ",") {
                    rawB64 = String(resp.maskBase64[resp.maskBase64.index(after: comma)...])
                } else {
                    rawB64 = resp.maskBase64
                }
                guard let pngData = Data(base64Encoded: rawB64),
                      let maskImg = NSImage(data: pngData),
                      let cgMask = maskImg.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
                    showNotice(L("解析选区图像失败", "Failed to decode auto-mask PNG"), isError: true)
                    return
                }
                withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
                    self.pushMaskUndoSnapshot()
                    self.maskBaseCGImage = cgMask
                    self.maskOps.removeAll()
                    self.showEditResultPreview = false
                    self.maskRevision &+= 1
                }
                let sec = String(format: "%.1fs", resp.elapsedSeconds)
                showNotice(L("AI 已选定“\(query)” (\(sec))，可用画笔或橡皮微调", "Located \"\(query)\" (\(sec)) — refine with brush or eraser"), isError: false)
            } catch {
                showNotice(L("AI 选区失败：\(error.localizedDescription)", "Auto-mask failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func runEnhanceEditPrompt() {
        let trimmed = editPromptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let sourceImg = editSourceImage, !isBusyGenerating else { return }
        guard isServerOnline else {
            showNotice(L("推理服务未启动，请先启动本地引擎", "Start the local engine first"), isError: true)
            return
        }
        ensureEditCapableModelSelected()
        let sourceB64Payload: String? = {
            if let b64 = editSourceBase64 { return b64 }
            if editSourceItemID == nil, let enc = Self.encodeImageAsPNG(sourceImg) { return enc.base64 }
            return nil
        }()
        let px = editSourcePixelSize
        let maskB64 = exportGrayscaleMaskBase64(width: max(px.width, 256), height: max(px.height, 256))
        let req = EnhancePromptRequestBody(
            prompt: trimmed,
            sourceImageBase64: sourceB64Payload,
            sourceImageID: sourceB64Payload == nil ? editSourceItemID : nil,
            referenceImagesBase64: editReferenceAttachments.map(\.pngBase64),
            maskImageBase64: maskB64,
            modelID: selectedModelID
        )
        isEnhancingPrompt = true
        Task {
            defer { self.isEnhancingPrompt = false }
            do {
                let resp: EnhancePromptAPIResponse = try await postJSON("/api/enhance-prompt", body: req, session: longSession)
                if !resp.rewrittenPrompt.isEmpty {
                    self.editPromptText = resp.rewrittenPrompt
                    showNotice(L("已用 Qwen3-VL 润色编辑指令", "Edit instruction refined by Qwen3-VL"), isError: false)
                }
            } catch {
                showNotice(L("指令润色失败：\(error.localizedDescription)", "Prompt rewrite failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    // MARK: - Studio & Gallery Curation Management

    func randomizeSeed() {
        let value = Int.random(in: 10_000_000...2_147_483_646)
        seedText = String(value)
    }

    func reuseInStudio(_ item: GalleryItem) {
        withAnimation(.spring(response: 0.34, dampingFraction: 0.86)) {
            lightboxItemID = nil
            if item.isVideo {
                studioMode = .video
                activeVideoItem = item
                videoPromptText = item.prompt
                videoAudioPromptText = item.audioPrompt ?? ""
                selectedVideoSize = ModelSizeSpec(width: item.width, height: item.height)
                if let nf = item.numFrames {
                    selectedVideoFrames = nf
                }
                selectedVideoPresetID = (item.presetID == "exact") ? "exact" : "fast"
            } else if (item.isEditResult || item.sourceImageID != nil || item.beforeFilename != nil),
                      let beforeImg = resolveBeforeCompareImage(for: item) {
                ensureEditCapableModelSelected()
                studioMode = .edit
                editSourceImage = beforeImg
                editSourceItemID = item.sourceImageID
                editSourceBase64 = nil
                editSourceLabel = item.filename
                editBeforeCompareImage = beforeImg
                editResultItem = item
                editPromptText = item.prompt
                selectedSize = snapSupportedSize(max(item.width, item.height))
                showEditResultPreview = true
                isComparingBefore = false
                splitCompareFraction = 0.5
            } else {
                studioMode = .create
                activeCreateItem = item
                promptText = item.prompt
                if item.modelID != "minimax-h3-turbo" {
                    selectedModelID = item.modelID
                }
                selectedSize = snapSupportedSize(max(item.width, item.height))
                selectedPresetID = normalizedPreset(item.presetID)
            }
            seedText = String(item.seed)
            activeStudioItem = item
            selectedWorkspace = .studio
        }
        showNotice(L("已载入作品参数", "Parameters loaded into Studio"), isError: false)
    }

    func toggleGallerySelectionMode() {
        withAnimation(.spring(response: 0.26, dampingFraction: 0.84)) {
            isGallerySelectionMode.toggle()
            if !isGallerySelectionMode {
                selectedGalleryIDs.removeAll()
            }
        }
    }

    func toggleGalleryItemSelection(_ id: String) {
        if selectedGalleryIDs.contains(id) {
            selectedGalleryIDs.remove(id)
        } else {
            selectedGalleryIDs.insert(id)
        }
    }

    func selectAllFilteredGalleryItems() {
        let allIDs = Set(filteredGalleryItems.map(\.id))
        if selectedGalleryIDs == allIDs {
            selectedGalleryIDs.removeAll()
        } else {
            selectedGalleryIDs = allIDs
        }
    }

    func deleteGalleryItem(_ item: GalleryItem) {
        deleteGalleryItems(withIDs: [item.id])
    }

    func deleteSelectedGalleryItems() {
        let ids = Array(selectedGalleryIDs)
        guard !ids.isEmpty else { return }
        deleteGalleryItems(withIDs: ids)
        withAnimation(.spring(response: 0.26, dampingFraction: 0.84)) {
            selectedGalleryIDs.removeAll()
            isGallerySelectionMode = false
        }
    }

    func deleteGalleryItems(withIDs ids: [String]) {
        guard !ids.isEmpty else { return }
        let idSet = Set(ids)
        let targets = galleryItems.filter { idSet.contains($0.id) }
        let fm = FileManager.default

        // Move local PNG + JSON files to macOS Trash first so deletion is native & recoverable
        for item in targets {
            imageCache.removeObject(forKey: item.id as NSString)
            var fileURLs: [URL] = []
            if let localPath = item.localFilePath {
                let mediaURL = URL(fileURLWithPath: localPath)
                fileURLs.append(mediaURL)
                let jsonURL = mediaURL.deletingLastPathComponent().appendingPathComponent("\(item.id).json")
                fileURLs.append(jsonURL)
                if let pf = item.posterFilename {
                    fileURLs.append(mediaURL.deletingLastPathComponent().appendingPathComponent(pf))
                }
            } else if let repoRoot {
                let outDir = repoRoot.appendingPathComponent("outputs")
                fileURLs.append(outDir.appendingPathComponent(item.filename))
                fileURLs.append(outDir.appendingPathComponent("\(item.id).json"))
                if let pf = item.posterFilename {
                    fileURLs.append(outDir.appendingPathComponent(pf))
                }
                if let bf = item.beforeFilename {
                    fileURLs.append(outDir.appendingPathComponent(bf))
                } else {
                    fileURLs.append(outDir.appendingPathComponent("\(item.id).before.png"))
                }
            }

            for url in fileURLs where fm.fileExists(atPath: url.path) {
                do {
                    try fm.trashItem(at: url, resultingItemURL: nil)
                } catch {
                    try? fm.removeItem(at: url)
                }
            }
        }

        withAnimation(.spring(response: 0.3, dampingFraction: 0.85)) {
            galleryItems.removeAll { idSet.contains($0.id) }
            selectedGalleryIDs.subtract(idSet)

            if let cid = activeCreateItem?.id, idSet.contains(cid) {
                activeCreateItem = galleryItems.first(where: { !$0.isVideo })
            }
            if let vid = activeVideoItem?.id, idSet.contains(vid) {
                activeVideoItem = galleryItems.first(where: { $0.isVideo })
            }
            if let eid = editResultItem?.id, idSet.contains(eid) {
                editResultItem = nil
                editBeforeCompareImage = nil
                showEditResultPreview = false
            }
            if let activeID = activeStudioItem?.id, idSet.contains(activeID) {
                switch studioMode {
                case .video:
                    activeStudioItem = activeVideoItem
                case .edit:
                    activeStudioItem = editResultItem
                case .create:
                    activeStudioItem = activeCreateItem
                }
            }
            if let lbID = lightboxItemID, idSet.contains(lbID) {
                lightboxItemID = nil
            }
            if let selID = selectedGalleryItemID, idSet.contains(selID) {
                selectedGalleryItemID = filteredGalleryItems.first?.id
                if galleryItems.isEmpty {
                    showGalleryInspector = false
                }
            }
        }

        // Sync deletion with running backend server if online (in case localFilePath wasn't resolved)
        if isServerOnline {
            Task {
                _ = try? await postJSON(
                    "/api/gallery/delete",
                    body: BatchDeleteGalleryRequestBody(ids: ids),
                    session: fastSession
                ) as BatchDeleteGalleryResponse
            }
        }

        let count = targets.isEmpty ? ids.count : targets.count
        if count == 1 {
            showNotice(L("已将作品移至废纸篓", "Moved capture to Trash"), isError: false)
        } else {
            showNotice(L("已将 \(count) 张作品移至废纸篓", "Moved \(count) captures to Trash"), isError: false)
        }
    }

    func videoFileURL(for item: GalleryItem) -> URL? {
        guard item.isVideo else { return nil }
        let fm = FileManager.default
        if let path = item.localFilePath, fm.fileExists(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        if let repoRoot {
            let cand = repoRoot.appendingPathComponent("outputs").appendingPathComponent(item.filename)
            if fm.fileExists(atPath: cand.path) {
                return cand
            }
        }
        return URL(string: item.url, relativeTo: serverURL)?.absoluteURL
    }

    func cachedThumbnail(for item: GalleryItem) -> NSImage? {
        if let thumb = loadedThumbnails[item.id] {
            return thumb
        }
        if let full = imageCache.object(forKey: item.id as NSString) {
            return full
        }
        return nil
    }

    func requestThumbnail(for item: GalleryItem) {
        if loadedThumbnails[item.id] != nil
            || bufferedDecodedThumbnails[item.id] != nil
            || pendingThumbnailIDs.contains(item.id) {
            return
        }
        if let full = imageCache.object(forKey: item.id as NSString) {
            bufferedDecodedThumbnails[item.id] = full
            scheduleThumbnailFlush()
            return
        }
        pendingThumbnailIDs.insert(item.id)
        thumbnailDecodeQueue.append(item)
        pumpThumbnailDecodeQueue()
    }

    private func pumpThumbnailDecodeQueue() {
        let maxConcurrent = 4
        while activeThumbnailDecodes < maxConcurrent && !thumbnailDecodeQueue.isEmpty {
            let itemCopy = thumbnailDecodeQueue.removeFirst()
            let repo = self.repoRoot
            activeThumbnailDecodes += 1
            Task.detached(priority: .utility) {
                let decoded: CGImage? = Self.decodeThumbnailCGImage(for: itemCopy, repoRoot: repo, maxPixel: 560)
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.activeThumbnailDecodes = max(0, self.activeThumbnailDecodes - 1)
                    self.pendingThumbnailIDs.remove(itemCopy.id)
                    if let decoded {
                        let img = NSImage(cgImage: decoded, size: NSSize(width: decoded.width, height: decoded.height))
                        self.bufferedDecodedThumbnails[itemCopy.id] = img
                        self.scheduleThumbnailFlush()
                    }
                    self.pumpThumbnailDecodeQueue()
                }
            }
        }
    }

    private func scheduleThumbnailFlush() {
        guard thumbnailFlushTask == nil else { return }
        thumbnailFlushTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(65))
            await MainActor.run {
                guard let self else { return }
                self.thumbnailFlushTask = nil
                guard !self.bufferedDecodedThumbnails.isEmpty else { return }
                let batch = self.bufferedDecodedThumbnails
                self.bufferedDecodedThumbnails.removeAll(keepingCapacity: true)
                var merged = self.loadedThumbnails
                for (k, v) in batch {
                    merged[k] = v
                }
                if merged.count > 180 {
                    let excess = merged.count - 140
                    for key in merged.keys.prefix(excess) {
                        merged.removeValue(forKey: key)
                    }
                }
                self.loadedThumbnails = merged
            }
        }
    }

    private nonisolated static func decodeThumbnailCGImage(
        for item: GalleryItem,
        repoRoot: URL?,
        maxPixel: Int
    ) -> CGImage? {
        let fm = FileManager.default
        var fileURL: URL?
        if item.isVideo {
            if let pPath = item.localPosterPath, fm.fileExists(atPath: pPath) {
                fileURL = URL(fileURLWithPath: pPath)
            } else if let repoRoot, let pf = item.posterFilename {
                let candidate = repoRoot.appendingPathComponent("outputs").appendingPathComponent(pf)
                if fm.fileExists(atPath: candidate.path) {
                    fileURL = candidate
                }
            } else if let vPath = item.localFilePath, fm.fileExists(atPath: vPath) {
                return VideoPosterExtractor.extractFirstFrameCGImage(from: URL(fileURLWithPath: vPath), maxSize: CGFloat(maxPixel))
            } else if let repoRoot {
                let cand = repoRoot.appendingPathComponent("outputs").appendingPathComponent(item.filename)
                if fm.fileExists(atPath: cand.path) {
                    return VideoPosterExtractor.extractFirstFrameCGImage(from: cand, maxSize: CGFloat(maxPixel))
                }
            }
        } else {
            if let path = item.localFilePath, fm.fileExists(atPath: path) {
                fileURL = URL(fileURLWithPath: path)
            } else if let repoRoot {
                let cand = repoRoot.appendingPathComponent("outputs").appendingPathComponent(item.filename)
                if fm.fileExists(atPath: cand.path) {
                    fileURL = cand
                }
            }
        }
        guard let url = fileURL,
              let src = CGImageSourceCreateWithURL(url as CFURL, nil) else {
            return nil
        }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel
        ]
        return CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
    }

    func loadImage(for item: GalleryItem) -> NSImage? {
        let key = item.id as NSString
        if let cached = imageCache.object(forKey: key) {
            return cached
        }
        if item.isVideo {
            if let pPath = item.localPosterPath, let img = NSImage(contentsOfFile: pPath) {
                imageCache.setObject(img, forKey: key)
                return img
            }
            if let repoRoot, let pf = item.posterFilename {
                let pURL = repoRoot.appendingPathComponent("outputs").appendingPathComponent(pf)
                if let img = NSImage(contentsOfFile: pURL.path) {
                    imageCache.setObject(img, forKey: key)
                    return img
                }
            }
            if let vidURL = videoFileURL(for: item), vidURL.isFileURL,
               let frame0 = VideoPosterExtractor.extractFirstFrame(from: vidURL) {
                imageCache.setObject(frame0, forKey: key)
                return frame0
            }
            return nil
        }
        if let path = item.localFilePath, let img = NSImage(contentsOfFile: path) {
            imageCache.setObject(img, forKey: key)
            return img
        }
        if let repoRoot {
            let fallback = repoRoot.appendingPathComponent("outputs").appendingPathComponent(item.filename)
            if let img = NSImage(contentsOfFile: fallback.path) {
                imageCache.setObject(img, forKey: key)
                return img
            }
        }
        return nil
    }

    func revealInFinder(_ item: GalleryItem) {
        if let path = item.localFilePath, FileManager.default.fileExists(atPath: path) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
            return
        }
        if let repoRoot {
            let url = repoRoot.appendingPathComponent("outputs").appendingPathComponent(item.filename)
            if FileManager.default.fileExists(atPath: url.path) {
                NSWorkspace.shared.activateFileViewerSelecting([url])
                return
            }
        }
        showNotice(L("未找到本地图像文件", "Local image file not found"), isError: true)
    }

    func openOutputsFolder() {
        guard let repoRoot else { return }
        let dir = repoRoot.appendingPathComponent("outputs")
        NSWorkspace.shared.open(dir)
    }

    func saveArtwork(_ item: GalleryItem) {
        if item.isVideo {
            guard let srcURL = videoFileURL(for: item), srcURL.isFileURL else {
                showNotice(L("视频文件不可用", "Video file unavailable"), isError: true)
                return
            }
            let panel = NSSavePanel()
            panel.allowedContentTypes = [.mpeg4Movie]
            panel.nameFieldStringValue = item.filename
            panel.canCreateDirectories = true
            guard panel.runModal() == .OK, let dest = panel.url else { return }
            try? FileManager.default.removeItem(at: dest)
            do {
                try FileManager.default.copyItem(at: srcURL, to: dest)
                showNotice(L("已导出 \(dest.lastPathComponent)", "Saved \(dest.lastPathComponent)"), isError: false)
            } catch {
                showNotice(L("导出失败：\(error.localizedDescription)", "Failed to save MP4: \(error.localizedDescription)"), isError: true)
            }
            return
        }
        guard let img = loadImage(for: item) else {
            showNotice(L("图像数据不可用", "Image data unavailable"), isError: true)
            return
        }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = item.filename
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let dest = panel.url else { return }

        if let src = item.localFilePath {
            let srcURL = URL(fileURLWithPath: src)
            try? FileManager.default.removeItem(at: dest)
            do {
                try FileManager.default.copyItem(at: srcURL, to: dest)
                showNotice(L("已导出 \(dest.lastPathComponent)", "Saved \(dest.lastPathComponent)"), isError: false)
                return
            } catch {
                // Fall through to PNG representation
            }
        }

        if let tiff = img.tiffRepresentation,
           let rep = NSBitmapImageRep(data: tiff),
           let png = rep.representation(using: .png, properties: [:]) {
            do {
                try png.write(to: dest)
                showNotice(L("已导出 \(dest.lastPathComponent)", "Saved \(dest.lastPathComponent)"), isError: false)
            } catch {
                showNotice(L("保存失败：\(error.localizedDescription)", "Failed to save PNG: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func copyArtwork(_ item: GalleryItem) {
        guard let img = loadImage(for: item) else {
            showNotice(L("图像数据不可用", "Image data unavailable"), isError: true)
            return
        }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.writeObjects([img])
        showNotice(L("图像已复制", "Copied image"), isError: false)
    }

    func copyText(_ text: String, label: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        showNotice(L("已复制\(label)", "Copied \(label)"), isError: false)
    }

    func dismissNotice() {
        noticeTask?.cancel()
        withAnimation(.spring(response: 0.25, dampingFraction: 0.88)) {
            noticeMessage = nil
        }
    }

    func showNotice(_ message: String, isError: Bool) {
        noticeTask?.cancel()
        let cleaned = sanitizeErrorMessage(message)
        guard !cleaned.isEmpty else { return }
        withAnimation(.spring(response: 0.28, dampingFraction: 0.84)) {
            noticeMessage = cleaned
            noticeIsError = isError
        }
        noticeTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(isError ? 4.5 : 3.2))
            guard !Task.isCancelled else { return }
            withAnimation(.spring(response: 0.28, dampingFraction: 0.88)) {
                self?.noticeMessage = nil
            }
        }
    }

    private func sanitizeErrorMessage(_ raw: String) -> String {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasPrefix("{"), let data = text.data(using: .utf8),
           let extracted = Self.extractAPIErrorMessage(from: data) {
            text = extracted
        }
        let lower = text.lowercased()
        if lower.contains("weightloader") || lower.contains("safetensors") || lower.contains("no such file") || lower.contains("filenotfounderror") {
            return L("模型权重未下载完整，请重新点击下载以断点续传", "Model weights are incomplete — click Download to resume")
        }
        text = text.replacingOccurrences(of: "\\n", with: " ")
        if let tbRange = text.range(of: "Traceback (most recent call last)") {
            let prefix = String(text[..<tbRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            text = prefix.isEmpty ? L("引擎执行异常，请检查模型文件或重试", "Engine error — check model files and retry") : prefix
        }
        text = text
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty && !$0.allSatisfy { $0 == "~" || $0 == "^" || $0 == "-" } }
            .joined(separator: " ")
        while text.contains("  ") {
            text = text.replacingOccurrences(of: "  ", with: " ")
        }
        if text.count > 120 {
            let idx = text.index(text.startIndex, offsetBy: 118)
            text = String(text[..<idx]).trimmingCharacters(in: .whitespaces) + "…"
        }
        return text
    }

    private static func extractAPIErrorMessage(from data: Data) -> String? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        if let detailStr = obj["detail"] as? String, !detailStr.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return detailStr
        }
        if let detailObj = obj["detail"] as? [String: Any],
           let msg = detailObj["message"] as? String,
           !msg.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return msg
        }
        if let msg = obj["message"] as? String, !msg.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return msg
        }
        return nil
    }

    // MARK: - Preview Snapshot Hydration (Real Host Data Only)

    func configureForSnapshotPreview(preferredItemID: String? = nil) {
        refreshLocalSnapshot()

        let preferredIDs = [
            preferredItemID,
            "1796546535935_qwen-image-2.1-turbo_2043788479",
            "1796535760917_qwen-image-2.1-turbo_2026"
        ].compactMap { $0 }

        var chosen: GalleryItem?
        for pid in preferredIDs {
            if let hit = galleryItems.first(where: { $0.id == pid }) {
                chosen = hit
                break
            }
        }
        if chosen == nil {
            chosen = galleryItems.first
        }

        if chosen == nil, let repoRoot {
            let showcase = repoRoot.appendingPathComponent("docs/assets/showcase_grid.png")
            if FileManager.default.fileExists(atPath: showcase.path) {
                chosen = GalleryItem(
                    id: "showcase_grid",
                    filename: "showcase_grid.png",
                    url: "/outputs/showcase_grid.png",
                    createdAt: Int64(Date().timeIntervalSince1970 * 1000),
                    modelID: "qwen-image-2.1-turbo",
                    presetID: "balanced",
                    prompt: "Minimalist concrete architectural gallery with oblique golden dawn light across still water, medium format tilt-shift lens.",
                    width: 768,
                    height: 768,
                    seed: 2043788479,
                    telemetry: GenerationTelemetry(
                        textEncodeSeconds: 3.38,
                        ditSeconds: 20.84,
                        vaeSeconds: 2.00,
                        totalSeconds: 26.22,
                        peakMemoryGB: 21.07,
                        computedSteps: 5,
                        totalSteps: 8,
                        perStepSeconds: [5.17, 0.0, 4.22, 0.0, 0.0, 3.62, 3.52, 4.31],
                        backend: "Metal GPU + ANE (QKV+FFN, 32L)"
                    ),
                    localFilePath: showcase.path
                )
            }
        }

        if let chosen {
            self.activeCreateItem = chosen
            self.activeStudioItem = chosen
            self.promptText = chosen.prompt
            self.selectedModelID = chosen.modelID
            self.selectedSize = snapSupportedSize(chosen.width)
            self.selectedPresetID = normalizedPreset(chosen.presetID)
            self.seedText = String(chosen.seed)
            self.selectedGalleryItemID = chosen.id
            self.showGalleryInspector = true
            _ = loadImage(for: chosen)
        }

        self.isServerOnline = true
        self.serverStatus = ServerStatusResponse(
            state: "ready",
            detail: "Qwen-Image-2.1-Turbo ready (3.8s warm-up)",
            activeModel: selectedModelID,
            warmupSeconds: 3.8,
            elapsedSeconds: nil,
            progress: ServerProgress(step: 8, total: 8, stage: "Ready", percent: 100),
            lastError: nil,
            mcpCommand: LocalRepoDiscovery.resolveMCPCommand(repoRoot: repoRoot),
            aneCacheReady: models.contains(where: { $0.aneCacheStatus.isReady }),
            aneActive: true,
            hardware: nil
        )
        self.models = LocalRepoDiscovery.scanLocalModels(
            repoRoot: repoRoot,
            activeModelID: selectedModelID,
            customModelsDir: customModelsDir
        )
    }

    // MARK: - HTTP Helpers

    private func getJSON<T: Decodable>(_ path: String, session: URLSession) async throws -> T {
        guard let url = URL(string: path, relativeTo: serverURL) else {
            throw URLError(.badURL)
        }
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        let (data, response) = try await session.data(for: req)
        try validateHTTP(response, data: data)
        return try JSONDecoder().decode(T.self, from: data)
    }

    private func postJSON<Body: Encodable, T: Decodable>(
        _ path: String,
        body: Body,
        session: URLSession
    ) async throws -> T {
        guard let url = URL(string: path, relativeTo: serverURL) else {
            throw URLError(.badURL)
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        req.httpBody = try JSONEncoder().encode(body)
        let (data, response) = try await session.data(for: req)
        try validateHTTP(response, data: data)
        return try JSONDecoder().decode(T.self, from: data)
    }

    private func postEmpty<T: Decodable>(_ path: String, session: URLSession) async throws -> T {
        guard let url = URL(string: path, relativeTo: serverURL) else {
            throw URLError(.badURL)
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        let (data, response) = try await session.data(for: req)
        try validateHTTP(response, data: data)
        return try JSONDecoder().decode(T.self, from: data)
    }

    private func postEmptyRaw(_ path: String, session: URLSession) async throws -> Data {
        guard let url = URL(string: path, relativeTo: serverURL) else {
            throw URLError(.badURL)
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        let (data, response) = try await session.data(for: req)
        try validateHTTP(response, data: data)
        return data
    }

    private func validateHTTP(_ response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else {
            throw URLError(.badServerResponse)
        }
        guard (200...299).contains(http.statusCode) else {
            let rawMsg = Self.extractAPIErrorMessage(from: data)
                ?? String(data: data, encoding: .utf8)
                ?? "HTTP \(http.statusCode)"
            let cleanMsg = sanitizeErrorMessage(rawMsg)
            throw NSError(
                domain: "MLXHetTurboHTTP",
                code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: cleanMsg]
            )
        }
    }
}

private extension String {
    var splitlines: [Substring] {
        split(whereSeparator: \.isNewline)
    }
}

// MARK: - Local design canvas

extension EngineStore {
    func addToDesignBoard(_ item: GalleryItem) {
        selectedWorkspace = .canvas
        closeLightbox()
        Task {
            do {
                guard !item.isVideo, let url = item.localMediaURL(repoRoot: repoRoot) else {
                    throw CocoaError(.fileNoSuchFile)
                }
                try await designBoard.importImage(url, title: item.modelDisplayName, prompt: item.prompt)
            } catch {
                showNotice(L("无法添加图片", "Could not add image") + " · " + error.localizedDescription, isError: true)
            }
        }
    }

    var canvasModels: [ModelRecord] {
        models.filter { !$0.isVideoModel && (!designBoard.editingImage || $0.supportsEdit) }
    }

    var canvasModel: ModelRecord? {
        canvasModels.first { $0.id == designBoard.modelID }
            ?? canvasModels.first { $0.downloaded && $0.active }
            ?? canvasModels.first { $0.downloaded }
            ?? canvasModels.first
    }

    func generateOnCanvas() {
        let board = designBoard
        let brief = board.draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !board.readOnly, board.progress == nil, !isBusyGenerating, !isMutatingModel,
              !brief.isEmpty, isServerOnline, let model = canvasModel, model.downloaded else { return }
        let original = board.editingImage ? board.selected : nil
        guard !board.editingImage || original?.asset != nil else { return }
        let dims = board.ratio.dimensions(baseSize: 768)
        let directions = board.explore && original == nil ? [
            (L("极简留白", "Minimal"), "Minimal editorial composition, generous negative space, restrained palette."),
            (L("电影光影", "Cinematic"), "Cinematic photography, directional lighting, tactile textures, rich shadows."),
            (L("平面构成", "Graphic"), "Bold graphic composition, geometric shapes, screen-printed color blocks.")
        ] : [(original == nil ? L("新方案", "New concept") : L("改稿", "Revision"), "")]
        isGenerating = true
        generationStartedAt = Date()
        let batch = directions.count > 1 ? UUID() : nil
        board.progress = directions[0].0
        Task {
            defer {
                board.progress = nil
                isGenerating = false
                generationStartedAt = nil
            }
            do {
                for (index, direction) in directions.enumerated() {
                    board.progress = "\(direction.0)  \(index + 1)/\(directions.count)"
                    let prompt = direction.1.isEmpty ? brief : brief + "\n" + direction.1
                    var item: GalleryItem
                    if let asset = original?.asset {
                        let data = try Data(contentsOf: board.assetURL(asset))
                        let body = EditImageRequestBody(
                            prompt: prompt, sourceImageBase64: data.base64EncodedString(),
                            sourceImageID: nil, referenceImagesBase64: [], maskImageBase64: nil,
                            maskFeather: 0, strength: 1, modelID: model.id, presetID: model.defaultPreset,
                            width: nil, height: nil, seed: nil
                        )
                        item = try await postJSON("/api/edit", body: body, session: longSession)
                    } else {
                        let body = GenerateRequestBody(
                            prompt: prompt, modelID: model.id, presetID: model.defaultPreset,
                            width: dims.width, height: dims.height, seed: nil
                        )
                        item = try await postJSON("/api/generate", body: body, session: longSession)
                    }
                    guard let url = item.localMediaURL(repoRoot: repoRoot) else { throw CocoaError(.fileNoSuchFile) }
                    item.localFilePath = url.path
                    galleryItems.removeAll { $0.id == item.id }
                    galleryItems.insert(item, at: 0)
                    try await board.importImage(url, title: direction.0, prompt: prompt, source: original, batchID: batch)
                }
                if board.draft.trimmingCharacters(in: .whitespacesAndNewlines) == brief { board.draft = "" }
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("画布生成失败", "Generation failed") + " · " + error.localizedDescription, isError: true)
            }
        }
    }
}

extension EngineStore {
    var retouchModel: ModelRecord? {
        let options = models.filter { $0.supportsEdit && $0.capabilities.contains("inpaint") }
        return options.first { $0.downloaded && $0.active } ?? options.first { $0.downloaded } ?? options.first
    }

    func locateCanvasObject(_ query: String, source: CGImage) async throws -> CGImage {
        guard let model = retouchModel, model.downloaded, model.capabilities.contains("auto_mask"),
              isServerOnline, !isMutatingModel, !isBusyGenerating else { throw URLError(.resourceUnavailable) }
        isRunningAutoMask = true
        defer { isRunningAutoMask = false }
        let request = AutoMaskRequestBody(query: query, sourceImageBase64: try await RetouchIO.shared.png(source),
                                          sourceImageID: nil, modelID: model.id,
                                          width: min(1536, max(256, source.width)),
                                          height: min(1536, max(256, source.height)))
        let response: AutoMaskAPIResponse = try await postJSON("/api/auto-mask", body: request, session: longSession)
        let payload = response.maskBase64.split(separator: ",").last ?? ""
        guard response.ok, let data = Data(base64Encoded: String(payload)),
              let raw = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(raw, 0, nil) else { throw CocoaError(.fileReadCorruptFile) }
        return image
    }

    func inpaintCanvas(_ prompt: String, source: CGImage, mask: CGImage, feather: Int) async throws -> URL {
        guard let model = retouchModel, model.downloaded, isServerOnline,
              !isMutatingModel, !isBusyGenerating else { throw URLError(.resourceUnavailable) }
        isGenerating = true
        generationStartedAt = Date()
        defer {
            isGenerating = false
            generationStartedAt = nil
        }
        let body = EditImageRequestBody(prompt: prompt, sourceImageBase64: try await RetouchIO.shared.png(source),
            sourceImageID: nil, referenceImagesBase64: [], maskImageBase64: try await RetouchIO.shared.png(mask),
            maskFeather: feather, strength: 1, modelID: model.id, presetID: model.defaultPreset,
            width: nil, height: nil, seed: nil)
        var item: GalleryItem = try await postJSON("/api/edit", body: body, session: longSession)
        guard let file = item.localMediaURL(repoRoot: repoRoot) else { throw CocoaError(.fileReadNoSuchFile) }
        item.localFilePath = file.path
        galleryItems.removeAll { $0.id == item.id }
        galleryItems.insert(item, at: 0)
        return file
    }
}
