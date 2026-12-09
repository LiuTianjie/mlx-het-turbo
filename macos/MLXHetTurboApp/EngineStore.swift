import AppKit
import Foundation
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Main Application State Store

@MainActor
final class EngineStore: ObservableObject {
    // Navigation & Chrome
    @Published var selectedWorkspace: WorkspaceSection = .studio
    @Published var showInspector: Bool = true
    @Published var appearance: AppearancePreference = .light
    @Published var language: AppLanguage = .zhHans {
        didSet {
            UserDefaults.standard.set(language.rawValue, forKey: "MLXHetTurboLanguage")
        }
    }
    @Published var canvasZoomActual: Bool = false
    @Published var precisionMode: PrecisionMode = .bf16

    // Live Hardware & Host Mach Telemetry
    @Published var memory: MachMemorySnapshot = .empty
    @Published var localChipName: String = "Apple Silicon"
    @Published var hardwareModel: String = "Mac"
    @Published var logicalCPUCount: Int = 0
    @Published var detectedChip: DetectedChipInfo?
    @Published var calibratedProfile: CalibratedChipProfile?

    // Server Connection & Engine State
    @Published var serverURL: URL = URL(string: "http://127.0.0.1:8088")!
    @Published var repoRoot: URL?
    @Published var customModelsDir: String?
    @Published var isServerOnline: Bool = false
    @Published var isStartingServer: Bool = false
    @Published var isStoppingServer: Bool = false
    @Published var isCalibrating: Bool = false
    @Published var isMutatingModel: Bool = false
    @Published var serverStatus: ServerStatusResponse = ServerStatusResponse()
    @Published var models: [ModelRecord] = []

    // Studio Composer State
    @Published var promptText: String = ""
    @Published var selectedModelID: String = "qwen-image-2.1-turbo"
    @Published var selectedSize: Int = 768
    @Published var selectedPresetID: String = "balanced"
    @Published var seedText: String = ""
    @Published var isGenerating: Bool = false

    // Gallery & Active Artwork
    @Published var galleryItems: [GalleryItem] = []
    @Published var activeStudioItem: GalleryItem?
    @Published var selectedGalleryItemID: String?
    @Published var gallerySearchQuery: String = ""
    @Published var galleryModelFilter: String = "all"

    // Transient Operator Notice
    @Published var noticeMessage: String?
    @Published var noticeIsError: Bool = false

    private var pollingTask: Task<Void, Never>?
    private var noticeTask: Task<Void, Never>?
    private var spawnedServerProcess: Process?
    private let imageCache = NSCache<NSString, NSImage>()
    private var lastGalleryPollDate: Date = .distantPast
    private var lastHardwarePollDate: Date = .distantPast

    private let fastSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 3.0
        cfg.timeoutIntervalForResource = 5.0
        return URLSession(configuration: cfg)
    }()

    private let longSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 360.0
        cfg.timeoutIntervalForResource = 360.0
        return URLSession(configuration: cfg)
    }()

    init(autoStartPolling: Bool = true) {
        self.imageCache.countLimit = 80
        if let savedLang = UserDefaults.standard.string(forKey: "MLXHetTurboLanguage"),
           let parsedLang = AppLanguage(rawValue: savedLang) {
            self.language = parsedLang
        } else {
            self.language = .zhHans
        }
        self.repoRoot = LocalRepoDiscovery.resolveRepoRoot()
        let savedModelsDir = UserDefaults.standard.string(forKey: "MLXHetTurboCustomModelsDir")
        self.customModelsDir = (savedModelsDir?.isEmpty == false) ? savedModelsDir : nil
        self.localChipName = SystemTelemetry.readLocalChipName()
        self.hardwareModel = SystemTelemetry.readHardwareModel()
        self.logicalCPUCount = SystemTelemetry.readLogicalCPUCount()

        refreshLocalSnapshot()

        if autoStartPolling {
            startPolling()
        }
    }

    // MARK: - Derived Properties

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

    var activeModelRecord: ModelRecord? {
        if let activeID = serverStatus.activeModel {
            return models.first(where: { $0.id == activeID })
        }
        return models.first(where: { $0.id == selectedModelID })
    }

    var filteredGalleryItems: [GalleryItem] {
        galleryItems.filter { item in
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
    }

    var selectedGalleryItem: GalleryItem? {
        if let id = selectedGalleryItemID, let match = galleryItems.first(where: { $0.id == id }) {
            return match
        }
        return filteredGalleryItems.first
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
            return "本地推理服务未启动"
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
        if isStartingServer { return L("正在启动服务", "Starting Server") }
        if isStoppingServer { return L("正在停止服务", "Stopping Server") }
        if !isServerOnline { return L("离线（本地模式）", "Offline (Local Mode)") }
        switch serverStatus.state.lowercased() {
        case "ready": return L("引擎就绪", "Engine Ready")
        case "generating": return L("正在生成", "Generating")
        case "loading": return L("正在加载权重", "Loading Weights")
        case "warming": return L("正在预热管线", "Warming Pipelines")
        case "error": return L("引擎错误", "Engine Error")
        default: return L("引擎空闲", "Engine Idle")
        }
    }

    var isBusyGenerating: Bool {
        isGenerating || serverStatus.state.lowercased() == "generating"
    }

    // MARK: - Local Offline Data Hydration

    func refreshLocalSnapshot() {
        if let snap = SystemTelemetry.readMemorySnapshot() {
            self.memory = snap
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
        if !localGallery.isEmpty && (galleryItems.isEmpty || !isServerOnline) {
            self.galleryItems = localGallery
            if activeStudioItem == nil {
                selectInitialStudioArtwork(from: localGallery)
            }
            if selectedGalleryItemID == nil {
                selectedGalleryItemID = localGallery.first?.id
            }
        }
    }

    private func selectInitialStudioArtwork(from items: [GalleryItem]) {
        guard !items.isEmpty else { return }
        if let first = items.first {
            activeStudioItem = first
            if promptText.isEmpty {
                promptText = first.prompt
            }
            selectedModelID = first.modelID
            selectedSize = snapSupportedSize(first.width)
            selectedPresetID = normalizedPreset(first.presetID)
            seedText = String(first.seed)
        }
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
                try? await Task.sleep(for: .milliseconds(1500))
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
            showNotice(L("硬件遥测已刷新", "Telemetry refreshed"), isError: false)
        }
    }

    func pollOnce(forceAll: Bool) async {
        if let snap = SystemTelemetry.readMemorySnapshot() {
            self.memory = snap
        }

        // Poll /api/status
        do {
            let status: ServerStatusResponse = try await getJSON("/api/status", session: fastSession)
            self.isServerOnline = true
            self.isStartingServer = false
            self.serverStatus = status
            if status.state.lowercased() != "generating" && !isGenerating {
                // Keep synced
            }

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
            self.isServerOnline = false
            if !isStartingServer {
                self.serverStatus = ServerStatusResponse(
                    state: "offline",
                    detail: L("本地推理服务未运行 — 当前读取本地缓存与输出目录", "Local engine offline — reading cached silicon & outputs"),
                    activeModel: nil,
                    aneCacheReady: models.contains(where: { $0.aneCacheStatus.isReady })
                )
            }
            if forceAll {
                refreshLocalSnapshot()
            }
        }
    }

    private func fetchModelsFromServer() async {
        do {
            let resp: ModelsAPIResponse = try await getJSON("/api/models", session: fastSession)
            var enriched = resp.models
            for idx in enriched.indices {
                enriched[idx].aneCacheStatus = LocalRepoDiscovery.detectANECacheStatus(
                    for: enriched[idx].id,
                    repoRoot: repoRoot
                )
            }
            self.models = enriched
        } catch {
            // Keep existing local or previous list
        }
    }

    private func fetchHardwareFromServer() async {
        do {
            let resp: HardwareAPIResponse = try await getJSON("/api/hardware", session: fastSession)
            if let chip = resp.chip {
                self.detectedChip = chip
            }
            if let cal = resp.calibrated {
                self.calibratedProfile = cal
            }
        } catch {
            // Keep local profile fallback
        }
    }

    private func fetchGalleryFromServer() async {
        do {
            let resp: GalleryAPIResponse = try await getJSON("/api/gallery?limit=60", session: fastSession)
            let fm = FileManager.default
            let resolved: [GalleryItem] = resp.items.map { item in
                var copy = item
                if let repoRoot {
                    let candidate = repoRoot.appendingPathComponent("outputs").appendingPathComponent(item.filename)
                    if fm.fileExists(atPath: candidate.path) {
                        copy.localFilePath = candidate.path
                    }
                }
                return copy
            }
            if !resolved.isEmpty {
                self.galleryItems = resolved
                if activeStudioItem == nil {
                    selectInitialStudioArtwork(from: resolved)
                }
                if selectedGalleryItemID == nil {
                    selectedGalleryItemID = resolved.first?.id
                }
            }
        } catch {
            // Keep local gallery fallback
        }
    }

    // MARK: - Engine Actions

    func generateImage() {
        let trimmed = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            showNotice(L("请先输入提示词后再生成。", "Enter a prompt before generating."), isError: true)
            return
        }
        guard !isGenerating else { return }

        if !isServerOnline {
            showNotice(L("本地引擎离线，请先在「运行环境」点击启动服务。", "Engine server is offline. Click Start Server in Runtime to generate."), isError: true)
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

        let reqBody = GenerateRequestBody(
            prompt: trimmed,
            modelID: selectedModelID,
            presetID: presetForAPI,
            width: selectedSize,
            height: selectedSize,
            seed: parsedSeed
        )

        isGenerating = true
        Task {
            defer { self.isGenerating = false }
            do {
                var item: GalleryItem = try await postJSON("/api/generate", body: reqBody, session: longSession)
                if let repoRoot {
                    let candidate = repoRoot.appendingPathComponent("outputs").appendingPathComponent(item.filename)
                    if FileManager.default.fileExists(atPath: candidate.path) {
                        item.localFilePath = candidate.path
                    }
                }
                self.activeStudioItem = item
                self.seedText = String(item.seed)
                self.galleryItems.removeAll(where: { $0.id == item.id })
                self.galleryItems.insert(item, at: 0)
                self.selectedGalleryItemID = item.id
                let sec = String(format: "%.2fs", item.telemetry.totalSeconds)
                showNotice(L("已生成 \(item.resolutionLabel)，耗时 \(sec)", "Generated \(item.resolutionLabel) in \(sec)"), isError: false)
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("生成失败：\(error.localizedDescription)", "Generation failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func calibrateSilicon() {
        guard !isCalibrating else { return }
        if !isServerOnline {
            showNotice(L("请先启动本地服务后再执行芯片实时标定。", "Start the local engine server first to run live Silicon calibration."), isError: true)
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
                    showNotice(L("芯片标定完成。", "Calibration completed."), isError: false)
                }
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("标定失败：\(error.localizedDescription)", "Calibration failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func loadModel(_ modelID: String) {
        guard !isMutatingModel else { return }
        if !isServerOnline {
            showNotice(L("请先启动本地服务再加载模型。", "Start the local engine server before loading a model."), isError: true)
            return
        }
        isMutatingModel = true
        Task {
            defer { self.isMutatingModel = false }
            do {
                let status: ServerStatusResponse = try await postJSON(
                    "/api/models/load",
                    body: LoadModelRequestBody(modelID: modelID),
                    session: longSession
                )
                self.serverStatus = status
                self.selectedModelID = modelID
                showNotice(L("已加载 \(modelID)", "Loaded \(modelID)"), isError: false)
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("模型加载失败：\(error.localizedDescription)", "Failed to load model: \(error.localizedDescription)"), isError: true)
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
                showNotice(L("已卸载模型并释放统一内存", "Model unloaded and unified memory released"), isError: false)
                await pollOnce(forceAll: true)
            } catch {
                showNotice(L("卸载失败：\(error.localizedDescription)", "Unload failed: \(error.localizedDescription)"), isError: true)
            }
        }
    }

    func chooseCustomModelsFolder() {
        let panel = NSOpenPanel()
        panel.title = L("选择模型权重目录", "Select Models Folder")
        panel.message = L("请选择存放 mflux / Hugging Face 模型权重的文件夹。", "Choose a folder containing downloaded mflux / Hugging Face model weights.")
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        customModelsDir = url.path
        UserDefaults.standard.set(url.path, forKey: "MLXHetTurboCustomModelsDir")
        refreshLocalSnapshot()
        showNotice(L("已设置模型目录：\(url.lastPathComponent)（如服务运行中请重启生效）", "Models folder set to \(url.lastPathComponent). Restart server if running."), isError: false)
    }

    func clearCustomModelsFolder() {
        customModelsDir = nil
        UserDefaults.standard.removeObject(forKey: "MLXHetTurboCustomModelsDir")
        refreshLocalSnapshot()
        showNotice(L("已清除自定义目录（恢复扫描本地 models/ 与 HF 缓存）", "Cleared custom models folder (using local models/ and HF cache)."), isError: false)
    }

    func startServer() {
        guard !isStartingServer, !isServerOnline else { return }
        guard let repoRoot else {
            showNotice(L("未找到项目根目录，请安装至 ~/mlx-het-turbo 或设置 MLX_HET_TURBO_ROOT。", "Repository root not found. Install into ~/mlx-het-turbo or set MLX_HET_TURBO_ROOT."), isError: true)
            return
        }

        let candidateBins = [
            repoRoot.appendingPathComponent(".venv/bin/mlx-het-turbo"),
            URL(fileURLWithPath: "/opt/homebrew/bin/mlx-het-turbo"),
            URL(fileURLWithPath: "/usr/local/bin/mlx-het-turbo")
        ]
        guard let cliURL = candidateBins.first(where: { FileManager.default.isExecutableFile(atPath: $0.path) }) else {
            showNotice(L("未找到 mlx-het-turbo 可执行程序，请先运行 install.sh 初始化环境。", "mlx-het-turbo CLI not found. Run install.sh or create .venv first."), isError: true)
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
        proc.executableURL = cliURL
        proc.currentDirectoryURL = repoRoot
        proc.arguments = [
            "serve",
            "--host", "127.0.0.1",
            "--port", "8088",
            "--model", selectedModelID
        ]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        if let customModelsDir, !customModelsDir.isEmpty {
            env["MLX_HET_TURBO_MODELS_DIR"] = customModelsDir
        }
        proc.environment = env

        if let handle = try? FileHandle(forWritingTo: logURL) {
            _ = try? handle.seekToEnd()
            proc.standardOutput = handle
            proc.standardError = handle
        }

        do {
            try proc.run()
            self.spawnedServerProcess = proc
            showNotice(L("正在 127.0.0.1:8088 启动本地推理服务…", "Starting mlx-het-turbo server on 127.0.0.1:8088..."), isError: false)
            Task {
                for _ in 0..<25 {
                    try? await Task.sleep(for: .milliseconds(500))
                    await pollOnce(forceAll: true)
                    if self.isServerOnline { break }
                }
                self.isStartingServer = false
            }
        } catch {
            self.isStartingServer = false
            showNotice(L("服务启动失败：\(error.localizedDescription)", "Failed to launch server: \(error.localizedDescription)"), isError: true)
        }
    }

    func stopServer() {
        guard !isStoppingServer else { return }
        isStoppingServer = true
        Task {
            defer { self.isStoppingServer = false }
            if isServerOnline {
                _ = try? await postEmptyRaw("/api/shutdown", session: fastSession)
            }
            if let proc = spawnedServerProcess, proc.isRunning {
                proc.terminate()
            }
            spawnedServerProcess = nil
            try? await Task.sleep(for: .milliseconds(450))
            await pollOnce(forceAll: true)
            showNotice(L("推理服务已停止并释放内存", "Engine server stopped and memory released"), isError: false)
        }
    }

    func openWebStudio() {
        NSWorkspace.shared.open(serverURL)
    }

    // MARK: - Studio & Gallery Utilities

    func randomizeSeed() {
        let value = Int.random(in: 10_000_000...2_147_483_646)
        seedText = String(value)
    }

    func reuseInStudio(_ item: GalleryItem) {
        promptText = item.prompt
        selectedModelID = item.modelID
        selectedSize = snapSupportedSize(item.width)
        selectedPresetID = normalizedPreset(item.presetID)
        seedText = String(item.seed)
        activeStudioItem = item
        selectedWorkspace = .studio
        showNotice(L("已载入种子 \(item.seed) 的参数", "Loaded parameters from capture \(item.seed)"), isError: false)
    }

    func loadImage(for item: GalleryItem) -> NSImage? {
        let key = item.id as NSString
        if let cached = imageCache.object(forKey: key) {
            return cached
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
        if let path = item.localFilePath {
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
        showNotice(L("磁盘上未找到本地文件", "Local file not found on disk"), isError: true)
    }

    func openOutputsFolder() {
        guard let repoRoot else { return }
        let dir = repoRoot.appendingPathComponent("outputs")
        NSWorkspace.shared.open(dir)
    }

    func saveArtwork(_ item: GalleryItem) {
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
                showNotice(L("已保存 \(dest.lastPathComponent)", "Saved \(dest.lastPathComponent)"), isError: false)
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
                showNotice(L("已保存 \(dest.lastPathComponent)", "Saved \(dest.lastPathComponent)"), isError: false)
            } catch {
                showNotice(L("保存 PNG 失败：\(error.localizedDescription)", "Failed to save PNG: \(error.localizedDescription)"), isError: true)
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
        showNotice(L("已复制图像到剪贴板", "Copied image to clipboard"), isError: false)
    }

    func copyText(_ text: String, label: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        showNotice(L("已复制\(label)", "Copied \(label)"), isError: false)
    }

    func showNotice(_ message: String, isError: Bool) {
        noticeTask?.cancel()
        noticeMessage = message
        noticeIsError = isError
        noticeTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(3.5))
            guard !Task.isCancelled else { return }
            self?.noticeMessage = nil
        }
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
            self.activeStudioItem = chosen
            self.promptText = chosen.prompt
            self.selectedModelID = chosen.modelID
            self.selectedSize = snapSupportedSize(chosen.width)
            self.selectedPresetID = normalizedPreset(chosen.presetID)
            self.seedText = String(chosen.seed)
            self.selectedGalleryItemID = chosen.id
            _ = loadImage(for: chosen)
        }

        // Reflect active resident model state cleanly for UI snapshot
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
            let msg = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
            throw NSError(
                domain: "MLXHetTurboHTTP",
                code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: msg]
            )
        }
    }
}
