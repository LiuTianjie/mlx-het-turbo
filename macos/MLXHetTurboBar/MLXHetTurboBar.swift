import AppKit
import Darwin
import Foundation
import SwiftUI

// MARK: - Native Mach & Sysctl System Telemetry (Zero Shell Spawning)

enum MemoryPressureLevel: String, Sendable {
    case normal = "Normal"
    case warning = "Warning"
    case critical = "Critical"

    var color: Color {
        switch self {
        case .normal: return .green
        case .warning: return .orange
        case .critical: return .red
        }
    }
}

struct MachMemorySnapshot: Sendable {
    let totalGB: Double
    let activeGB: Double
    let wiredGB: Double
    let compressedGB: Double
    let inactiveGB: Double
    let rawFreeGB: Double
    let availableGB: Double
    let usedGB: Double
    let swapUsedGB: Double
    let swapTotalGB: Double
    let swapEncrypted: Bool
    let pressure: MemoryPressureLevel
    let pageSizeBytes: UInt64

    var activeFraction: Double { clampFraction(activeGB / max(totalGB, 0.001)) }
    var wiredFraction: Double { clampFraction(wiredGB / max(totalGB, 0.001)) }
    var compressedFraction: Double { clampFraction(compressedGB / max(totalGB, 0.001)) }
    var usedPercentage: Double { clampFraction(usedGB / max(totalGB, 0.001)) }

    private func clampFraction(_ value: Double) -> Double {
        min(max(value, 0.0), 1.0)
    }

    static let empty = MachMemorySnapshot(
        totalGB: 0,
        activeGB: 0,
        wiredGB: 0,
        compressedGB: 0,
        inactiveGB: 0,
        rawFreeGB: 0,
        availableGB: 0,
        usedGB: 0,
        swapUsedGB: 0,
        swapTotalGB: 0,
        swapEncrypted: false,
        pressure: .normal,
        pageSizeBytes: 16_384
    )
}

enum SystemTelemetry {
    private static let bytesPerGB: Double = 1_073_741_824.0

    static func readMemorySnapshot() -> MachMemorySnapshot? {
        let totalBytes = ProcessInfo.processInfo.physicalMemory
        guard totalBytes > 0 else { return nil }

        let hostPort = mach_host_self()
        defer {
            mach_port_deallocate(mach_task_self_, hostPort)
        }

        var pageSize: vm_size_t = 0
        guard host_page_size(hostPort, &pageSize) == KERN_SUCCESS, pageSize > 0 else {
            return nil
        }

        var vmStats = vm_statistics64()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64>.stride / MemoryLayout<integer_t>.stride
        )
        let kr = withUnsafeMutablePointer(to: &vmStats) { statsPtr in
            statsPtr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                host_statistics64(hostPort, HOST_VM_INFO64, intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }

        let pageBytes = UInt64(pageSize)
        let activeBytes = UInt64(vmStats.active_count) * pageBytes
        let wiredBytes = UInt64(vmStats.wire_count) * pageBytes
        let compressedBytes = UInt64(vmStats.compressor_page_count) * pageBytes
        let inactiveBytes = UInt64(vmStats.inactive_count) * pageBytes
        let rawFreeBytes = UInt64(vmStats.free_count) * pageBytes

        // Activity Monitor style Memory Used = (internal - purgeable) + wired + compressed
        let internalPages = UInt64(vmStats.internal_page_count)
        let purgeablePages = UInt64(vmStats.purgeable_count)
        let appPages = internalPages > purgeablePages ? (internalPages - purgeablePages) : 0
        let appBytes = appPages * pageBytes
        let activityUsedBytes = min(totalBytes, appBytes + wiredBytes + compressedBytes)

        let accountedActiveWiredComp = activeBytes + wiredBytes + compressedBytes
        let availableBytes = totalBytes > accountedActiveWiredComp
            ? (totalBytes - accountedActiveWiredComp)
            : rawFreeBytes

        let swap = readSwapUsage()
        let pressure = readMemoryPressureLevel()

        return MachMemorySnapshot(
            totalGB: Double(totalBytes) / bytesPerGB,
            activeGB: Double(activeBytes) / bytesPerGB,
            wiredGB: Double(wiredBytes) / bytesPerGB,
            compressedGB: Double(compressedBytes) / bytesPerGB,
            inactiveGB: Double(inactiveBytes) / bytesPerGB,
            rawFreeGB: Double(rawFreeBytes) / bytesPerGB,
            availableGB: Double(availableBytes) / bytesPerGB,
            usedGB: Double(activityUsedBytes) / bytesPerGB,
            swapUsedGB: swap.usedGB,
            swapTotalGB: swap.totalGB,
            swapEncrypted: swap.encrypted,
            pressure: pressure,
            pageSizeBytes: pageBytes
        )
    }

    static func readSwapUsage() -> (usedGB: Double, totalGB: Double, encrypted: Bool) {
        var swap = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        let rc = sysctlbyname("vm.swapusage", &swap, &size, nil, 0)
        guard rc == 0 else {
            return (0.0, 0.0, false)
        }
        return (
            usedGB: Double(swap.xsu_used) / bytesPerGB,
            totalGB: Double(swap.xsu_total) / bytesPerGB,
            encrypted: swap.xsu_encrypted != 0
        )
    }

    static func readMemoryPressureLevel() -> MemoryPressureLevel {
        var level: Int32 = 1
        var size = MemoryLayout<Int32>.size
        let rc = sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0)
        guard rc == 0 else { return .normal }
        switch level {
        case 4...: return .critical
        case 2...3: return .warning
        default: return .normal
        }
    }

    static func readLocalChipName() -> String {
        var size = 0
        guard sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0, size > 1 else {
            return "Apple Silicon"
        }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname("machdep.cpu.brand_string", &buffer, &size, nil, 0) == 0 else {
            return "Apple Silicon"
        }
        let raw = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        let decoded = String(decoding: raw, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return decoded.isEmpty ? "Apple Silicon" : decoded
    }
}

// MARK: - Server API Data Contracts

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
        case aneCacheReady = "ane_cache_ready"
        case aneActive = "ane_active"
        case hardware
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
        self.aneCacheReady = try c.decodeIfPresent(Bool.self, forKey: .aneCacheReady) ?? false
        self.aneActive = try c.decodeIfPresent(Bool.self, forKey: .aneActive) ?? false
        self.hardware = try c.decodeIfPresent(ServerHardware.self, forKey: .hardware)
    }
}

struct ServerModelInfo: Decodable, Identifiable, Sendable, Equatable {
    let id: String
    let name: String
    let tagline: String
    let parameters: String
    let downloaded: Bool
    let active: Bool

    enum CodingKeys: String, CodingKey {
        case id, name, tagline, parameters, downloaded, active
    }

    init(
        id: String,
        name: String,
        tagline: String = "",
        parameters: String = "",
        downloaded: Bool,
        active: Bool
    ) {
        self.id = id
        self.name = name
        self.tagline = tagline
        self.parameters = parameters
        self.downloaded = downloaded
        self.active = active
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(String.self, forKey: .id)
        self.name = try c.decodeIfPresent(String.self, forKey: .name) ?? id
        self.tagline = try c.decodeIfPresent(String.self, forKey: .tagline) ?? ""
        self.parameters = try c.decodeIfPresent(String.self, forKey: .parameters) ?? ""
        self.downloaded = try c.decodeIfPresent(Bool.self, forKey: .downloaded) ?? false
        self.active = try c.decodeIfPresent(Bool.self, forKey: .active) ?? false
    }
}

struct ServerModelsResponse: Decodable, Sendable {
    let models: [ServerModelInfo]
    let status: ServerStatusResponse?
}

struct LoadModelPayload: Encodable, Sendable {
    let modelId: String

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
    }
}

// MARK: - Engine UI State Presentation

enum EngineBadgeState: String, Sendable, Equatable {
    case ready = "Running · Ready"
    case idle = "Running · Idle"
    case generating = "Generating"
    case loading = "Loading"
    case error = "Error"
    case stopped = "Stopped"

    var dotColor: Color {
        switch self {
        case .ready: return .green
        case .idle: return .teal
        case .generating: return .indigo
        case .loading: return .orange
        case .error: return .red
        case .stopped: return .secondary
        }
    }

    var pillBackground: Color {
        switch self {
        case .ready: return Color.green.opacity(0.14)
        case .idle: return Color.teal.opacity(0.14)
        case .generating: return Color.indigo.opacity(0.15)
        case .loading: return Color.orange.opacity(0.15)
        case .error: return Color.red.opacity(0.15)
        case .stopped: return Color.primary.opacity(0.07)
        }
    }

    var isBusy: Bool {
        self == .generating || self == .loading
    }

    var isRunning: Bool {
        self != .stopped
    }

    static func from(serverStatus: ServerStatusResponse?, isStartingServer: Bool) -> EngineBadgeState {
        guard let status = serverStatus else {
            return isStartingServer ? .loading : .stopped
        }
        switch status.state.lowercased() {
        case "ready": return .ready
        case "generating": return .generating
        case "loading", "warming": return .loading
        case "error": return .error
        case "stopped": return .stopped
        default: return .idle
        }
    }
}

// MARK: - Repo Root & Offline Catalog Helpers

enum RepoLocator {
    private struct KnownModelDescriptor {
        let id: String
        let name: String
        let parameters: String
        let localDirHints: [String]
    }

    private static let fallbackCatalog: [KnownModelDescriptor] = [
        KnownModelDescriptor(
            id: "z-image-turbo",
            name: "Z-Image-Turbo",
            parameters: "6.0B DiT",
            localDirHints: ["z-image-turbo-mflux-q8", "z-image-turbo"]
        ),
        KnownModelDescriptor(
            id: "qwen-image-2.1-turbo",
            name: "Qwen-Image-2.1-Turbo",
            parameters: "7.0B DiT",
            localDirHints: ["Qwen-Image-2.1-Turbo-mflux-8bit", "qwen-image-2.1-turbo"]
        ),
        KnownModelDescriptor(
            id: "flux-schnell",
            name: "FLUX.1-schnell",
            parameters: "12.0B DiT",
            localDirHints: ["flux-schnell-mflux-4bit", "flux-schnell-mflux-8bit", "FLUX.1-schnell", "flux-schnell"]
        ),
    ]

    static func resolveRepoRoot() -> URL {
        let fm = FileManager.default

        if let envRoot = ProcessInfo.processInfo.environment["MLX_HET_TURBO_ROOT"], !envRoot.isEmpty {
            let expanded = (envRoot as NSString).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded).standardizedFileURL
            if isLikelyRepoRoot(url, fm: fm) {
                return url
            }
        }

        // Walk upward from app bundle and executable paths (handles macos/MLXHetTurboBar/build/MLXHetTurboBar.app)
        var searchSeeds: [URL] = [Bundle.main.bundleURL]
        if let exeURL = Bundle.main.executableURL {
            searchSeeds.append(exeURL.resolvingSymlinksInPath())
        }
        if let arg0 = CommandLine.arguments.first, !arg0.isEmpty {
            searchSeeds.append(URL(fileURLWithPath: arg0).resolvingSymlinksInPath())
        }
        searchSeeds.append(URL(fileURLWithPath: fm.currentDirectoryPath))

        for seed in searchSeeds {
            var cursor = seed.standardizedFileURL
            for _ in 0..<7 {
                if isLikelyRepoRoot(cursor, fm: fm) {
                    return cursor
                }
                let parent = cursor.deletingLastPathComponent()
                if parent.path == cursor.path {
                    break
                }
                cursor = parent
            }
        }

        let homeRepo = fm.homeDirectoryForCurrentUser.appendingPathComponent("mlx-het-turbo", isDirectory: true)
        return homeRepo.standardizedFileURL
    }

    static func isLikelyRepoRoot(_ directory: URL, fm: FileManager = .default) -> Bool {
        let venvBinary = directory.appendingPathComponent(".venv/bin/mlx-het-turbo").path
        if fm.fileExists(atPath: venvBinary) {
            return true
        }
        let pyproject = directory.appendingPathComponent("pyproject.toml").path
        let packageDir = directory.appendingPathComponent("src/mlx_het_turbo").path
        return fm.fileExists(atPath: pyproject) && fm.fileExists(atPath: packageDir)
    }

    static func offlineFallbackModels(repoRoot: URL) -> [ServerModelInfo] {
        let fm = FileManager.default
        let modelsDir = repoRoot.appendingPathComponent("models", isDirectory: true)
        let entries = (try? fm.contentsOfDirectory(atPath: modelsDir.path)) ?? []
        let loweredEntries = entries.map { $0.lowercased() }

        return fallbackCatalog.map { item in
            let found = item.localDirHints.contains { hint in
                let fullPath = modelsDir.appendingPathComponent(hint).path
                if fm.fileExists(atPath: fullPath) {
                    return true
                }
                let h = hint.lowercased()
                return loweredEntries.contains { $0.contains(h) && !$0.contains("ane-int8") }
            }
            return ServerModelInfo(
                id: item.id,
                name: item.name,
                parameters: item.parameters,
                downloaded: found,
                active: false
            )
        }
    }
}

// MARK: - Reactive Engine & Telemetry Store

@MainActor
final class EngineMonitor: ObservableObject {
    @Published private(set) var memory: MachMemorySnapshot = SystemTelemetry.readMemorySnapshot() ?? .empty
    @Published private(set) var status: ServerStatusResponse?
    @Published private(set) var models: [ServerModelInfo] = []
    @Published private(set) var isStartingServer: Bool = false
    @Published private(set) var isStoppingServer: Bool = false
    @Published private(set) var pendingModelId: String?
    @Published private(set) var isUnloading: Bool = false
    @Published private(set) var actionError: String?
    @Published private(set) var lastUpdated: Date?

    let repoRoot: URL
    let baseURL: URL
    let localChipName: String

    private let pollSession: URLSession
    private let actionSession: URLSession
    private var pollTimer: Timer?
    private var isPopoverOpen: Bool = false
    private var isPolling: Bool = false
    private var launchedServerProcess: Process?

    var onStatusChange: ((EngineBadgeState, Int?) -> Void)?

    init() {
        self.repoRoot = RepoLocator.resolveRepoRoot()
        let rawURL = ProcessInfo.processInfo.environment["MLX_HET_TURBO_URL"] ?? "http://127.0.0.1:8088"
        self.baseURL = URL(string: rawURL) ?? URL(string: "http://127.0.0.1:8088")!
        self.localChipName = SystemTelemetry.readLocalChipName()
        self.models = RepoLocator.offlineFallbackModels(repoRoot: repoRoot)

        let pollConfig = URLSessionConfiguration.ephemeral
        pollConfig.timeoutIntervalForRequest = 2.0
        pollConfig.timeoutIntervalForResource = 3.0
        pollConfig.waitsForConnectivity = false
        self.pollSession = URLSession(configuration: pollConfig)

        let actionConfig = URLSessionConfiguration.ephemeral
        actionConfig.timeoutIntervalForRequest = 180.0
        actionConfig.timeoutIntervalForResource = 240.0
        actionConfig.waitsForConnectivity = false
        self.actionSession = URLSession(configuration: actionConfig)
    }

    var badgeState: EngineBadgeState {
        EngineBadgeState.from(serverStatus: status, isStartingServer: isStartingServer)
    }

    var chipDisplayName: String {
        if let chip = status?.hardware?.chip, !chip.isEmpty {
            return chip
        }
        return localChipName
    }

    var activeModelDisplayName: String {
        guard let activeId = status?.activeModel else {
            return badgeState.isRunning ? "No model loaded" : "Server stopped"
        }
        if let match = models.first(where: { $0.id == activeId }) {
            return match.name
        }
        return activeId
    }

    var aneActive: Bool {
        status?.aneActive ?? false
    }

    var aneCacheReady: Bool {
        status?.aneCacheReady ?? false
    }

    var outputsDirectoryURL: URL {
        repoRoot.appendingPathComponent("outputs", isDirectory: true)
    }

    var isActionBusy: Bool {
        isStartingServer || isStoppingServer || pendingModelId != nil || isUnloading || badgeState.isBusy
    }

    func startMonitoring() {
        rescheduleTimer()
        pollNow()
    }

    func stopMonitoring() {
        pollTimer?.invalidate()
        pollTimer = nil
    }

    func setPopoverOpen(_ open: Bool) {
        guard isPopoverOpen != open else { return }
        isPopoverOpen = open
        rescheduleTimer()
        if open {
            pollNow()
        }
    }

    private func rescheduleTimer() {
        pollTimer?.invalidate()
        let interval: TimeInterval = isPopoverOpen ? 2.0 : 8.0
        let timer = Timer(timeInterval: interval, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.pollNow()
            }
        }
        timer.tolerance = interval * 0.15
        RunLoop.main.add(timer, forMode: .common)
        pollTimer = timer
    }

    func pollNow() {
        if let snapshot = SystemTelemetry.readMemorySnapshot() {
            memory = snapshot
        }

        guard !isPolling else { return }
        isPolling = true

        Task { @MainActor [weak self] in
            guard let self else { return }
            defer { self.isPolling = false }

            async let statusResult = self.fetchStatus()
            async let modelsResult = self.fetchModels()

            let (fetchedStatus, fetchedModels) = await (statusResult, modelsResult)

            if let s = fetchedStatus {
                self.status = s
                if self.isStartingServer {
                    self.isStartingServer = false
                }
                if self.isStoppingServer && s.state.lowercased() == "stopped" {
                    self.isStoppingServer = false
                }
                if let list = fetchedModels, !list.isEmpty {
                    self.models = list
                }
            } else {
                self.status = nil
                self.isStoppingServer = false
                self.models = RepoLocator.offlineFallbackModels(repoRoot: self.repoRoot)
            }

            self.lastUpdated = Date()
            let progressPct: Int? = self.badgeState.isBusy ? self.status?.progress.percent : nil
            self.onStatusChange?(self.badgeState, progressPct)
        }
    }

    private func fetchStatus() async -> ServerStatusResponse? {
        let url = baseURL.appendingPathComponent("api/status")
        var req = URLRequest(url: url)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        do {
            let (data, response) = try await pollSession.data(for: req)
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                return nil
            }
            return try JSONDecoder().decode(ServerStatusResponse.self, from: data)
        } catch {
            return nil
        }
    }

    private func fetchModels() async -> [ServerModelInfo]? {
        let url = baseURL.appendingPathComponent("api/models")
        var req = URLRequest(url: url)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        do {
            let (data, response) = try await pollSession.data(for: req)
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                return nil
            }
            let decoded = try JSONDecoder().decode(ServerModelsResponse.self, from: data)
            return decoded.models
        } catch {
            return nil
        }
    }

    // MARK: - Actions

    func clearError() {
        actionError = nil
    }

    func startServer() {
        guard !badgeState.isRunning, !isStartingServer else { return }
        actionError = nil

        let venvCLI = repoRoot.appendingPathComponent(".venv/bin/mlx-het-turbo")
        let fm = FileManager.default
        guard fm.isExecutableFile(atPath: venvCLI.path) else {
            actionError = "CLI not found at \(venvCLI.path). Run 'make install' in \(repoRoot.path)."
            return
        }

        isStartingServer = true
        onStatusChange?(badgeState, nil)

        let process = Process()
        process.executableURL = venvCLI
        process.arguments = ["serve", "--host", "127.0.0.1", "--port", String(baseURL.port ?? 8088)]
        process.currentDirectoryURL = repoRoot
        process.qualityOfService = .userInitiated

        var env = ProcessInfo.processInfo.environment
        let venvBin = repoRoot.appendingPathComponent(".venv/bin").path
        let existingPath = env["PATH"] ?? "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        env["PATH"] = "\(venvBin):\(existingPath)"
        env["PYTHONUNBUFFERED"] = "1"
        process.environment = env

        let logURL = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("mlx-het-turbo-server.log")
        fm.createFile(atPath: logURL.path, contents: nil)
        if let logHandle = try? FileHandle(forWritingTo: logURL) {
            _ = try? logHandle.seekToEnd()
            process.standardOutput = logHandle
            process.standardError = logHandle
        } else {
            process.standardOutput = FileHandle.nullDevice
            process.standardError = FileHandle.nullDevice
        }
        process.standardInput = FileHandle.nullDevice

        process.terminationHandler = { [weak self] proc in
            let code = proc.terminationStatus
            Task { @MainActor [weak self] in
                guard let self else { return }
                if self.launchedServerProcess === proc {
                    self.launchedServerProcess = nil
                }
                if self.isStartingServer {
                    self.isStartingServer = false
                    if code != 0 {
                        self.actionError = "Server exited early (code \(code)). See \(logURL.path)"
                    }
                }
                self.pollNow()
            }
        }

        do {
            try process.run()
            launchedServerProcess = process
            // Rapidly poll a couple of times during boot so UI lights up fast
            Task { @MainActor [weak self] in
                for delayNs in [500_000_000 as UInt64, 1_200_000_000, 2_200_000_000] {
                    try? await Task.sleep(nanoseconds: delayNs)
                    guard let self, self.isStartingServer else { return }
                    self.pollNow()
                }
            }
        } catch {
            isStartingServer = false
            actionError = "Failed to launch server: \(error.localizedDescription)"
            onStatusChange?(badgeState, nil)
        }
    }

    func stopServer() {
        guard badgeState.isRunning || isStartingServer, !isStoppingServer else { return }
        actionError = nil
        isStoppingServer = true

        Task { @MainActor [weak self] in
            guard let self else { return }
            let url = self.baseURL.appendingPathComponent("api/shutdown")
            var req = URLRequest(url: url)
            req.httpMethod = "POST"

            do {
                let (_, response) = try await self.actionSession.data(for: req)
                if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                    self.actionError = "Shutdown returned HTTP \(http.statusCode)."
                }
            } catch {
                // If HTTP shutdown couldn't reach a booting local process, terminate it cleanly.
                if let proc = self.launchedServerProcess, proc.isRunning {
                    proc.terminate()
                } else {
                    self.actionError = "Stop request failed: \(error.localizedDescription)"
                }
            }

            try? await Task.sleep(nanoseconds: 450_000_000)
            self.isStartingServer = false
            self.isStoppingServer = false
            self.pollNow()
        }
    }

    func loadModel(_ model: ServerModelInfo) {
        guard badgeState.isRunning else { return }
        guard model.downloaded else {
            actionError = "\(model.name) is not downloaded in \(repoRoot.appendingPathComponent("models").path)."
            return
        }
        guard !isActionBusy else { return }
        guard status?.activeModel != model.id || badgeState != .ready else { return }

        actionError = nil
        pendingModelId = model.id

        Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                self.pendingModelId = nil
                self.pollNow()
            }

            let url = self.baseURL.appendingPathComponent("api/models/load")
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONEncoder().encode(LoadModelPayload(modelId: model.id))

            do {
                let (data, response) = try await self.actionSession.data(for: req)
                if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                    let message = Self.extractErrorDetail(from: data) ?? "HTTP \(http.statusCode)"
                    self.actionError = "Failed to load \(model.name): \(message)"
                } else if let updated = try? JSONDecoder().decode(ServerStatusResponse.self, from: data) {
                    self.status = updated
                }
            } catch {
                self.actionError = "Load request failed: \(error.localizedDescription)"
            }
        }
    }

    func unloadModel() {
        guard badgeState.isRunning, !isActionBusy else { return }
        actionError = nil
        isUnloading = true

        Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                self.isUnloading = false
                self.pollNow()
            }

            let url = self.baseURL.appendingPathComponent("api/models/unload")
            var req = URLRequest(url: url)
            req.httpMethod = "POST"

            do {
                let (data, response) = try await self.actionSession.data(for: req)
                if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                    self.actionError = "Unload returned HTTP \(http.statusCode)."
                } else if let updated = try? JSONDecoder().decode(ServerStatusResponse.self, from: data) {
                    self.status = updated
                }
            } catch {
                self.actionError = "Unload failed: \(error.localizedDescription)"
            }
        }
    }

    func openWebStudio() {
        NSWorkspace.shared.open(baseURL)
    }

    func openOutputsFolder() {
        let fm = FileManager.default
        let outputsURL = outputsDirectoryURL
        if fm.fileExists(atPath: outputsURL.path) {
            NSWorkspace.shared.open(outputsURL)
        } else if fm.fileExists(atPath: repoRoot.path) {
            NSWorkspace.shared.open(repoRoot)
        } else {
            actionError = "Outputs directory not found at \(outputsURL.path)."
        }
    }

    private static func extractErrorDetail(from data: Data) -> String? {
        guard
            let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let detail = obj["detail"]
        else {
            return nil
        }
        if let str = detail as? String {
            return str
        }
        if let dict = detail as? [String: Any], let msg = dict["message"] as? String {
            return msg
        }
        return nil
    }
}

// MARK: - Refined macOS-Native SwiftUI Menu Bar Dashboard

struct MenuBarDashboardView: View {
    @ObservedObject var monitor: EngineMonitor
    let onQuit: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            headerSection

            if monitor.badgeState.isBusy {
                busyProgressCard
            } else if monitor.badgeState.isRunning {
                activeEngineCard
            }

            if let err = monitor.actionError ?? (monitor.badgeState == .error ? monitor.status?.lastError : nil) {
                errorCallout(err)
            }

            memoryTelemetryCard

            modelSwitcherSection

            primaryControlsRow

            Divider()
                .opacity(0.6)

            utilityActionsSection

            footerRow
        }
        .padding(14)
        .frame(width: 344)
    }

    // MARK: Header

    private var headerSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 8) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("mlx-het-turbo")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(.primary)
                    Text(monitor.chipDisplayName)
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 8)

                statusBadgePill
            }

            if monitor.badgeState.isRunning {
                HStack(spacing: 6) {
                    anePill
                    Spacer()
                    if let warmup = monitor.status?.warmupSeconds, monitor.badgeState == .ready {
                        Text(String(format: "Warm-up %.1fs", warmup))
                            .font(.system(size: 10.5, weight: .regular).monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }

    private var statusBadgePill: some View {
        HStack(spacing: 5) {
            Circle()
                .fill(monitor.badgeState.dotColor)
                .frame(width: 6.5, height: 6.5)
            Text(monitor.badgeState.rawValue)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.primary)
        }
        .padding(.horizontal, 8.5)
        .padding(.vertical, 4)
        .background(monitor.badgeState.pillBackground, in: Capsule())
        .overlay(
            Capsule()
                .strokeBorder(monitor.badgeState.dotColor.opacity(0.28), lineWidth: 0.5)
        )
    }

    private var anePill: some View {
        let active = monitor.aneActive
        let ready = monitor.aneCacheReady
        let label: String
        let icon: String
        let tint: Color

        if active {
            label = "GPU + ANE Co-Scheduled"
            icon = "bolt.horizontal.fill"
            tint = .green
        } else if ready {
            label = "ANE Cache Ready"
            icon = "cpu"
            tint = .teal
        } else {
            label = "Metal GPU Engine"
            icon = "cpu"
            tint = .secondary
        }

        return HStack(spacing: 4.5) {
            Image(systemName: icon)
                .font(.system(size: 9.5, weight: .semibold))
                .foregroundStyle(tint)
            Text(label)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(active ? .primary : .secondary)
        }
        .padding(.horizontal, 7.5)
        .padding(.vertical, 3)
        .background(tint.opacity(active ? 0.14 : 0.08), in: Capsule())
    }

    // MARK: Active Engine / Busy Progress

    private var activeEngineCard: some View {
        HStack(spacing: 9) {
            Image(systemName: monitor.status?.activeModel != nil ? "sparkles" : "circle.dashed")
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(monitor.status?.activeModel != nil ? Color.accentColor : Color.secondary)
                .frame(width: 24, height: 24)
                .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 6, style: .continuous))

            VStack(alignment: .leading, spacing: 1.5) {
                Text(monitor.activeModelDisplayName)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                if let detail = monitor.status?.detail, !detail.isEmpty {
                    Text(detail)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(cardBackground)
    }

    private var busyProgressCard: some View {
        let progress = monitor.status?.progress ?? ServerProgress()
        let clampedPct = min(max(progress.percent, 0), 100)
        let stageText: String = {
            if monitor.isStartingServer && monitor.status == nil {
                return "Starting local engine on 127.0.0.1:\(monitor.baseURL.port ?? 8088)..."
            }
            if !progress.stage.isEmpty {
                return progress.stage
            }
            if let detail = monitor.status?.detail, !detail.isEmpty {
                return detail
            }
            return monitor.badgeState == .generating ? "Generating image..." : "Loading & warming up..."
        }()

        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(stageText)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(.primary)
                    .lineLimit(1)

                Spacer(minLength: 4)

                if let elapsed = monitor.status?.elapsedSeconds {
                    Text(String(format: "%.1fs", elapsed))
                        .font(.system(size: 10.5).monospacedDigit())
                        .foregroundStyle(.secondary)
                }

                if clampedPct > 0 {
                    Text("\(clampedPct)%")
                        .font(.system(size: 11, weight: .semibold).monospacedDigit())
                        .foregroundStyle(.primary)
                }
            }

            if clampedPct > 0 {
                ProgressView(value: Double(clampedPct), total: 100.0)
                    .progressViewStyle(.linear)
                    .tint(monitor.badgeState.dotColor)
            } else {
                ProgressView()
                    .progressViewStyle(.linear)
                    .tint(monitor.badgeState.dotColor)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 9)
        .background(cardBackground)
    }

    private func errorCallout(_ message: String) -> some View {
        HStack(alignment: .top, spacing: 7) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 11.5))
                .foregroundStyle(.red)
                .padding(.top, 1)

            Text(message)
                .font(.system(size: 11))
                .foregroundStyle(.primary)
                .fixedSize(horizontal: false, vertical: true)

            Spacer(minLength: 4)

            if monitor.actionError != nil {
                Button {
                    monitor.clearError()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(Color.red.opacity(0.10), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(Color.red.opacity(0.24), lineWidth: 0.5)
        )
    }

    // MARK: Native Mach Memory Telemetry

    private var memoryTelemetryCard: some View {
        let m = monitor.memory
        return VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline) {
                Text("UNIFIED MEMORY")
                    .font(.system(size: 10, weight: .semibold))
                    .tracking(0.5)
                    .foregroundStyle(.secondary)

                if m.pressure != .normal {
                    Text(m.pressure.rawValue)
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(m.pressure.color)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(m.pressure.color.opacity(0.14), in: Capsule())
                }

                Spacer()

                Text(String(format: "%.1f / %.0f GB", m.usedGB, m.totalGB))
                    .font(.system(size: 11.5, weight: .medium).monospacedDigit())
                    .foregroundStyle(.primary)
            }

            // Segmented Mach memory bar (Active + Wired + Compressed + Free)
            GeometryReader { geo in
                let width = max(geo.size.width, 1)
                let activeW = width * m.activeFraction
                let wiredW = width * m.wiredFraction
                let compW = width * m.compressedFraction

                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.primary.opacity(0.08))

                    HStack(spacing: 1) {
                        if activeW > 0.5 {
                            Rectangle()
                                .fill(Color.blue.opacity(0.85))
                                .frame(width: activeW)
                        }
                        if wiredW > 0.5 {
                            Rectangle()
                                .fill(Color.orange.opacity(0.88))
                                .frame(width: wiredW)
                        }
                        if compW > 0.5 {
                            Rectangle()
                                .fill(Color.purple.opacity(0.80))
                                .frame(width: compW)
                        }
                    }
                    .clipShape(Capsule())
                }
            }
            .frame(height: 6.5)

            HStack(spacing: 0) {
                memoryStatCell(label: "Active", valueGB: m.activeGB, color: .blue)
                memoryStatCell(label: "Wired", valueGB: m.wiredGB, color: .orange)
                memoryStatCell(label: "Comp.", valueGB: m.compressedGB, color: .purple)
                memoryStatCell(label: "Free", valueGB: m.availableGB, color: .green)
            }

            Divider()
                .opacity(0.45)

            HStack(spacing: 6) {
                Image(systemName: "arrow.left.arrow.right")
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundStyle(.secondary)
                Text("Swap")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)

                Spacer()

                if m.swapTotalGB < 0.01 && m.swapUsedGB < 0.01 {
                    Text("0.00 GB · Idle")
                        .font(.system(size: 10.5, weight: .medium).monospacedDigit())
                        .foregroundStyle(.secondary)
                } else {
                    HStack(spacing: 4) {
                        if m.swapEncrypted {
                            Image(systemName: "lock.fill")
                                .font(.system(size: 8.5))
                                .foregroundStyle(.secondary)
                        }
                        Text(String(format: "%.2f / %.2f GB", m.swapUsedGB, m.swapTotalGB))
                            .font(.system(size: 10.5, weight: .medium).monospacedDigit())
                            .foregroundStyle(m.swapUsedGB >= 1.0 ? Color.orange : Color.primary)
                    }
                }
            }
        }
        .padding(10)
        .background(cardBackground)
    }

    private func memoryStatCell(label: String, valueGB: Double, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Circle()
                    .fill(color.opacity(0.88))
                    .frame(width: 5.5, height: 5.5)
                Text(label)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            Text(String(format: "%.1f GB", valueGB))
                .font(.system(size: 11.5, weight: .medium).monospacedDigit())
                .foregroundStyle(.primary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: Model Switcher

    private var modelSwitcherSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("MODELS")
                    .font(.system(size: 10, weight: .semibold))
                    .tracking(0.5)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(monitor.badgeState.isRunning ? "Click to switch" : "Start server to load")
                    .font(.system(size: 10))
                    .foregroundStyle(.tertiary)
            }
            .padding(.horizontal, 2)

            VStack(spacing: 3) {
                ForEach(monitor.models) { model in
                    ModelRowButton(
                        model: model,
                        isActive: monitor.badgeState.isRunning && (model.active || monitor.status?.activeModel == model.id),
                        isLoadingThis: monitor.pendingModelId == model.id,
                        isEnabled: monitor.badgeState.isRunning && model.downloaded && !monitor.isActionBusy
                    ) {
                        monitor.loadModel(model)
                    }
                }
            }
        }
    }

    // MARK: Primary & Utility Controls

    private var primaryControlsRow: some View {
        HStack(spacing: 8) {
            if monitor.badgeState.isRunning {
                Button {
                    monitor.stopServer()
                } label: {
                    HStack(spacing: 5) {
                        if monitor.isStoppingServer {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: "stop.fill")
                                .font(.system(size: 10.5))
                        }
                        Text(monitor.isStoppingServer ? "Stopping..." : "Stop Server")
                            .font(.system(size: 12, weight: .medium))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                }
                .buttonStyle(.bordered)
                .tint(.red)
                .disabled(monitor.isStoppingServer)
            } else {
                Button {
                    monitor.startServer()
                } label: {
                    HStack(spacing: 5) {
                        if monitor.isStartingServer {
                            ProgressView()
                                .controlSize(.small)
                        } else {
                            Image(systemName: "play.fill")
                                .font(.system(size: 10.5))
                        }
                        Text(monitor.isStartingServer ? "Starting..." : "Start Server")
                            .font(.system(size: 12, weight: .medium))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .disabled(monitor.isStartingServer)
            }

            Button {
                monitor.openWebStudio()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "safari")
                        .font(.system(size: 11.5))
                    Text("Open Web Studio")
                        .font(.system(size: 12, weight: .medium))
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 6)
            }
            .buttonStyle(.bordered)
            .disabled(!monitor.badgeState.isRunning)
        }
    }

    private var utilityActionsSection: some View {
        VStack(spacing: 2) {
            MenuActionRow(
                icon: "memorychip",
                title: monitor.isUnloading ? "Unloading Model..." : "Unload & Free RAM",
                trailingText: monitor.status?.activeModel != nil ? "Release" : nil,
                isDisabled: !monitor.badgeState.isRunning || monitor.status?.activeModel == nil || monitor.isActionBusy
            ) {
                monitor.unloadModel()
            }

            MenuActionRow(
                icon: "folder",
                title: "Open Outputs Folder",
                trailingText: "Finder",
                isDisabled: false
            ) {
                monitor.openOutputsFolder()
            }
        }
    }

    private var footerRow: some View {
        HStack(spacing: 8) {
            Button {
                monitor.pollNow()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 10, weight: .medium))
                    Text("127.0.0.1:\(monitor.baseURL.port ?? 8088)")
                        .font(.system(size: 10.5).monospacedDigit())
                }
                .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help("Refresh telemetry now")

            Spacer()

            Button {
                onQuit()
            } label: {
                Text("Quit Menu Bar")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
        }
        .padding(.top, 2)
    }

    private var cardBackground: some View {
        RoundedRectangle(cornerRadius: 9, style: .continuous)
            .fill(Color.primary.opacity(0.045))
            .overlay(
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.5)
            )
    }
}

private struct ModelRowButton: View {
    let model: ServerModelInfo
    let isActive: Bool
    let isLoadingThis: Bool
    let isEnabled: Bool
    let action: () -> Void

    @State private var isHovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Group {
                    if isLoadingThis {
                        ProgressView()
                            .controlSize(.mini)
                    } else if isActive {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 13))
                            .foregroundStyle(.green)
                    } else {
                        Image(systemName: model.downloaded ? "circle" : "arrow.down.circle")
                            .font(.system(size: 12.5))
                            .foregroundStyle(model.downloaded ? Color.secondary : Color.secondary.opacity(0.45))
                    }
                }
                .frame(width: 16, height: 16)

                VStack(alignment: .leading, spacing: 1) {
                    Text(model.name)
                        .font(.system(size: 12, weight: isActive ? .semibold : .regular))
                        .foregroundStyle(model.downloaded ? .primary : .secondary)
                        .lineLimit(1)
                    if !model.parameters.isEmpty {
                        Text(model.parameters)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }

                Spacer(minLength: 6)

                statusTag
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 6.5)
            .background(rowFill, in: RoundedRectangle(cornerRadius: 7, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(isActive ? Color.green.opacity(0.28) : Color.clear, lineWidth: 0.5)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!isEnabled)
        .onHover { hovering in
            isHovering = hovering
        }
    }

    private var rowFill: Color {
        if isActive {
            return Color.green.opacity(0.10)
        }
        if isHovering && isEnabled {
            return Color.primary.opacity(0.08)
        }
        return Color.primary.opacity(0.035)
    }

    @ViewBuilder
    private var statusTag: some View {
        if isLoadingThis {
            Text("Loading")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(.orange)
        } else if isActive {
            Text("Active")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.green)
        } else if model.downloaded {
            Text("Ready")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(.secondary)
        } else {
            Text("Not Downloaded")
                .font(.system(size: 10))
                .foregroundStyle(.tertiary)
        }
    }
}

private struct MenuActionRow: View {
    let icon: String
    let title: String
    let trailingText: String?
    let isDisabled: Bool
    let action: () -> Void

    @State private var isHovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: icon)
                    .font(.system(size: 12))
                    .foregroundStyle(isDisabled ? Color.secondary.opacity(0.45) : Color.primary)
                    .frame(width: 16)

                Text(title)
                    .font(.system(size: 12))
                    .foregroundStyle(isDisabled ? Color.secondary.opacity(0.55) : Color.primary)

                Spacer()

                if let trailingText {
                    Text(trailingText)
                        .font(.system(size: 10.5))
                        .foregroundStyle(.tertiary)
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(isHovering && !isDisabled ? Color.primary.opacity(0.08) : Color.clear)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(isDisabled)
        .onHover { hovering in
            isHovering = hovering
        }
    }
}

// MARK: - AppKit Menu Bar Delegate (NSStatusItem + NSPopover)

@MainActor
final class MenuBarAppDelegate: NSObject, NSApplicationDelegate, NSPopoverDelegate {
    private var statusItem: NSStatusItem?
    private let popover = NSPopover()
    private let monitor = EngineMonitor()
    private var outsideClickMonitor: Any?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem = item

        if let button = item.button {
            button.imagePosition = .imageLeading
            button.target = self
            button.action = #selector(togglePopover(_:))
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
            updateStatusItemAppearance(state: monitor.badgeState, progressPercent: nil)
        }

        let dashboard = MenuBarDashboardView(monitor: monitor) {
            NSApp.terminate(nil)
        }
        let hostingController = NSHostingController(rootView: dashboard)
        hostingController.sizingOptions = .preferredContentSize

        popover.contentViewController = hostingController
        popover.behavior = .transient
        popover.animates = true
        popover.delegate = self

        monitor.onStatusChange = { [weak self] state, progressPercent in
            self?.updateStatusItemAppearance(state: state, progressPercent: progressPercent)
        }
        monitor.startMonitoring()
    }

    func applicationWillTerminate(_ notification: Notification) {
        removeOutsideClickMonitor()
        monitor.stopMonitoring()
    }

    @objc private func togglePopover(_ sender: AnyObject?) {
        guard let button = statusItem?.button else { return }
        if popover.isShown {
            popover.performClose(sender)
        } else {
            NSApp.activate()
            popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
            popover.contentViewController?.view.window?.makeKey()
        }
    }

    func popoverDidShow(_ notification: Notification) {
        monitor.setPopoverOpen(true)
        installOutsideClickMonitor()
    }

    func popoverDidClose(_ notification: Notification) {
        removeOutsideClickMonitor()
        monitor.setPopoverOpen(false)
    }

    private func installOutsideClickMonitor() {
        removeOutsideClickMonitor()
        outsideClickMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.popover.isShown else { return }
                self.popover.performClose(nil)
            }
        }
    }

    private func removeOutsideClickMonitor() {
        if let token = outsideClickMonitor {
            NSEvent.removeMonitor(token)
            outsideClickMonitor = nil
        }
    }

    private func updateStatusItemAppearance(state: EngineBadgeState, progressPercent: Int?) {
        guard let button = statusItem?.button else { return }

        let symbolName: String
        switch state {
        case .ready: symbolName = "cpu.fill"
        case .idle: symbolName = "cpu"
        case .generating: symbolName = "sparkles"
        case .loading: symbolName = "arrow.triangle.2.circlepath"
        case .error: symbolName = "exclamationmark.triangle.fill"
        case .stopped: symbolName = "cpu"
        }

        let config = NSImage.SymbolConfiguration(pointSize: 13.5, weight: .medium)
        let image = NSImage(systemSymbolName: symbolName, accessibilityDescription: "mlx-het-turbo")?
            .withSymbolConfiguration(config)
        image?.isTemplate = true
        button.image = image
        button.appearsDisabled = (state == .stopped)

        if state.isBusy, let pct = progressPercent, pct > 0 {
            button.title = " \(pct)%"
        } else {
            button.title = ""
        }

        button.toolTip = "mlx-het-turbo — \(state.rawValue) (\(monitor.activeModelDisplayName))"
    }
}

// MARK: - Headless CLI Self-Test

enum SelfTestRunner {
    static func run() -> Int32 {
        print("[MLXHetTurboBar --self-test] Running headless diagnostics...")

        // 1. Mach host_statistics64 memory telemetry
        guard let mem = SystemTelemetry.readMemorySnapshot() else {
            fputs("FAIL: Mach host_statistics64 returned nil\n", stderr)
            return 1
        }
        guard mem.totalGB > 0.5, mem.pageSizeBytes >= 4096 else {
            fputs("FAIL: Invalid Mach memory telemetry (totalGB=\(mem.totalGB), pageSize=\(mem.pageSizeBytes))\n", stderr)
            return 1
        }
        guard mem.activeGB >= 0, mem.wiredGB >= 0, mem.compressedGB >= 0, mem.availableGB >= 0 else {
            fputs("FAIL: Negative memory counters reported\n", stderr)
            return 1
        }

        let chip = SystemTelemetry.readLocalChipName()
        print(
            String(
                format: "  Mach VM OK: total=%.2f GB | used=%.2f GB | active=%.2f GB | wired=%.2f GB | compressed=%.2f GB | free=%.2f GB (rawFree=%.2f GB) | page=%llu B",
                mem.totalGB, mem.usedGB, mem.activeGB, mem.wiredGB, mem.compressedGB, mem.availableGB, mem.rawFreeGB, mem.pageSizeBytes
            )
        )
        print(
            String(
                format: "  Sysctl OK: chip=\"%@\" | swap=%.2f/%.2f GB (encrypted=%@) | pressure=%@",
                chip, mem.swapUsedGB, mem.swapTotalGB, mem.swapEncrypted ? "true" : "false", mem.pressure.rawValue
            )
        )

        // 2. Repo root & offline catalog check
        let repoRoot = RepoLocator.resolveRepoRoot()
        let fallbackModels = RepoLocator.offlineFallbackModels(repoRoot: repoRoot)
        let downloadedNames = fallbackModels.filter(\.downloaded).map(\.name).joined(separator: ", ")
        print("  Repo Root OK: \(repoRoot.path) (offline catalog=\(fallbackModels.count), downloaded=[\(downloadedNames)])")

        // 3. API JSON Decoder verification (/api/status and /api/models)
        let sampleStatusJSON = """
        {
          "state": "ready",
          "detail": "Z-Image-Turbo ready (3.8s warm-up)",
          "active_model": "z-image-turbo",
          "warmup_s": 3.82,
          "elapsed_s": null,
          "progress": {"step": 3, "total": 3, "stage": "Ready", "percent": 100},
          "last_error": null,
          "ane_cache_ready": true,
          "ane_active": true,
          "hardware": {
            "chip": "Apple M3 Max",
            "architecture": "applegpu_g15s",
            "memory_gb": 36.0,
            "recommended_working_set_gb": 24.0,
            "metal_available": true
          }
        }
        """
        let sampleModelsJSON = """
        {
          "models": [
            {"id": "z-image-turbo", "name": "Z-Image-Turbo", "parameters": "6.0B DiT", "downloaded": true, "active": true},
            {"id": "qwen-image-2.1-turbo", "name": "Qwen-Image-2.1-Turbo", "parameters": "7.0B DiT", "downloaded": true, "active": false},
            {"id": "flux-schnell", "name": "FLUX.1-schnell", "parameters": "12.0B DiT", "downloaded": false, "active": false}
          ]
        }
        """

        do {
            let status = try JSONDecoder().decode(ServerStatusResponse.self, from: Data(sampleStatusJSON.utf8))
            let modelsResp = try JSONDecoder().decode(ServerModelsResponse.self, from: Data(sampleModelsJSON.utf8))
            let badge = EngineBadgeState.from(serverStatus: status, isStartingServer: false)
            guard badge == .ready, status.aneActive, modelsResp.models.count == 3 else {
                fputs("FAIL: Unexpected decoded status/models state\n", stderr)
                return 1
            }
            print("  API Schema OK: badge=\"\(badge.rawValue)\" | ane_active=\(status.aneActive) | models=\(modelsResp.models.count)")
        } catch {
            fputs("FAIL: JSON decoding failed: \(error)\n", stderr)
            return 1
        }

        print("[MLXHetTurboBar --self-test] PASS")
        return 0
    }
}

// MARK: - Entry Point

@main
struct MLXHetTurboBarMain {
    @MainActor
    static func main() {
        let args = Set(CommandLine.arguments.dropFirst())

        if args.contains("--self-test") {
            exit(SelfTestRunner.run())
        }

        if args.contains("--help") || args.contains("-h") {
            print("""
            MLXHetTurboBar — Native macOS Menu Bar controller for mlx-het-turbo
            Usage:
              MLXHetTurboBar              Launch the menu bar app (LSUIElement, no Dock icon)
              MLXHetTurboBar --self-test  Verify native Mach memory telemetry and API decoders, then exit 0
              MLXHetTurboBar --help       Show this help message
            """)
            exit(0)
        }

        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let delegate = MenuBarAppDelegate()
        app.delegate = delegate
        withExtendedLifetime(delegate) {
            app.run()
        }
    }
}
