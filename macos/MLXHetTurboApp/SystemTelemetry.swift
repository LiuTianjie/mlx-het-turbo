import Darwin
import Foundation

// MARK: - Native Darwin Mach & Sysctl System Telemetry (Zero Shell Spawning)

enum MemoryPressureLevel: String, Sendable, Equatable {
    case normal = "Normal"
    case warning = "Warning"
    case critical = "Critical"

    func title(in lang: AppLanguage) -> String {
        switch self {
        case .normal: return lang.tr("正常", "Normal")
        case .warning: return lang.tr("偏高", "Warning")
        case .critical: return lang.tr("紧张", "Critical")
        }
    }
}

struct MachMemorySnapshot: Sendable, Equatable {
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
    let swapouts: UInt64
    let pressure: MemoryPressureLevel
    let pageSizeBytes: UInt64

    var activeFraction: Double { clampFraction(activeGB / max(totalGB, 0.001)) }
    var wiredFraction: Double { clampFraction(wiredGB / max(totalGB, 0.001)) }
    var compressedFraction: Double { clampFraction(compressedGB / max(totalGB, 0.001)) }
    var cachedAppGB: Double { max(0.0, usedGB - (activeGB + wiredGB + compressedGB)) }
    var cachedAppFraction: Double { clampFraction(cachedAppGB / max(totalGB, 0.001)) }
    var usedFraction: Double { clampFraction(usedGB / max(totalGB, 0.001)) }
    var reconciledFreeGB: Double { max(0.0, totalGB - usedGB) }
    var freeFraction: Double {
        clampFraction(reconciledFreeGB / max(totalGB, 0.001))
    }
    var isZeroSwap: Bool { swapUsedGB < 0.01 }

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
        swapouts: 0,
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
            mach_port_deallocate(task_self_trap(), hostPort)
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

        let accountedBytes = activeBytes + wiredBytes + compressedBytes
        let availableBytes = totalBytes > accountedBytes
            ? (totalBytes - accountedBytes)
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
            swapouts: vmStats.swapouts,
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
        readSysctlString("machdep.cpu.brand_string") ?? "Apple Silicon"
    }

    static func readHardwareModel() -> String {
        readSysctlString("hw.model") ?? "Mac"
    }

    static func readLogicalCPUCount() -> Int {
        var count: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("hw.ncpu", &count, &size, nil, 0) == 0, count > 0 else {
            return ProcessInfo.processInfo.processorCount
        }
        return Int(count)
    }

    private static func readSysctlString(_ key: String) -> String? {
        var size = 0
        guard sysctlbyname(key, nil, &size, nil, 0) == 0, size > 1 else {
            return nil
        }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(key, &buffer, &size, nil, 0) == 0 else {
            return nil
        }
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        let decoded = String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return decoded.isEmpty ? nil : decoded
    }
}
