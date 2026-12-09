import AppKit
import SwiftUI

// MARK: - 3. SILICON WORKSPACE (Calm, Restrained Apple Native Pro Telemetry — Zero Sci-Fi Flashiness)

struct SiliconView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    private var chip: DetectedChipInfo { store.effectiveChip }
    private var policy: VideoHetPolicyDTO { store.effectiveVideoPolicy }
    private var calibrated: CalibratedChipProfile? { store.calibratedProfile }

    private var qkvAneFraction: Double {
        if let cal = calibrated {
            return cal.qkvANEFraction(for: store.precisionMode)
        }
        return store.precisionMode == .bf16 ? 0.446 : 0.487
    }

    private var ffnAneFraction: Double {
        if let cal = calibrated {
            return cal.ffnANEFraction(for: store.precisionMode)
        }
        return store.precisionMode == .bf16 ? 0.527 : 0.592
    }

    var body: some View {
        SnapshotSafeScrollContainer {
            VStack(alignment: .leading, spacing: 26) {
                // Quiet Open Apple Pro Header (No Box!)
                HStack(alignment: .bottom, spacing: 16) {
                    VStack(alignment: .leading, spacing: 5) {
                        Text(chip.deviceName)
                            .font(.system(size: 28, weight: .semibold))
                            .tracking(-0.6)
                            .foregroundStyle(theme.inkPrimary)

                        Text("\(chip.architecture)  ·  \(Int(chip.memoryGB.rounded())) GB \(store.L("统一内存", "Unified Memory"))  ·  \(chip.aneCores)-Core ANE  ·  \(calibrated?.aneFormatDisplay ?? "NNv7 SRAM-Chunked")")
                            .font(.system(size: 12, weight: .regular, design: .monospaced))
                            .foregroundStyle(theme.inkSecondary)
                    }

                    Spacer()

                    HStack(spacing: 8) {
                        AtelierSecondaryButton(
                            title: store.L("刷新", "Refresh"),
                            symbol: "arrow.clockwise",
                            theme: theme,
                            compact: true
                        ) {
                            store.refreshAllNow()
                        }

                        // Demoted from screaming red CTA to calm precision instrument button
                        AtelierSecondaryButton(
                            title: store.isCalibrating ? store.L("标定中…", "Calibrating...") : store.L("实测算力标定", "Calibrate Silicon"),
                            symbol: "gauge.with.dots.needle.67percent",
                            theme: theme,
                            isActive: store.isCalibrating,
                            isBusy: store.isCalibrating,
                            disabled: !store.isServerOnline,
                            compact: true
                        ) {
                            store.calibrateSilicon()
                        }
                    }
                }

                // 1. Calm Full-Width Unified Memory Sparkline & 100%-Reconciled Precision Bar
                unifiedMemorySection

                Rectangle()
                    .fill(theme.hairline)
                    .frame(height: 0.75)

                // 2. Open Hairline-Divided 2-Column Hardware Split (GPU × ANE Balance + MiniMax-H3 Policy)
                HStack(alignment: .top, spacing: 28) {
                    heterogeneousEquilibriumColumn
                        .frame(maxWidth: .infinity, alignment: .leading)

                    Rectangle()
                        .fill(theme.hairline)
                        .frame(width: 0.75)

                    cinemaPolicyColumn
                        .frame(width: 340, alignment: .leading)
                }
            }
            .frame(maxWidth: DS.Space.maxDocumentWidth, alignment: .leading)
            .padding(.horizontal, 36)
            .padding(.top, 14)
            .padding(.bottom, 36)
            .frame(maxWidth: .infinity)
        }
        .background(theme.canvas)
    }

    // MARK: - Unified Memory Live 60s Sparkline + Reconciled Bar

    private var unifiedMemorySection: some View {
        let mem = store.memory
        return VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(store.L("统一内存实时水位（60s 滚动采样）", "Unified Memory Real-Time (60s Window)"))
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(theme.inkSecondary)

                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(String(format: "%.2f", mem.usedGB))
                            .font(.system(size: 30, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .contentTransition(.numericText())
                            .foregroundStyle(theme.inkPrimary)
                        Text(String(format: "/ %.0f GB", max(mem.totalGB, chip.memoryGB)))
                            .font(.system(size: 15, weight: .medium, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkTertiary)
                    }
                }

                Spacer()

                HStack(spacing: 20) {
                    VStack(alignment: .trailing, spacing: 2) {
                        Text(store.L("交换区", "Swap"))
                            .font(.system(size: 11))
                            .foregroundStyle(theme.inkTertiary)
                        Text(String(format: "%.2f GB", mem.swapUsedGB))
                            .font(.system(size: 12.5, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(mem.swapUsedGB > 4 ? theme.ochre : theme.inkPrimary)
                    }

                    VStack(alignment: .trailing, spacing: 2) {
                        Text(store.L("内存压力", "Pressure"))
                            .font(.system(size: 11))
                            .foregroundStyle(theme.inkTertiary)
                        HStack(spacing: 5) {
                            Circle()
                                .fill(theme.pressureColor(mem.pressure))
                                .frame(width: 6.5, height: 6.5)
                            Text(mem.pressure.title(in: store.language))
                                .font(.system(size: 12.5, weight: .semibold))
                                .foregroundStyle(theme.pressureColor(mem.pressure))
                        }
                    }
                }
            }

            // Calm 60s Smooth Bezier Area Sparkline (100% ImageRenderer-Safe Canvas!)
            MemorySparklineCanvas(
                samples: store.memoryHistory,
                totalGB: max(mem.totalGB, 36.0),
                accent: theme.accent,
                gridColor: theme.hairline,
                labelColor: theme.inkTertiary
            )
            .frame(height: 116)

            // Reconciled 6pt Segmented Memory Bar (Active + Wired + Compressed + Cached == UsedGB!)
            SegmentedMemoryTrack(memory: mem, theme: theme, height: 6.5)

            // 5-Item Reconciled Legend Matching Headline GB Exactly
            HStack(spacing: 0) {
                memoryStatCell(color: theme.accent, label: store.L("活跃内存", "Active"), gb: mem.activeGB, total: mem.totalGB)
                memoryStatCell(color: theme.ochre, label: store.L("系统联动", "Wired"), gb: mem.wiredGB, total: mem.totalGB)
                memoryStatCell(color: theme.crimson, label: store.L("压缩页", "Compressed"), gb: mem.compressedGB, total: mem.totalGB)
                memoryStatCell(color: theme.neuralCyan.opacity(0.80), label: store.L("缓存与常驻", "Cached"), gb: mem.cachedAppGB, total: mem.totalGB)
                memoryStatCell(color: theme.sage, label: store.L("空闲可用", "Free"), gb: mem.reconciledFreeGB, total: mem.totalGB)
            }
            .padding(.top, 2)
        }
        .padding(22)
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 20, style: .continuous), theme: theme)
    }

    private func memoryStatCell(color: Color, label: String, gb: Double, total: Double) -> some View {
        let pct = total > 0 ? Int(((gb / total) * 100.0).rounded()) : 0
        return VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 5) {
                Circle().fill(color).frame(width: 6, height: 6)
                Text(label)
                    .font(.system(size: 11))
                    .foregroundStyle(theme.inkSecondary)
            }
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(String(format: "%.2f GB", gb))
                    .font(.system(size: 13, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .contentTransition(.numericText())
                    .foregroundStyle(theme.inkPrimary)
                Text("\(pct)%")
                    .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(theme.inkTertiary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: - Left Column: Calm Metal GPU × Neural Engine Equilibrium

    private var heterogeneousEquilibriumColumn: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(alignment: .center) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text(store.L("Metal GPU × 神经引擎异构平衡", "Metal GPU × Neural Engine Balance"))
                            .font(.system(size: 14.5, weight: .semibold))
                            .foregroundStyle(theme.inkPrimary)
                        if calibrated == nil {
                            Text(store.L("默认估算", "Estimated"))
                                .font(.system(size: 10, weight: .medium))
                                .foregroundStyle(theme.ochre)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(theme.ochre.opacity(0.14), in: Capsule())
                        }
                    }
                    Text(store.L("按本机实测吞吐自动平衡两个计算单元的完成时间。", "Balances GPU and ANE completion times dynamically from host benchmarks."))
                        .font(.system(size: 11.5))
                        .foregroundStyle(theme.inkSecondary)
                }

                Spacer()

                SlidingSegmentedControl(
                    items: [
                        .init(value: PrecisionMode.bf16, title: "BF16"),
                        .init(value: PrecisionMode.q8, title: "INT8")
                    ],
                    selection: $store.precisionMode,
                    theme: theme,
                    monospaced: true,
                    itemPaddingH: 10,
                    height: 25
                )
            }

            VStack(spacing: 14) {
                equilibriumBar(
                    title: store.L("注意力 QKV 投影", "Attention QKV Projection"),
                    aneFraction: qkvAneFraction
                )
                equilibriumBar(
                    title: store.L("前馈网络 SwiGLU FFN", "Feed-Forward SwiGLU FFN"),
                    aneFraction: ffnAneFraction
                )
            }

            // Open Serene Tabular TFLOPS Metrics (No Heavy Box Grid!)
            HStack(spacing: 0) {
                tflopsMetric(label: "GPU · BF16", value: calibrated?.gpuBF16TFLOPS, tint: theme.inkPrimary)
                tflopsMetric(label: "GPU · INT8", value: calibrated?.gpuQ8TFLOPS, tint: theme.inkPrimary)
                tflopsMetric(label: "ANE · QKV", value: calibrated?.aneQKVTFLOPS, tint: theme.neuralCyan)
                tflopsMetric(label: "ANE · FFN", value: calibrated?.aneFFNTFLOPS, tint: theme.neuralCyan)
            }
            .padding(.top, 6)
        }
    }

    private func equilibriumBar(title: String, aneFraction: Double) -> some View {
        let clampedAne = min(max(aneFraction, 0.05), 0.95)
        let gpuFraction = 1.0 - clampedAne
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.inkPrimary)
                Spacer()
                HStack(spacing: 8) {
                    Text(String(format: "GPU %.1f%%", gpuFraction * 100))
                        .foregroundStyle(theme.accent)
                    Text("·").foregroundStyle(theme.inkTertiary)
                    Text(String(format: "ANE %.1f%%", clampedAne * 100))
                        .foregroundStyle(theme.neuralCyan)
                }
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .contentTransition(.numericText())
            }

            GeometryReader { geo in
                let totalW = max(geo.size.width - 3, 2)
                HStack(spacing: 3) {
                    Capsule()
                        .fill(theme.accent)
                        .frame(width: totalW * CGFloat(gpuFraction))
                    Capsule()
                        .fill(theme.neuralCyan)
                        .frame(width: totalW * CGFloat(clampedAne))
                }
                .animation(.spring(response: 0.40, dampingFraction: 0.84), value: clampedAne)
            }
            .frame(height: 7.5)
        }
    }

    private func tflopsMetric(label: String, value: Double?, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .foregroundStyle(theme.inkTertiary)
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(value.map { String(format: "%.2f", $0) } ?? "—")
                    .font(.system(size: 21, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(tint)
                Text("TFLOPS")
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(theme.inkTertiary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: - Right Column: MiniMax-H3 33.1B Cinema Auto-Nash Spec Sheet

    private var cinemaPolicyColumn: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text(store.L("音画自动调度策略", "Cinema Auto-Nash"))
                    .font(.system(size: 14.5, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                Spacer()
                Text("MiniMax-H3")
                    .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(theme.sage)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(theme.sage.opacity(0.14), in: Capsule())
            }

            VStack(spacing: 0) {
                policySpecRow(store.L("GPU 算子精度", "GPU Precision"), policy.useBF16GPU ? "Native BF16" : "Fast-Q8 → BF16")
                policySpecRow(store.L("ANE 并发拓扑", "ANE Topology"), policy.dualANEStream ? "\(chip.aneCores)c Dual-Stream" : "\(chip.aneCores)c Single-Stream")
                policySpecRow(store.L("50 层 ANE 驻留", "50L ANE Window"), policy.aneWindowSize >= 50 ? "Full 50L Resident" : "Ring (w=\(policy.aneWindowSize))", highlight: true)
                policySpecRow(store.L("文本编码流式", "Text Encoder"), policy.streamTextEncoderFromSSD ? store.L("NVMe 零换页流式", "NVMe Zero-Swap") : store.L("内存常驻", "In-Memory"), isLast: true)
            }

            Text(store.L("跨 M1–M6 Ultra 自动切换 BF16 / Fast-Q8 与 32/64 核双路 ANE 并发。", "Auto-scales BF16 / Fast-Q8 and Dual-ANE concurrency from M1 to M6 Ultra."))
                .font(.system(size: 11))
                .foregroundStyle(theme.inkTertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func policySpecRow(_ label: String, _ value: String, highlight: Bool = false, isLast: Bool = false) -> some View {
        VStack(spacing: 0) {
            HStack {
                Text(label)
                    .font(.system(size: 12))
                    .foregroundStyle(theme.inkSecondary)
                Spacer()
                Text(value)
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(highlight ? theme.neuralCyan : theme.inkPrimary)
            }
            .padding(.vertical, 10)
            if !isLast {
                Rectangle().fill(theme.hairline).frame(height: 0.75)
            }
        }
    }
}

// MARK: - Smooth 60-Second Unified Memory Area Sparkline Canvas

private struct MemorySparklineCanvas: View {
    let samples: [Double]
    let totalGB: Double
    let accent: Color
    let gridColor: Color
    let labelColor: Color

    var body: some View {
        let pts = samples.count >= 2 ? samples : Array(repeating: max(totalGB * 0.55, 1.0), count: 30)
        VStack(spacing: 4) {
            Canvas { ctx, size in
                guard size.width > 10, size.height > 10 else { return }
                for frac in [0.25, 0.50, 0.75] {
                    let y = size.height * CGFloat(frac)
                    var rule = Path()
                    rule.move(to: CGPoint(x: 0, y: y))
                    rule.addLine(to: CGPoint(x: size.width, y: y))
                    ctx.stroke(rule, with: .color(gridColor), lineWidth: 0.75)
                }

                let minVal = max(0, (pts.min() ?? 0) - 3.0)
                let maxVal = min(totalGB, max((pts.max() ?? totalGB) + 3.0, minVal + 6.0))
                let span = max(maxVal - minVal, 1.0)

                let coords: [CGPoint] = pts.enumerated().map { idx, val in
                    let x = CGFloat(idx) / CGFloat(max(pts.count - 1, 1)) * size.width
                    let norm = (val - minVal) / span
                    let y = size.height - CGFloat(norm) * (size.height - 14) - 7
                    return CGPoint(x: x, y: y)
                }

                var strokePath = Path()
                if let first = coords.first {
                    strokePath.move(to: first)
                    for i in 1..<coords.count {
                        let prev = coords[i - 1]
                        let cur = coords[i]
                        let mid = CGPoint(x: (prev.x + cur.x) * 0.5, y: (prev.y + cur.y) * 0.5)
                        strokePath.addQuadCurve(to: mid, control: prev)
                    }
                    if let last = coords.last {
                        strokePath.addLine(to: last)
                    }
                }

                var areaPath = strokePath
                if let last = coords.last, let first = coords.first {
                    areaPath.addLine(to: CGPoint(x: last.x, y: size.height))
                    areaPath.addLine(to: CGPoint(x: first.x, y: size.height))
                    areaPath.closeSubpath()
                }

                ctx.fill(
                    areaPath,
                    with: .linearGradient(
                        Gradient(colors: [accent.opacity(0.28), accent.opacity(0.02)]),
                        startPoint: CGPoint(x: 0, y: 0),
                        endPoint: CGPoint(x: 0, y: size.height)
                    )
                )
                ctx.stroke(strokePath, with: .color(accent), style: StrokeStyle(lineWidth: 1.8, lineCap: .round, lineJoin: .round))

                if let last = coords.last {
                    ctx.fill(Path(ellipseIn: CGRect(x: last.x - 3.5, y: last.y - 3.5, width: 7, height: 7)), with: .color(accent))
                    ctx.stroke(Path(ellipseIn: CGRect(x: last.x - 5.5, y: last.y - 5.5, width: 11, height: 11)), with: .color(accent.opacity(0.32)), lineWidth: 1.5)
                }
            }

            HStack {
                Text("60s")
                Spacer()
                Text("30s")
                Spacer()
                Text("0s")
            }
            .font(.system(size: 9.5, weight: .medium, design: .monospaced))
            .foregroundStyle(labelColor)
        }
    }
}

// MARK: - Reconciled Segmented Memory Bar Component

struct SegmentedMemoryTrack: View {
    let memory: MachMemorySnapshot
    let theme: InstrumentTheme
    var height: CGFloat = 6

    var body: some View {
        GeometryReader { geo in
            let w = max(geo.size.width, 1)
            let activeW = w * CGFloat(memory.activeFraction)
            let wiredW = w * CGFloat(memory.wiredFraction)
            let compW = w * CGFloat(memory.compressedFraction)
            let cachedW = w * CGFloat(memory.cachedAppFraction)

            ZStack(alignment: .leading) {
                Capsule().fill(theme.well)
                HStack(spacing: 1.5) {
                    if activeW > 1 {
                        Capsule().fill(theme.accent).frame(width: activeW)
                    }
                    if wiredW > 1 {
                        Capsule().fill(theme.ochre).frame(width: wiredW)
                    }
                    if compW > 1 {
                        Capsule().fill(theme.crimson).frame(width: compW)
                    }
                    if cachedW > 1 {
                        Capsule().fill(theme.neuralCyan.opacity(0.75)).frame(width: cachedW)
                    }
                    Spacer(minLength: 0)
                }
                .animation(.spring(response: 0.42, dampingFraction: 0.86), value: memory.usedGB)
            }
            .clipShape(Capsule())
        }
        .frame(height: height)
    }
}

// MARK: - 4. ENGINE / MODEL ATELIER WORKSPACE (4 Full-Bleed Visual Model Portals + Clean Dev Drawer)

struct RuntimeView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    @State private var showOpenAISnippet: Bool = false
    @State private var showMCPSnippet: Bool = false

    var body: some View {
        SnapshotSafeScrollContainer {
            VStack(alignment: .leading, spacing: 20) {
                // Single Clean Action Toolbar Above the 4 Visual Model Portals (Zero Duplicate Header!)
                VStack(alignment: .leading, spacing: 14) {
                    HStack(spacing: 10) {
                        HStack(spacing: 8) {
                            Text(store.L("本地模型", "Local Models"))
                                .font(.system(size: 16, weight: .semibold))
                                .foregroundStyle(theme.inkPrimary)
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)

                            HStack(spacing: 5) {
                                Circle()
                                    .fill(store.isServerOnline ? theme.sage : (store.isStartingServer ? theme.ochre : theme.inkTertiary))
                                    .frame(width: 6.5, height: 6.5)
                                Text(store.engineStateLabel)
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundStyle(store.isServerOnline ? theme.sage : theme.inkSecondary)
                                    .lineLimit(1)
                                    .fixedSize(horizontal: true, vertical: false)
                            }
                            .padding(.horizontal, 9)
                            .padding(.vertical, 3.5)
                            .background((store.isServerOnline ? theme.sage : theme.inkSecondary).opacity(0.11), in: Capsule())
                        }

                        Spacer(minLength: 10)

                        HStack(spacing: 8) {
                            AtelierSecondaryButton(
                                title: store.customModelsDir == nil ? store.L("权重目录…", "Models Folder...") : store.L("更改目录…", "Change Folder..."),
                                symbol: "folder",
                                theme: theme,
                                compact: true
                            ) {
                                store.chooseCustomModelsFolder()
                            }

                            if store.needsRuntimeBootstrap {
                                AtelierPrimaryButton(
                                    title: store.isBootstrappingRuntime ? store.L("配置中…", "Setup...") : store.L("初始化环境", "Setup"),
                                    symbol: "sparkles",
                                    theme: theme,
                                    isBusy: store.isBootstrappingRuntime,
                                    height: 28
                                ) {
                                    store.bootstrapLocalRuntime()
                                }
                            } else if store.isServerOnline {
                                if store.serverStatus.activeModel != nil {
                                    AtelierSecondaryButton(
                                        title: store.L("释放显存", "Free RAM"),
                                        symbol: "memorychip",
                                        theme: theme,
                                        disabled: store.isMutatingModel,
                                        compact: true
                                    ) {
                                        store.unloadModel()
                                    }
                                }

                                AtelierSecondaryButton(
                                    title: store.L("网页工作台", "Web UI"),
                                    symbol: "safari",
                                    theme: theme,
                                    compact: true
                                ) {
                                    store.openWebStudio()
                                }

                                AtelierSecondaryButton(
                                    title: store.L("停止引擎", "Stop"),
                                    symbol: "stop.fill",
                                    theme: theme,
                                    isDestructive: true,
                                    disabled: store.isStoppingServer,
                                    compact: true
                                ) {
                                    store.stopServer()
                                }
                            } else {
                                AtelierPrimaryButton(
                                    title: store.isStartingServer ? store.L("启动中…", "Starting...") : store.L("启动引擎", "Start Engine"),
                                    symbol: "bolt.fill",
                                    theme: theme,
                                    isBusy: store.isStartingServer,
                                    height: 28
                                ) {
                                    store.startServer()
                                }
                            }
                        }
                    }

                    if store.isBootstrappingRuntime {
                        HStack(spacing: 12) {
                            PicavinciSpinner(size: 13, lineWidth: 1.8, color: theme.inkPrimary)
                            Text(store.bootstrapStatusMessage.isEmpty ? store.L("正在初始化本机异构推理引擎…", "Initializing local heterogeneous engine...") : store.bootstrapStatusMessage)
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(theme.inkPrimary)
                                .lineLimit(1)
                                .truncationMode(.tail)
                            Spacer(minLength: 8)
                            ProgressTrackBar(
                                fraction: max(0.06, store.bootstrapProgress),
                                tint: theme.accent,
                                trackColor: theme.well,
                                height: 5
                            )
                            .frame(width: 140)
                            Text("\(Int((max(0.06, store.bootstrapProgress) * 100).rounded()))%")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                                .foregroundStyle(theme.inkSecondary)
                                .frame(width: 34, alignment: .trailing)
                            Button {
                                store.openLogsFolder()
                            } label: {
                                Text(store.L("日志", "Log"))
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundStyle(theme.inkSecondary)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 3.5)
                                    .background(theme.hoverFill, in: Capsule())
                            }
                            .buttonStyle(.plain)
                            .pointingHandCursor()
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .picavinciGlass(in: RoundedRectangle(cornerRadius: 14, style: .continuous), theme: theme)
                        .transition(.opacity.combined(with: .move(edge: .top)))
                    }

                    HStack(alignment: .top, spacing: 14) {
                        ForEach(store.models) { model in
                            ModelPortalCardView(model: model, store: store, theme: theme)
                                .frame(minWidth: 0, maxWidth: .infinity)
                        }
                    }
                }

                developerIntegrationBar
            }
            .frame(maxWidth: DS.Space.maxDocumentWidth, alignment: .leading)
            .padding(.horizontal, 36)
            .padding(.top, 16)
            .padding(.bottom, 36)
            .frame(maxWidth: .infinity)
        }
        .background(theme.canvas)
    }

    private var developerIntegrationBar: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(store.L("OpenAI 兼容生图与视频接口", "OpenAI-Compatible Image & Video API"))
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)
                    Text(store.openAIBaseURLString)
                        .font(.system(size: 11.5, design: .monospaced))
                        .foregroundStyle(theme.inkSecondary)
                }
                Spacer()
                AtelierSecondaryButton(
                    title: showOpenAISnippet ? store.L("收起示例", "Hide") : store.L("查看 curl", "View curl"),
                    theme: theme,
                    compact: true
                ) {
                    withAnimation(DS.Motion.quickSpring) { showOpenAISnippet.toggle() }
                }
                AtelierSecondaryButton(
                    title: store.L("复制地址", "Copy URL"),
                    symbol: "doc.on.doc",
                    theme: theme,
                    compact: true
                ) {
                    store.copyText(store.openAIBaseURLString, label: store.L("接口地址", "API URL"))
                }
            }
            .padding(16)

            if showOpenAISnippet {
                syntaxCodeBlock(store.openAICurlSnippet)
                    .padding(.horizontal, 16)
                    .padding(.bottom, 16)
                    .transition(.opacity.combined(with: .move(edge: .top)))
            }

            Rectangle().fill(theme.hairline).frame(height: 0.75)

            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(store.L("MCP 客户端原生接入", "Native MCP Agent Integration"))
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.inkPrimary)
                    Text(store.L("适用于 Antigravity、Claude Desktop 与 Cursor", "Works with Antigravity, Claude Desktop, and Cursor"))
                        .font(.system(size: 11.5))
                        .foregroundStyle(theme.inkSecondary)
                }
                Spacer()
                AtelierSecondaryButton(
                    title: showMCPSnippet ? store.L("收起配置", "Hide") : store.L("查看 JSON", "View JSON"),
                    theme: theme,
                    compact: true
                ) {
                    withAnimation(DS.Motion.quickSpring) { showMCPSnippet.toggle() }
                }
                AtelierSecondaryButton(
                    title: store.L("复制配置", "Copy JSON"),
                    symbol: "doc.on.doc",
                    theme: theme,
                    compact: true
                ) {
                    store.copyText(store.mcpConfigJSON, label: store.L("MCP 配置", "MCP Config"))
                }
            }
            .padding(16)

            if showMCPSnippet {
                syntaxCodeBlock(store.mcpConfigJSON)
                    .padding(.horizontal, 16)
                    .padding(.bottom, 16)
                    .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 20, style: .continuous), theme: theme)
    }

    private func syntaxCodeBlock(_ code: String) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            Text(highlightedCode(code))
                .font(.system(size: 11.5, design: .monospaced))
                .textSelection(.enabled)
                .padding(14)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(theme.canvasDeep, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.hairline, lineWidth: 0.75))
    }

    private func highlightedCode(_ raw: String) -> AttributedString {
        var attr = AttributedString(raw)
        attr.foregroundColor = theme.inkPrimary
        let keyPattern = #"\"[^\"]+\"\s*:"#
        let strPattern = #":\s*\"[^\"]+\""#
        if let regex = try? NSRegularExpression(pattern: strPattern) {
            for m in regex.matches(in: raw, range: NSRange(raw.startIndex..., in: raw)) {
                if let r = Range(m.range, in: raw), let ar = Range(r, in: attr) {
                    attr[ar].foregroundColor = theme.sage
                }
            }
        }
        if let regex = try? NSRegularExpression(pattern: keyPattern) {
            for m in regex.matches(in: raw, range: NSRange(raw.startIndex..., in: raw)) {
                if let r = Range(m.range, in: raw), let ar = Range(r, in: attr) {
                    attr[ar].foregroundColor = theme.neuralCyan
                }
            }
        }
        return attr
    }
}

// MARK: - Full-Bleed Art-Directed Visual Model Portal Card

private struct ModelPortalCardView: View {
    let model: ModelRecord
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @State private var isHovered: Bool = false

    private var isActiveResident: Bool {
        store.serverStatus.activeModel == model.id
    }

    private var isLoadingThisModel: Bool {
        store.loadingModelID == model.id
            || (store.serverStatus.state == "loading" && store.serverStatus.activeModel == model.id)
    }

    private var portalAccent: Color {
        theme.effectiveAccent(forceDark: true)
    }

    private var portalAccentForeground: Color {
        theme.effectiveAccentForeground(forceDark: true)
    }

    private var activeDownload: ModelDownloadProgress? {
        store.modelDownloads[model.id]
    }

    private var sampleArtworkImage: NSImage? {
        guard let hit = store.galleryItems.first(where: { $0.modelID == model.id }) else { return nil }
        return isSnapshotRendering ? store.loadImage(for: hit) : (store.cachedThumbnail(for: hit) ?? store.loadImage(for: hit))
    }

    private var modalityTag: String {
        switch model.id {
        case "minimax-h3-turbo": return store.L("33.1B 音画 · 32kHz", "33.1B AV · 32kHz")
        case "qwen-image-2.1-turbo": return store.L("7B 写实 · 局部编辑", "7B Photo & Edit")
        case "z-image-turbo": return store.L("6B · 4步极速双语", "6B · 4-Step Fast")
        default: return store.L("12B 整流架构", "12B Rectified Flow")
        }
    }

    private var memoryBudgetTag: String {
        switch model.id {
        case "minimax-h3-turbo": return "24 GB RAM"
        case "qwen-image-2.1-turbo": return "18 GB RAM"
        case "z-image-turbo": return "5.4 GB"
        default: return "11.2 GB"
        }
    }

    private var fallbackBackdropColors: [Color] {
        switch model.id {
        case "minimax-h3-turbo": return [Color(hex: 0x162436), Color(hex: 0x2E1F19), Color(hex: 0x0A0D13)]
        case "qwen-image-2.1-turbo": return [Color(hex: 0x1F293B), Color(hex: 0x121824), Color(hex: 0x090C12)]
        case "z-image-turbo": return [Color(hex: 0x1E293B), Color(hex: 0x0F172A), Color(hex: 0x080B10)]
        default: return [Color(hex: 0x152238), Color(hex: 0x0D1B2A), Color(hex: 0x070A10)]
        }
    }

    var body: some View {
        ZStack(alignment: .bottomLeading) {
            // Color.clear anchors equal column width so wide 16:9 poster images never blow out the 4-column HStack!
            // CRITICAL: .allowsHitTesting(false) prevents wide .fill poster images from overflowing hit-test bounds onto neighbor cards' buttons!
            Color.clear
                .frame(minWidth: 0, maxWidth: .infinity)
                .frame(height: 384)
                .overlay {
                    if let sampleImg = sampleArtworkImage {
                        Image(nsImage: sampleImg)
                            .resizable()
                            .interpolation(.high)
                            .aspectRatio(contentMode: .fill)
                            .scaleEffect(isHovered ? 1.05 : 1.0)
                            .animation(.easeOut(duration: 0.45), value: isHovered)
                    } else {
                        ZStack {
                            LinearGradient(colors: fallbackBackdropColors, startPoint: .topLeading, endPoint: .bottomTrailing)
                            RadialGradient(
                                colors: [(model.isVideoModel ? theme.sage : theme.accent).opacity(0.32), .clear],
                                center: UnitPoint(x: 0.72, y: 0.28),
                                startRadius: 10,
                                endRadius: 180
                            )
                        }
                    }
                }
                .clipped()
                .allowsHitTesting(false)

            LinearGradient(
                stops: [
                    .init(color: Color(hex: 0x07090D, alpha: 0.68), location: 0.0),
                    .init(color: Color(hex: 0x080A0E, alpha: 0.16), location: 0.34),
                    .init(color: Color(hex: 0x080A0E, alpha: 0.88), location: 0.76),
                    .init(color: Color(hex: 0x07090D, alpha: 0.97), location: 1.0)
                ],
                startPoint: .top,
                endPoint: .bottom
            )
            .allowsHitTesting(false)

            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Text(modalityTag)
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.92))
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(Color(hex: 0x0A0D14, alpha: 0.62), in: Capsule())
                        .overlay(Capsule().strokeBorder(.white.opacity(0.14), lineWidth: 0.6))

                    Spacer()

                    if isLoadingThisModel {
                        HStack(spacing: 5) {
                            PicavinciSpinner(size: 10, lineWidth: 1.6, color: .white)
                            Text(store.L("加载中", "Loading"))
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(.white)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3.5)
                        .background(Color.black.opacity(0.55), in: Capsule())
                        .overlay(Capsule().strokeBorder(.white.opacity(0.18), lineWidth: 0.6))
                    } else if isActiveResident {
                        HStack(spacing: 5) {
                            Circle()
                                .fill(theme.sage)
                                .frame(width: 6.5, height: 6.5)
                                .shadow(color: theme.sage.opacity(0.75), radius: 5)
                            Text(store.L("已加载", "Loaded"))
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(.white)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3.5)
                        .background(Color.black.opacity(0.55), in: Capsule())
                        .overlay(Capsule().strokeBorder(theme.sage.opacity(0.45), lineWidth: 0.6))
                    }
                }

                Spacer()

                VStack(alignment: .leading, spacing: 5) {
                    Text(model.shortName)
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundStyle(.white)
                        .lineLimit(1)

                    Text(model.localizedTagline(in: store.language))
                        .font(.system(size: 11.5))
                        .foregroundStyle(Color(hex: 0xCBD5E1))
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }

                if let dl = activeDownload {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("\(Int(dl.percent.rounded()))%  \(dl.formattedSpeed)")
                                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                .foregroundStyle(.white)
                            Spacer()
                            Button(store.L("取消", "Cancel")) {
                                store.cancelModelDownload(model.id)
                            }
                            .buttonStyle(.plain)
                            .font(.system(size: 10.5, weight: .semibold))
                            .foregroundStyle(theme.crimson)
                            .pointingHandCursor()
                        }
                        ProgressTrackBar(fraction: dl.fraction, tint: portalAccent, trackColor: .white.opacity(0.18), height: 4)
                    }
                    .padding(.top, 12)
                } else if isLoadingThisModel {
                    VStack(alignment: .leading, spacing: 7) {
                        HStack(spacing: 6) {
                            PicavinciSpinner(size: 11.5, lineWidth: 1.7, color: .white)
                            Text(
                                store.isStartingServer
                                    ? store.L("正在拉起本地引擎…", "Starting engine…")
                                    : store.L("正在加载权重与暖机…", "Loading weights & warming…")
                            )
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(.white)
                            .lineLimit(1)
                            Spacer()
                            if let started = store.modelLoadStartedAt, !isSnapshotRendering {
                                TimelineView(.periodic(from: started, by: 0.5)) { tl in
                                    let sec = max(0, tl.date.timeIntervalSince(started))
                                    Text(String(format: "%.0fs", sec))
                                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                        .foregroundStyle(Color(hex: 0xCBD5E1))
                                }
                            }
                        }
                        ProgressTrackBar(
                            fraction: max(0.15, Double(store.serverStatus.progress.percent) / 100.0),
                            tint: portalAccent,
                            trackColor: .white.opacity(0.18),
                            height: 4
                        )
                    }
                    .padding(.top, 12)
                    .overlay(alignment: .top) {
                        Rectangle()
                            .fill(.white.opacity(0.12))
                            .frame(height: 0.75)
                            .padding(.top, 4)
                    }
                } else {
                    HStack(spacing: 8) {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 5) {
                                Circle()
                                    .fill(model.downloaded ? (isActiveResident ? theme.sage : Color(hex: 0xCBD5E1)) : Color(hex: 0x64748B))
                                    .frame(width: 5.5, height: 5.5)
                                Text(model.downloaded ? (model.aneCacheStatus.isReady ? store.L("本地就绪 · ANE", "Ready · ANE") : store.L("本地已下载", "Ready")) : store.L("未下载", "Remote"))
                                    .font(.system(size: 10.5, weight: .medium))
                                    .foregroundStyle(Color(hex: 0xCBD5E1))
                            }
                            Text(memoryBudgetTag)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(Color(hex: 0x94A3B8))
                        }

                        Spacer(minLength: 4)

                        if isActiveResident {
                            AtelierSecondaryButton(
                                title: store.L("卸载", "Unload"),
                                symbol: "eject",
                                theme: theme,
                                disabled: store.isMutatingModel,
                                compact: true,
                                forceDark: true
                            ) {
                                store.unloadModel()
                            }
                            .fixedSize(horizontal: true, vertical: false)
                        } else if model.downloaded {
                            AtelierSecondaryButton(
                                title: store.L("加载", "Load"),
                                theme: theme,
                                disabled: store.isMutatingModel,
                                compact: true,
                                forceDark: true
                            ) {
                                store.loadModelAndAlignMode(model.id)
                            }
                            .fixedSize(horizontal: true, vertical: false)
                        } else {
                            AtelierSecondaryButton(
                                title: store.L("下载", "Get"),
                                symbol: "arrow.down",
                                theme: theme,
                                disabled: store.isBootstrappingRuntime,
                                compact: true,
                                forceDark: true
                            ) {
                                store.downloadModel(model.id)
                            }
                            .fixedSize(horizontal: true, vertical: false)
                        }
                    }
                    .padding(.top, 12)
                    .overlay(alignment: .top) {
                        Rectangle()
                            .fill(.white.opacity(0.12))
                            .frame(height: 0.75)
                            .padding(.top, 4)
                    }
                }
            }
            .padding(16)
        }
        .frame(maxWidth: .infinity)
        .frame(height: 384)
        .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
        .contentShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .strokeBorder(
                    Color.white.opacity(isHovered ? 0.22 : 0.10),
                    lineWidth: 0.75
                )
                .allowsHitTesting(false)
        )
        .shadow(
            color: Color.black.opacity(isHovered ? 0.34 : (theme.isDark ? 0.42 : 0.16)),
            radius: isHovered ? 24 : 14,
            y: isHovered ? 10 : 6
        )
        .offset(y: isHovered ? -4 : 0)
        .animation(DS.Motion.quickSpring, value: isHovered)
        .onHover { hovering in
            isHovered = hovering
        }
    }
}
