import AppKit
import SwiftUI

// MARK: - 2. GALLERY WORKSPACE (Apple Photos Frameless Masonry Art Wall + Refined Finder Filmstrip)

struct GalleryView: View {
    @ObservedObject var store: EngineStore
    let theme: InstrumentTheme

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @FocusState private var searchFocused: Bool

    private var items: [GalleryItem] { store.filteredGalleryItems }

    private var topHeaderReservedHeight: CGFloat {
        DS.topBarHeight + 54
    }

    var body: some View {
        ZStack(alignment: .bottom) {
            ZStack(alignment: .top) {
                // Content Stage: Full-Bleed Masonry Art Wall (Scrolls Under Frosted Top Veil!) or Refined Finder Filmstrip
                if items.isEmpty {
                    emptyGalleryStage
                        .padding(.top, topHeaderReservedHeight)
                } else if store.galleryDisplayMode == .finder {
                    GalleryFinderWorkspaceView(store: store, items: items, theme: theme)
                        .padding(.top, topHeaderReservedHeight)
                } else {
                    masonryArtWall
                }

                // Progressive Frosted-Glass Top Veil (Real-Time Blurred Artwork Bleeds Smoothly Underneath!)
                if !items.isEmpty && store.galleryDisplayMode == .grid {
                    progressiveFrostedHeaderVeil
                        .frame(height: DS.topBarHeight + 78)
                        .allowsHitTesting(false)
                }

                // Floating Borderless Gallery Control Ribbon
                galleryControlRibbon
                    .padding(.horizontal, 24)
                    .padding(.top, DS.topBarHeight + 6)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            // Floating Multi-Select Batch Action Dock
            if store.isGallerySelectionMode {
                selectionBatchDock
                    .padding(.bottom, 22)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .onChange(of: searchFocused) { _, focused in
            store.isTextInputFocused = focused
        }
        .onDisappear {
            if searchFocused {
                store.isTextInputFocused = false
            }
        }
    }

    /// Apple Photos / macOS Tahoe progressive frosted-glass header veil with smooth alpha falloff (zero hard edge).
    private var progressiveFrostedHeaderVeil: some View {
        ZStack {
            if !isSnapshotRendering {
                Rectangle()
                    .fill(.ultraThinMaterial)
            }
            LinearGradient(
                stops: [
                    .init(color: theme.canvas.opacity(theme.isDark ? 0.62 : 0.56), location: 0.0),
                    .init(color: theme.canvas.opacity(theme.isDark ? 0.36 : 0.32), location: 0.62),
                    .init(color: theme.canvas.opacity(0.0), location: 1.0)
                ],
                startPoint: .top,
                endPoint: .bottom
            )
        }
        .mask(
            LinearGradient(
                stops: [
                    .init(color: .black, location: 0.0),
                    .init(color: .black, location: 0.68),
                    .init(color: .black.opacity(0.52), location: 0.86),
                    .init(color: .clear, location: 1.0)
                ],
                startPoint: .top,
                endPoint: .bottom
            )
        )
    }

    // MARK: - Control Ribbon (Floating Liquid Glass — Zero Header Seam)

    private var galleryControlRibbon: some View {
        HStack(spacing: 12) {
            // Left: Minimalist Filter Pills
            HStack(spacing: 4) {
                filterPill(id: "all", title: store.L("全部", "All"), count: store.galleryItems.count)
                filterPill(
                    id: "qwen-image-2.1-turbo",
                    title: "Qwen-2.1",
                    count: store.galleryItems.filter { $0.modelID == "qwen-image-2.1-turbo" }.count
                )
                filterPill(
                    id: "z-image-turbo",
                    title: "Z-Image",
                    count: store.galleryItems.filter { $0.modelID == "z-image-turbo" }.count
                )
                filterPill(
                    id: "minimax-h3-turbo",
                    title: store.L("视频", "Video"),
                    count: store.galleryItems.filter { $0.isVideo }.count
                )
            }
            .padding(3)
            .picavinciGlass(in: Capsule(), theme: theme)

            Spacer(minLength: 10)

            // Search Capsule
            HStack(spacing: 6) {
                PicavinciIcon(symbol: .search, size: 12.5, strokeWidth: 1.7)
                    .foregroundStyle(theme.inkTertiary)

                if isSnapshotRendering {
                    Text(store.gallerySearchQuery.isEmpty ? store.L("搜索提示词或模型…", "Search prompts…") : store.gallerySearchQuery)
                        .font(.system(size: 12))
                        .foregroundStyle(store.gallerySearchQuery.isEmpty ? theme.inkTertiary : theme.inkPrimary)
                        .frame(width: 148, alignment: .leading)
                } else {
                    TextField(store.L("搜索提示词或模型…", "Search prompts…"), text: $store.gallerySearchQuery)
                        .textFieldStyle(.plain)
                        .focusEffectDisabled()
                        .font(.system(size: 12))
                        .foregroundStyle(theme.inkPrimary)
                        .focused($searchFocused)
                        .frame(width: 148)
                }

                if !store.gallerySearchQuery.isEmpty {
                    Button {
                        store.gallerySearchQuery = ""
                    } label: {
                        PicavinciIcon(symbol: .close, size: 10.5, strokeWidth: 1.9)
                            .foregroundStyle(theme.inkTertiary)
                    }
                    .buttonStyle(.plain)
                    .pointingHandCursor()
                }
            }
            .padding(.horizontal, 11)
            .frame(height: 30)
            .picavinciGlass(in: Capsule(), theme: theme)

            // Continuous Apple Photos Column Density Scrubber (Grid Mode Only)
            if store.galleryDisplayMode == .grid {
                HStack(spacing: 7) {
                    Button {
                        PicavinciHaptics.generic()
                        withAnimation(DS.Motion.panelSpring) {
                            store.galleryColumnCount = min(5, store.galleryColumnCount + 1)
                        }
                    } label: {
                        PicavinciIcon(symbol: .gridDense, size: 11.5)
                            .foregroundStyle(theme.inkSecondary)
                    }
                    .buttonStyle(.plain)
                    .pointingHandCursor()
                    .picavinciTooltip(store.L("缩小缩略图（更多列）", "More Columns"), edge: .bottom)

                    // Pure-SwiftUI Apple Photos continuous column scrubber (works identically live & in Retina snapshots!)
                    AtelierPrecisionSlider(
                        value: Binding(
                            get: { Double(7 - store.galleryColumnCount) },
                            set: { val in
                                let target = max(2, min(5, 7 - Int(val.rounded())))
                                if target != store.galleryColumnCount {
                                    PicavinciHaptics.alignment()
                                    withAnimation(DS.Motion.panelSpring) {
                                        store.galleryColumnCount = target
                                    }
                                }
                            }
                        ),
                        range: 2...5,
                        step: 1,
                        accentColor: theme.accent,
                        theme: theme
                    )
                    .frame(width: 68, height: 18)

                    Button {
                        PicavinciHaptics.generic()
                        withAnimation(DS.Motion.panelSpring) {
                            store.galleryColumnCount = max(2, store.galleryColumnCount - 1)
                        }
                    } label: {
                        PicavinciIcon(symbol: .gridLarge, size: 12.5, strokeWidth: 1.7)
                            .foregroundStyle(theme.inkSecondary)
                    }
                    .buttonStyle(.plain)
                    .pointingHandCursor()
                    .picavinciTooltip(store.L("放大缩略图（更少列）", "Fewer Columns"), edge: .bottom)
                }
                .padding(.horizontal, 10)
                .frame(height: 30)
                .picavinciGlass(in: Capsule(), theme: theme)
                .help(store.L("调整画廊缩放密度（2–5 列）", "Adjust gallery tile density (2–5 columns)"))
            }

            // Grid / Finder Switcher
            SlidingSegmentedControl(
                items: GalleryDisplayMode.allCases.map { mode in
                    .init(value: mode, title: mode.title(in: store.language), symbol: mode.symbolName)
                },
                selection: Binding(
                    get: { store.galleryDisplayMode },
                    set: { newMode in
                        withAnimation(DS.Motion.tabSpring) {
                            store.galleryDisplayMode = newMode
                            if newMode == .finder, store.selectedGalleryItemID == nil, let first = items.first {
                                store.selectedGalleryItemID = first.id
                            }
                        }
                    }
                ),
                theme: theme,
                itemPaddingH: 10,
                height: 24,
                glassContainer: true
            )

            // Explicit Labeled Sort Order Pill (最新 vs 最快 — Unmistakable Feedback!)
            Button {
                PicavinciHaptics.generic()
                withAnimation(DS.Motion.panelSpring) {
                    store.gallerySortOrder = (store.gallerySortOrder == .newest) ? .fastest : .newest
                }
            } label: {
                HStack(spacing: 5) {
                    PicavinciIcon(
                        symbol: store.gallerySortOrder == .newest ? .sortRecent : .bolt,
                        size: 12,
                        strokeWidth: 1.7
                    )
                    Text(store.gallerySortOrder == .newest ? store.L("按时间", "Newest") : store.L("按耗时", "Fastest"))
                        .font(.system(size: 11.5, weight: .medium))
                }
                .foregroundStyle(theme.inkPrimary)
                .padding(.horizontal, 10)
                .frame(height: 30)
                .picavinciGlass(in: Capsule(), theme: theme, elevated: store.gallerySortOrder == .fastest, interactive: true)
            }
            .buttonStyle(TactilePressButtonStyle())
            .pointingHandCursor()
            .help(store.L("切换按创建时间或按推理秒数排序", "Toggle sort by creation time vs generation speed"))

            // Batch Select Toggle Orb
            PicavinciGlassOrbButton(
                symbol: store.isGallerySelectionMode ? "checkmark.circle.fill" : "checkmark.circle",
                tooltip: store.L("批量选择管理", "Batch Select"),
                theme: theme,
                isActive: store.isGallerySelectionMode,
                size: 30,
                tooltipEdge: .leading
            ) {
                PicavinciHaptics.generic()
                withAnimation(DS.Motion.quickSpring) {
                    store.toggleGallerySelectionMode()
                }
            }
        }
    }

    private func filterPill(id: String, title: String, count: Int) -> some View {
        let active = store.galleryModelFilter == id
        return Button {
            PicavinciHaptics.generic()
            withAnimation(DS.Motion.quickSpring) {
                store.galleryModelFilter = id
            }
        } label: {
            HStack(spacing: 4) {
                Text(title)
                    .font(.system(size: 11.5, weight: active ? .semibold : .medium))
                if count > 0 {
                    Text("\(count)")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(active ? theme.accent : theme.inkTertiary)
                }
            }
            .foregroundStyle(active ? theme.inkPrimary : theme.inkSecondary)
            .padding(.horizontal, 10)
            .frame(height: 24)
            .background(
                Capsule().fill(active ? (theme.isDark ? Color.white.opacity(0.13) : Color.black.opacity(0.08)) : Color.clear)
            )
        }
        .buttonStyle(.plain)
        .pointingHandCursor()
    }

    // MARK: - Frameless Aspect-Aware Masonry Art Wall (Deterministic O(N) Layout — Zero LazyVStack Hang!)

    private var masonryArtWall: some View {
        let colCount = max(2, min(5, store.galleryColumnCount))
        let lang = store.language
        let sortOrder = store.gallerySortOrder
        let selectionMode = store.isGallerySelectionMode
        let selectedIDs = store.selectedGalleryIDs
        let repoRoot = store.repoRoot

        return SnapshotSafeScrollContainer {
            MasonryGridLayout(columns: colCount, spacing: 10) {
                ForEach(items) { item in
                    let clampedAR = CGFloat(min(max(item.aspectRatio, 0.55), 2.1))
                    let thumb = isSnapshotRendering
                        ? (store.cachedThumbnail(for: item) ?? store.loadImage(for: item))
                        : store.cachedThumbnail(for: item)
                    GalleryArtworkTile(
                        item: item,
                        thumbnail: thumb,
                        theme: theme,
                        language: lang,
                        sortOrder: sortOrder,
                        isSelectionMode: selectionMode,
                        isSelected: selectedIDs.contains(item.id),
                        mediaURL: item.localMediaURL(repoRoot: repoRoot),
                        onAppearTile: {
                            if !isSnapshotRendering {
                                store.requestThumbnail(for: item)
                            }
                        },
                        onTap: {
                            PicavinciHaptics.generic()
                            if store.isGallerySelectionMode {
                                store.toggleGalleryItemSelection(item.id)
                            } else {
                                store.openLightbox(for: item)
                            }
                        },
                        onOpenLightbox: {
                            withAnimation(DS.Motion.panelSpring) { store.openLightbox(for: item) }
                        },
                        onAddToCanvas: { store.addToDesignBoard(item) },
                        onEnterEdit: { store.enterEditMode(with: item) },
                        onReuseInStudio: { store.reuseInStudio(item) },
                        onCopy: { store.copyArtwork(item) },
                        onSave: { store.saveArtwork(item) },
                        onRevealInFinder: { store.revealInFinder(item) },
                        onDelete: { store.deleteGalleryItem(item) }
                    )
                    .equatable()
                    .layoutValue(key: MasonryAspectRatioKey.self, value: clampedAR)
                }
            }
            .padding(.horizontal, 24)
            .padding(.top, topHeaderReservedHeight + 4)
            .padding(.bottom, selectionMode ? 88 : 36)
        }
    }

    // MARK: - Empty Stage

    private var emptyGalleryStage: some View {
        VStack(spacing: 14) {
            Spacer()
            PicavinciPrismMarkView(theme: theme, size: 46)
                .opacity(0.65)
            Text(store.galleryItems.isEmpty
                 ? store.L("画廊尚无作品", "Your Gallery Is Empty")
                 : store.L("没有匹配当前筛选的作品", "No Matching Artworks"))
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(theme.inkPrimary)
            Text(store.galleryItems.isEmpty
                 ? store.L("在工作台创作的第一张图像或音画视频将自动收藏于此。", "Images and cinema videos you create in Studio appear here automatically.")
                 : store.L("尝试清空搜索关键词或切换全部模型筛选。", "Clear your search query or switch back to All Models."))
                .font(.system(size: 12.5))
                .foregroundStyle(theme.inkSecondary)

            if !store.galleryItems.isEmpty {
                AtelierSecondaryButton(title: store.L("重置筛选", "Reset Filters"), theme: theme) {
                    store.gallerySearchQuery = ""
                    store.galleryModelFilter = "all"
                }
                .padding(.top, 4)
            } else {
                AtelierPrimaryButton(title: store.L("前往工作台创作", "Open Studio"), symbol: "sparkles", theme: theme) {
                    withAnimation(DS.Motion.tabSpring) {
                        store.selectedWorkspace = .studio
                    }
                }
                .padding(.top, 4)
            }
            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Floating Batch Selection Dock

    private var selectionBatchDock: some View {
        HStack(spacing: 14) {
            Text(store.L("已选 \(store.selectedGalleryIDs.count) 项", "\(store.selectedGalleryIDs.count) Selected"))
                .font(.system(size: 12.5, weight: .semibold))
                .monospacedDigit()
                .foregroundStyle(theme.inkPrimary)

            Rectangle().fill(theme.hairline).frame(width: 1, height: 16)

            Button(store.L("全选", "Select All")) {
                PicavinciHaptics.generic()
                store.selectAllFilteredGalleryItems()
            }
            .buttonStyle(.plain)
            .font(.system(size: 12, weight: .medium))
            .foregroundStyle(theme.inkSecondary)
            .pointingHandCursor()

            Button {
                PicavinciHaptics.generic()
                store.deleteSelectedGalleryItems()
            } label: {
                HStack(spacing: 5) {
                    PicavinciIcon(symbol: .trash, size: 12, strokeWidth: 1.7)
                    Text(store.L("移至废纸篓", "Move to Trash"))
                        .font(.system(size: 12, weight: .semibold))
                }
                .foregroundStyle(store.selectedGalleryIDs.isEmpty ? theme.inkTertiary : theme.crimson)
            }
            .buttonStyle(.plain)
            .disabled(store.selectedGalleryIDs.isEmpty)
            .pointingHandCursor()

            AtelierSecondaryButton(title: store.L("完成", "Done"), theme: theme, compact: true) {
                withAnimation(DS.Motion.quickSpring) {
                    store.toggleGallerySelectionMode()
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 9)
        .picavinciGlass(in: Capsule(), theme: theme, elevated: true)
    }
}

// MARK: - Deterministic O(N) Masonry Grid Layout (Eliminates SwiftUI Multi-Column LazyVStack Hang)

private struct MasonryAspectRatioKey: LayoutValueKey {
    static let defaultValue: CGFloat = 1.0
}

private struct MasonryGridLayout: Layout {
    let columns: Int
    let spacing: CGFloat

    struct Cache {
        var width: CGFloat = -1
        var columns: Int = 0
        var frames: [CGRect] = []
        var totalHeight: CGFloat = 0
    }

    func makeCache(subviews: Subviews) -> Cache {
        Cache()
    }

    func updateCache(_ cache: inout Cache, subviews: Subviews) {
        cache.width = -1
    }

    private func computeLayout(width: CGFloat, subviews: Subviews, cache: inout Cache) {
        let cols = max(1, columns)
        let safeWidth = max(120, width)
        if abs(cache.width - safeWidth) < 0.5 && cache.columns == cols && cache.frames.count == subviews.count {
            return
        }

        let colWidth = max(40, (safeWidth - spacing * CGFloat(cols - 1)) / CGFloat(cols))
        var colHeights = Array(repeating: CGFloat(0), count: cols)
        var frames: [CGRect] = []
        frames.reserveCapacity(subviews.count)

        for subview in subviews {
            var shortestIdx = 0
            var minH = colHeights[0]
            if cols > 1 {
                for idx in 1..<cols where colHeights[idx] < minH {
                    minH = colHeights[idx]
                    shortestIdx = idx
                }
            }

            let ar = min(max(subview[MasonryAspectRatioKey.self], 0.55), 2.1)
            let tileHeight = max(48, (colWidth / ar).rounded(.toNearestOrAwayFromZero))
            let x = CGFloat(shortestIdx) * (colWidth + spacing)
            let y = colHeights[shortestIdx]
            frames.append(CGRect(x: x, y: y, width: colWidth, height: tileHeight))
            colHeights[shortestIdx] = y + tileHeight + spacing
        }

        cache.width = safeWidth
        cache.columns = cols
        cache.frames = frames
        cache.totalHeight = max(0, (colHeights.max() ?? 0) - spacing)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout Cache) -> CGSize {
        let width = proposal.width ?? 960
        computeLayout(width: width, subviews: subviews, cache: &cache)
        return CGSize(width: width, height: cache.totalHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout Cache) {
        computeLayout(width: bounds.width, subviews: subviews, cache: &cache)
        for (idx, subview) in subviews.enumerated() where idx < cache.frames.count {
            let rect = cache.frames[idx]
            subview.place(
                at: CGPoint(x: bounds.minX + rect.minX, y: bounds.minY + rect.minY),
                anchor: .topLeading,
                proposal: ProposedViewSize(width: rect.width, height: rect.height)
            )
        }
    }
}

// MARK: - Frameless Gallery Artwork Tile (Equatable, Zero Store Observation, Concrete Overlays)

private struct GalleryArtworkTile: View, Equatable {
    let item: GalleryItem
    let thumbnail: NSImage?
    let theme: InstrumentTheme
    let language: AppLanguage
    let sortOrder: GallerySortOrder
    let isSelectionMode: Bool
    let isSelected: Bool
    let mediaURL: URL?

    let onAppearTile: () -> Void
    let onTap: () -> Void
    let onOpenLightbox: () -> Void
    let onAddToCanvas: () -> Void
    let onEnterEdit: () -> Void
    let onReuseInStudio: () -> Void
    let onCopy: () -> Void
    let onSave: () -> Void
    let onRevealInFinder: () -> Void
    let onDelete: () -> Void

    @State private var isHovered: Bool = false

    nonisolated static func == (lhs: GalleryArtworkTile, rhs: GalleryArtworkTile) -> Bool {
        lhs.item == rhs.item
            && lhs.thumbnail === rhs.thumbnail
            && lhs.theme.isDark == rhs.theme.isDark
            && lhs.language == rhs.language
            && lhs.sortOrder == rhs.sortOrder
            && lhs.isSelectionMode == rhs.isSelectionMode
            && lhs.isSelected == rhs.isSelected
            && lhs.mediaURL == rhs.mediaURL
    }

    var body: some View {
        Rectangle()
            .fill(theme.bezelTray)
            .overlay {
                if let img = thumbnail {
                    Image(nsImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .allowsHitTesting(false)
                } else {
                    PicavinciIcon(symbol: item.isVideo ? .cinema : .photo, size: 22, strokeWidth: 1.5)
                        .foregroundStyle(theme.inkTertiary.opacity(0.6))
                        .allowsHitTesting(false)
                }
            }
            .clipped()
            // Subtle Hover Whisper Scrim (Concrete Overlay — Never Contests Parent Size!)
            .overlay(alignment: .bottom) {
                if isHovered && !isSelectionMode {
                    LinearGradient(
                        colors: [.clear, .black.opacity(0.74)],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                    .frame(height: 68)
                    .overlay(alignment: .bottomLeading) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(item.humanReadableTitle(in: language))
                                .font(.system(size: 11.5, weight: .medium))
                                .foregroundStyle(.white)
                                .lineLimit(1)
                            HStack(spacing: 6) {
                                Text(item.modelDisplayName)
                                    .font(.system(size: 10, weight: .medium))
                                    .foregroundStyle(.white.opacity(0.78))
                                if item.telemetry.totalSeconds > 0 {
                                    Text(String(format: "%.1fs", item.telemetry.totalSeconds))
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundStyle(.white.opacity(0.7))
                                }
                            }
                        }
                        .padding(.horizontal, 10)
                        .padding(.bottom, 9)
                        .padding(.trailing, item.isVideo ? 64 : 10)
                    }
                    .transition(.opacity)
                    .allowsHitTesting(false)
                }
            }
            // Bottom-Left: Subtle Sort Metric Pill
            .overlay(alignment: .bottomLeading) {
                if !isHovered && !isSelectionMode {
                    HStack(spacing: 4) {
                        if sortOrder == .fastest {
                            PicavinciIcon(symbol: .bolt, size: 9)
                                .foregroundStyle(.white.opacity(0.88))
                            Text(item.telemetry.totalSeconds > 0 ? String(format: "%.1fs", item.telemetry.totalSeconds) : "—")
                                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                .monospacedDigit()
                        } else {
                            Text(Self.shortDateLabel(ms: item.createdAt))
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .monospacedDigit()
                            if item.telemetry.totalSeconds > 0 {
                                Text("·")
                                    .opacity(0.55)
                                Text(String(format: "%.1fs", item.telemetry.totalSeconds))
                                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                    .monospacedDigit()
                            }
                        }
                    }
                    .foregroundStyle(.white.opacity(0.92))
                    .padding(.horizontal, 7.5)
                    .padding(.vertical, 3.5)
                    .background(.black.opacity(0.52), in: Capsule())
                    .overlay(Capsule().strokeBorder(.white.opacity(0.12), lineWidth: 0.5))
                    .padding(8)
                    .allowsHitTesting(false)
                }
            }
            // Bottom-Right: Cinema Duration Capsule
            .overlay(alignment: .bottomTrailing) {
                if item.isVideo {
                    HStack(spacing: 4) {
                        PicavinciIcon(symbol: .play, size: 9)
                        Text(String(format: "%.1fs", item.durationSeconds ?? 3.0))
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                        if item.hasAudio == true {
                            PicavinciIcon(symbol: .waveform, size: 9.5, strokeWidth: 1.8)
                                .foregroundStyle(theme.sage)
                        }
                    }
                    .foregroundStyle(.white)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(.black.opacity(0.66), in: Capsule())
                    .overlay(Capsule().strokeBorder(.white.opacity(0.16), lineWidth: 0.6))
                    .padding(8)
                    .allowsHitTesting(false)
                }
            }
            // Top-Left: Selection Checkbox (Only in Multi-Select Mode)
            .overlay(alignment: .topLeading) {
                if isSelectionMode {
                    ZStack {
                        Circle()
                            .fill(isSelected ? theme.accent : Color.black.opacity(0.45))
                            .frame(width: 22, height: 22)
                        Circle()
                            .strokeBorder(.white.opacity(isSelected ? 0.9 : 0.65), lineWidth: 1.5)
                            .frame(width: 22, height: 22)
                        if isSelected {
                            PicavinciIcon(symbol: .check, size: 11.5, strokeWidth: 2.2)
                                .foregroundStyle(theme.accentForeground)
                        }
                    }
                    .shadow(color: .black.opacity(0.35), radius: 4, y: 2)
                    .padding(9)
                    .allowsHitTesting(false)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(
                        isSelected ? theme.accent : (isHovered ? Color.white.opacity(theme.isDark ? 0.24 : 0.65) : theme.hairline),
                        lineWidth: isSelected ? 2.2 : 0.75
                    )
                    .allowsHitTesting(false)
            )
            .shadow(color: .black.opacity(isHovered ? 0.28 : (theme.isDark ? 0.22 : 0.08)), radius: isHovered ? 16 : 6, y: isHovered ? 8 : 3)
            .scaleEffect(isHovered && !isSelectionMode ? 1.012 : 1.0)
            .animation(DS.Motion.quickSpring, value: isHovered)
            .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .onHover { hovering in
                isHovered = hovering
            }
            .onAppear {
                onAppearTile()
            }
            .onTapGesture {
                onTap()
            }
            .modifier(SnapshotSafeDraggableFileModifier(url: mediaURL))
            .contextMenu {
                if item.isVideo {
                    Button(language.tr("全屏影院播放", "Play in Cinema Lightbox")) { onOpenLightbox() }
                    Button(language.tr("复用提示词与视频参数", "Reuse Video Parameters")) { onReuseInStudio() }
                    Divider()
                    Button(language.tr("导出 MP4…", "Export MP4…")) { onSave() }
                    Button(language.tr("在访达中显示", "Reveal in Finder")) { onRevealInFinder() }
                    Divider()
                    Button(language.tr("移至废纸篓", "Move to Trash"), role: .destructive) { onDelete() }
                } else {
                    Button(language.tr("查看大图", "Open in Lightbox")) { onOpenLightbox() }
                    Button(language.tr("添加到当前画布", "Add to Current Canvas")) { onAddToCanvas() }
                    Button(language.tr("进入局部精修", "Retouch in Darkroom")) { onEnterEdit() }
                    Button(language.tr("复用提示词与参数", "Reuse in Studio")) { onReuseInStudio() }
                    Divider()
                    Button(language.tr("拷贝图像", "Copy Image")) { onCopy() }
                    Button(language.tr("另存为…", "Save As…")) { onSave() }
                    Button(language.tr("在访达中显示", "Reveal in Finder")) { onRevealInFinder() }
                    Divider()
                    Button(language.tr("移至废纸篓", "Move to Trash"), role: .destructive) { onDelete() }
                }
            }
            .pointingHandCursor()
    }

    private static let todayFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "HH:mm"
        return df
    }()

    private static let monthDayFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "MM/dd"
        return df
    }()

    private static func shortDateLabel(ms: Int64) -> String {
        guard ms > 0 else { return "" }
        let date = Date(timeIntervalSince1970: TimeInterval(ms) / 1000.0)
        if Calendar.current.isDateInToday(date) {
            return todayFormatter.string(from: date)
        }
        return monthDayFormatter.string(from: date)
    }
}

// MARK: - Refined Finder Gallery View (Human-Readable Title + Edge-Fade Filmstrip + Inside Expand Orb)

private struct GalleryFinderWorkspaceView: View {
    @ObservedObject var store: EngineStore
    let items: [GalleryItem]
    let theme: InstrumentTheme

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering

    private var activeItem: GalleryItem? {
        store.activeFinderItem ?? items.first
    }

    var body: some View {
        VStack(spacing: 0) {
            // Main Stage + Optional Translucent Side Details Sheet
            HStack(spacing: 0) {
                    // Center Artwork / Cinema Stage + Left/Right Navigation Chevrons
                    GeometryReader { geo in
                        ZStack {
                            if let item = activeItem {
                                finderMainPreview(item: item, in: geo.size)
                                    .id(item.id)
                                    .transition(.opacity.combined(with: .scale(scale: 0.985)))
                            }

                            // Left & Right Gallery Navigation Orbs
                            if items.count > 1 {
                                HStack {
                                    PicavinciGlassOrbButton(
                                        symbol: "chevron.left",
                                        tooltip: "",
                                        theme: theme,
                                        size: 38
                                    ) {
                                        withAnimation(DS.Motion.quickSpring) {
                                            store.stepFinderSelection(delta: -1)
                                        }
                                    }
                                    .padding(.leading, 18)

                                    Spacer()

                                    PicavinciGlassOrbButton(
                                        symbol: "chevron.right",
                                        tooltip: "",
                                        theme: theme,
                                        size: 38
                                    ) {
                                        withAnimation(DS.Motion.quickSpring) {
                                            store.stepFinderSelection(delta: 1)
                                        }
                                    }
                                    .padding(.trailing, 18)
                                }
                            }
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .animation(DS.Motion.quickSpring, value: activeItem?.id)
                        .overlay(alignment: .topTrailing) {
                            if let item = activeItem {
                                HStack(spacing: 8) {
                                    PicavinciGlassOrbButton(
                                        symbol: "arrow.up.left.and.arrow.down.right",
                                        tooltip: store.L("全屏大图 (Space)", "Open Fullscreen Lightbox (Space)"),
                                        theme: theme,
                                        size: 32
                                    ) {
                                        store.openLightbox(for: item)
                                    }

                                    PicavinciGlassOrbButton(
                                        symbol: "sidebar.right",
                                        tooltip: store.L("切换详情信息面板", "Toggle Metadata Sheet"),
                                        theme: theme,
                                        isActive: store.showFinderInspector,
                                        size: 32
                                    ) {
                                        withAnimation(DS.Motion.panelSpring) {
                                            store.showFinderInspector.toggle()
                                        }
                                    }
                                }
                                .padding(.top, 12)
                                .padding(.trailing, 18)
                            }
                        }
                    }

                // Right Metadata Glass Sheet (Human-Readable Title — Never Raw Timestamp Filename!)
                if store.showFinderInspector, let item = activeItem {
                    finderMetadataSheet(item: item)
                        .frame(width: 276)
                        .padding(.trailing, 20)
                        .padding(.vertical, 8)
                        .transition(.move(edge: .trailing).combined(with: .opacity))
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            // Bottom Edge-Faded Filmstrip Scrubber
            filmstripBar
                .frame(height: 84)
                .padding(.horizontal, 24)
                .padding(.bottom, 16)
                .padding(.top, 8)
        }
    }

    @ViewBuilder
    private func finderMainPreview(item: GalleryItem, in size: CGSize) -> some View {
        let maxW = max(240, size.width - 136)
        let maxH = max(200, size.height - 32)
        let ar = CGFloat(max(item.aspectRatio, 0.3))
        let fitted = fittedSize(aspectRatio: ar, maxWidth: maxW, maxHeight: maxH)

        if item.isVideo {
            AtelierVideoPlayerView(
                videoURL: store.videoFileURL(for: item),
                posterImage: store.loadImage(for: item),
                durationSeconds: item.durationSeconds ?? 3.0,
                hasAudio: item.hasAudio ?? true,
                width: fitted.width,
                height: fitted.height,
                theme: theme,
                onExpand: {
                    withAnimation(DS.Motion.panelSpring) {
                        store.openLightbox(for: item)
                    }
                }
            )
            .shadow(color: .black.opacity(0.32), radius: 24, y: 12)
        } else if let img = store.loadImage(for: item) {
            Image(nsImage: img)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .frame(width: fitted.width, height: fitted.height)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(theme.hairlineStrong, lineWidth: 0.75)
                )
                .shadow(color: .black.opacity(theme.isDark ? 0.42 : 0.14), radius: 26, y: 14)
                .modifier(SnapshotSafeDraggableFileModifier(url: item.localMediaURL(repoRoot: store.repoRoot)))
                .onTapGesture(count: 2) {
                    withAnimation(DS.Motion.panelSpring) {
                        store.openLightbox(for: item)
                    }
                }
        }
    }

    private func finderMetadataSheet(item: GalleryItem) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            // Human-Readable Prompt Title
            VStack(alignment: .leading, spacing: 6) {
                Text(item.humanReadableTitle(in: store.language))
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(theme.inkPrimary)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)

                Text("\(item.modelDisplayName)  ·  \(item.width)×\(item.height)")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(theme.inkSecondary)
            }

            Rectangle().fill(theme.hairline).frame(height: 0.75)

            VStack(spacing: 8) {
                specRow(store.L("随机种子", "Seed"), "#\(item.seed)")
                if item.telemetry.totalSeconds > 0 {
                    specRow(store.L("推理耗时", "Elapsed"), String(format: "%.2fs", item.telemetry.totalSeconds))
                }
                if item.telemetry.peakMemoryGB > 0 {
                    specRow(store.L("峰值内存", "Peak RAM"), String(format: "%.2f GB", item.telemetry.peakMemoryGB))
                }
                if item.isVideo {
                    specRow(store.L("视频规格", "Cinema"), "\(String(format: "%.1fs", item.durationSeconds ?? 3.0)) · \(item.fps ?? 24)fps")
                }
                specRow(
                    store.L("异构后端", "Backend"),
                    item.telemetry.backendLabel
                        .replacingOccurrences(of: "Metal GPU + ANE", with: "GPU + ANE")
                )
            }

            Spacer(minLength: 8)

            // Primary Contextual Actions
            VStack(spacing: 8) {
                if !item.isVideo {
                    AtelierPrimaryButton(
                        title: store.L("局部精修", "Retouch in Darkroom"),
                        symbol: "wand.and.stars",
                        theme: theme,
                        fullWidth: true,
                        height: 34
                    ) {
                        store.enterEditMode(with: item)
                    }
                }

                HStack(spacing: 8) {
                    AtelierSecondaryButton(
                        title: store.L("复用参数", "Reuse"),
                        symbol: "arrow.uturn.backward",
                        theme: theme,
                        fullWidth: true,
                        compact: true
                    ) {
                        store.reuseInStudio(item)
                    }

                    AtelierSecondaryButton(
                        title: store.L("导出", "Save"),
                        symbol: "square.and.arrow.down",
                        theme: theme,
                        fullWidth: true,
                        compact: true
                    ) {
                        store.saveArtwork(item)
                    }
                }

                HStack(spacing: 8) {
                    AtelierSecondaryButton(
                        title: store.L("访达", "Finder"),
                        symbol: "folder",
                        theme: theme,
                        fullWidth: true,
                        compact: true
                    ) {
                        store.revealInFinder(item)
                    }

                    AtelierSecondaryButton(
                        title: store.L("废纸篓", "Trash"),
                        symbol: "trash",
                        theme: theme,
                        isDestructive: true,
                        fullWidth: true,
                        compact: true
                    ) {
                        store.deleteGalleryItem(item)
                    }
                }
            }
        }
        .padding(16)
        .picavinciGlass(in: RoundedRectangle(cornerRadius: 18, style: .continuous), theme: theme)
    }

    private func specRow(_ label: String, _ value: String) -> some View {
        HStack {
            Text(label)
                .font(.system(size: 11.5))
                .foregroundStyle(theme.inkSecondary)
            Spacer()
            Text(value)
                .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                .foregroundStyle(theme.inkPrimary)
                .lineLimit(1)
        }
    }

    @ViewBuilder
    private var filmstripBar: some View {
        let edgeMask = LinearGradient(
            stops: [
                .init(color: .clear, location: 0.0),
                .init(color: .black, location: 0.05),
                .init(color: .black, location: 0.95),
                .init(color: .clear, location: 1.0)
            ],
            startPoint: .leading,
            endPoint: .trailing
        )

        if isSnapshotRendering {
            let activeIdx = items.firstIndex(where: { $0.id == activeItem?.id }) ?? 0
            let start = max(0, min(activeIdx - 6, max(0, items.count - 14)))
            let end = min(items.count, start + 14)
            let visibleSlice = Array(items[start..<end])

            HStack(spacing: 8) {
                ForEach(visibleSlice) { item in
                    filmstripThumbCell(item: item)
                }
            }
            .frame(maxWidth: .infinity, alignment: .center)
            .clipped()
            .mask(edgeMask)
        } else {
            ScrollViewReader { proxy in
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(items) { item in
                            filmstripThumbCell(item: item)
                                .id(item.id)
                        }
                    }
                    .padding(.horizontal, 28)
                    .padding(.vertical, 6)
                }
                .mask(edgeMask)
                .onChange(of: store.selectedGalleryItemID) { _, newID in
                    if let newID {
                        withAnimation(DS.Motion.quickSpring) {
                            proxy.scrollTo(newID, anchor: .center)
                        }
                    }
                }
            }
        }
    }

    private func filmstripThumbCell(item: GalleryItem) -> some View {
        let isSelected = item.id == activeItem?.id
        let thumb = isSnapshotRendering
            ? (store.cachedThumbnail(for: item) ?? store.loadImage(for: item))
            : store.cachedThumbnail(for: item)

        return Button {
            PicavinciHaptics.alignment()
            withAnimation(DS.Motion.quickSpring) {
                store.selectedGalleryItemID = item.id
            }
        } label: {
            ZStack(alignment: .bottomTrailing) {
                Group {
                    if let img = thumb {
                        Image(nsImage: img)
                            .resizable()
                            .aspectRatio(contentMode: .fill)
                    } else {
                        Rectangle().fill(theme.bezelTray)
                    }
                }
                .frame(width: item.isVideo ? 88 : 62, height: 62)
                .clipped()
                .allowsHitTesting(false)

                if item.isVideo {
                    PicavinciIcon(symbol: .play, size: 8.5)
                        .foregroundStyle(.white)
                        .padding(4)
                        .background(.black.opacity(0.6), in: Circle())
                        .padding(4)
                        .allowsHitTesting(false)
                }
            }
            .frame(width: item.isVideo ? 88 : 62, height: 62)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(isSelected ? theme.accent : theme.hairline, lineWidth: isSelected ? 1.8 : 0.75)
                    .allowsHitTesting(false)
            )
            .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .scaleEffect(isSelected ? 1.05 : 0.96)
            .opacity(isSelected ? 1.0 : 0.74)
        }
        .buttonStyle(.plain)
        .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .onAppear {
            if !isSnapshotRendering {
                store.requestThumbnail(for: item)
            }
        }
        .pointingHandCursor()
    }

    private func fittedSize(aspectRatio: CGFloat, maxWidth: CGFloat, maxHeight: CGFloat) -> CGSize {
        if maxWidth / maxHeight > aspectRatio {
            return CGSize(width: maxHeight * aspectRatio, height: maxHeight)
        } else {
            return CGSize(width: maxWidth, height: maxWidth / aspectRatio)
        }
    }
}

// MARK: - Root-Level Full-Window Lightbox (Consistent Light/Dark Theme, Silky 120Hz Reveal, Async Full-Res Decode)

struct RootGalleryLightboxOverlay: View {
    @ObservedObject var store: EngineStore
    let item: GalleryItem
    let theme: InstrumentTheme

    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @State private var isPresented: Bool = false
    @State private var fullResImage: NSImage?
    @State private var fullResItemID: String = ""
    @State private var fullResBeforeImage: NSImage?
    @State private var fullResBeforeItemID: String = ""
    @State private var isSplitComparing: Bool = false
    @State private var splitFraction: Double = 0.5
    @State private var stepDirection: CGFloat = 1
    @State private var zoomScale: CGFloat = 1.0
    @State private var gestureZoomFactor: CGFloat = 1.0
    @State private var panOffset: CGSize = .zero
    @State private var gesturePanOffset: CGSize = .zero

    private var effectiveZoom: CGFloat {
        min(max(zoomScale * gestureZoomFactor, 0.6), 3.0)
    }

    private var filteredItems: [GalleryItem] { store.filteredGalleryItems }
    private var currentIndex: Int {
        filteredItems.firstIndex(where: { $0.id == item.id }) ?? 0
    }
    private var canNavigate: Bool { filteredItems.count > 1 }
    private var isDark: Bool { theme.isDark }

    /// Displays already-cached thumbnail on frame 0 so the open spring animation NEVER stalls decoding full PNG!
    private var displayedImage: NSImage? {
        if isSnapshotRendering {
            return store.loadImage(for: item)
        }
        if fullResItemID == item.id, let fullResImage {
            return fullResImage
        }
        return store.cachedThumbnail(for: item) ?? store.loadImage(for: item)
    }

    private func dismissSmoothly() {
        if isSnapshotRendering {
            store.closeLightbox()
            return
        }
        withAnimation(.spring(response: 0.24, dampingFraction: 0.90)) {
            isPresented = false
        }
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(210))
            store.closeLightbox()
        }
    }

    private var canCompareBeforeAfter: Bool {
        !item.isVideo && store.hasBeforeCompareImage(for: item)
    }

    private var displayedBeforeImage: NSImage? {
        if isSnapshotRendering {
            return store.resolveBeforeCompareImage(for: item)
        }
        if fullResBeforeItemID == item.id, let fullResBeforeImage {
            return fullResBeforeImage
        }
        return store.resolveBeforeCompareImage(for: item)
    }

    private func hydrateFullResolution(for target: GalleryItem) {
        guard !isSnapshotRendering, !target.isVideo else { return }
        let targetID = target.id
        let fileURL = target.localMediaURL(repoRoot: store.repoRoot)
        let beforeURL = store.resolveBeforeCompareURL(for: target)
        Task.detached(priority: .userInitiated) {
            let loaded: NSImage? = fileURL.flatMap { NSImage(contentsOf: $0) }
            let loadedBefore: NSImage? = beforeURL.flatMap { NSImage(contentsOf: $0) }
            await MainActor.run {
                if self.item.id == targetID {
                    if let loaded {
                        self.fullResImage = loaded
                        self.fullResItemID = targetID
                    }
                    if let loadedBefore {
                        self.fullResBeforeImage = loadedBefore
                        self.fullResBeforeItemID = targetID
                    }
                }
            }
        }
    }

    var body: some View {
        let show = isSnapshotRendering || isPresented
        let veilColor = isDark ? Color(hex: 0x06080C).opacity(0.94) : Color(hex: 0xF1F4F8).opacity(0.96)

        ZStack {
            // Consistent Light / Dark Full-Window Backdrop Veil
            veilColor
                .ignoresSafeArea()
                .opacity(show ? 1.0 : 0.0)
                .onTapGesture {
                    dismissSmoothly()
                }

            VStack(spacing: 0) {
                // Top Floating Action Cluster
                HStack(spacing: 10) {
                    // Left: Official Brand + Model & Resolution
                    HStack(spacing: 8) {
                        PicavinciPrismMarkView(theme: theme, size: 18)
                        Text(item.modelDisplayName)
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(theme.inkPrimary)
                        Text("·  \(item.width)×\(item.height)")
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(theme.inkSecondary)
                        if zoomScale > 1.03 {
                            Text("\(Int((zoomScale * 100).rounded()))%")
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .foregroundStyle(theme.inkPrimary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(theme.hoverFillStrong, in: Capsule())
                        }
                    }
                    .padding(.horizontal, 12)
                    .frame(height: 34)
                    .picavinciGlass(in: Capsule(), theme: theme)

                    Spacer()

                    // Right: Direct Action Orbs
                    HStack(spacing: 8) {
                        if canCompareBeforeAfter {
                            Button {
                                PicavinciHaptics.alignment()
                                withAnimation(DS.Motion.quickSpring) {
                                    isSplitComparing.toggle()
                                    if isSplitComparing {
                                        zoomScale = 1.0
                                        panOffset = .zero
                                        splitFraction = 0.5
                                    }
                                }
                            } label: {
                                HStack(spacing: 5) {
                                    PicavinciIcon(symbol: .splitCompare, size: 13.5, strokeWidth: 1.75)
                                    Text(isSplitComparing ? store.L("退出对比", "Exit Compare") : store.L("前后对比", "Compare"))
                                        .font(.system(size: 12, weight: .semibold))
                                }
                                .foregroundStyle(isSplitComparing ? theme.accentForeground : theme.inkPrimary)
                                .padding(.horizontal, 12)
                                .frame(height: 32)
                                .background {
                                    if isSplitComparing {
                                        Capsule().fill(theme.accent)
                                    } else {
                                        PicavinciGlassBackground(shape: Capsule(), theme: theme, interactive: true)
                                    }
                                }
                            }
                            .buttonStyle(TactilePressButtonStyle())
                            .pointingHandCursor()
                        }

                        if !item.isVideo {
                            Button {
                                store.enterEditMode(with: item)
                            } label: {
                                HStack(spacing: 5) {
                                    PicavinciIcon(symbol: .retouch, size: 13, strokeWidth: 1.7)
                                    Text(store.L("局部精修", "Retouch"))
                                        .font(.system(size: 12, weight: .semibold))
                                }
                                .foregroundStyle(theme.inkPrimary)
                                .padding(.horizontal, 12)
                                .frame(height: 32)
                                .picavinciGlass(in: Capsule(), theme: theme, interactive: true)
                            }
                            .buttonStyle(TactilePressButtonStyle())
                            .pointingHandCursor()
                        }

                        PicavinciGlassOrbButton(
                            symbol: "arrow.uturn.backward",
                            tooltip: store.L("复用提示词与参数", "Reuse in Studio"),
                            theme: theme,
                            size: 32
                        ) {
                            store.reuseInStudio(item)
                        }

                        PicavinciGlassOrbButton(
                            symbol: "square.and.arrow.down",
                            tooltip: store.L("导出文件", "Save Artwork"),
                            theme: theme,
                            size: 32
                        ) {
                            store.saveArtwork(item)
                        }

                        PicavinciGlassOrbButton(
                            symbol: "trash",
                            tooltip: store.L("移至废纸篓", "Move to Trash"),
                            theme: theme,
                            size: 32
                        ) {
                            store.deleteGalleryItem(item)
                        }

                        PicavinciGlassOrbButton(
                            symbol: "xmark",
                            tooltip: "",
                            theme: theme,
                            size: 32
                        ) {
                            dismissSmoothly()
                        }
                    }
                }
                .padding(.horizontal, 24)
                .padding(.top, 52)
                .padding(.bottom, 14)
                .opacity(show ? 1.0 : 0.0)
                .offset(y: show ? 0 : -8)

                // Middle Stage with Outside Gutter Navigation Chevrons
                HStack(spacing: 20) {
                    if canNavigate {
                        PicavinciGlassOrbButton(
                            symbol: "chevron.left",
                            tooltip: "",
                            theme: theme,
                            size: 42
                        ) {
                            stepDirection = -1
                            zoomScale = 1.0
                            panOffset = .zero
                            withAnimation(.spring(response: 0.30, dampingFraction: 0.86)) {
                                store.stepLightbox(delta: -1)
                            }
                        }
                        .opacity(show ? 1.0 : 0.0)
                    } else {
                        Color.clear.frame(width: 42)
                    }

                    // Centered Artwork / Cinema Video Frame with Silky Scale & Directional Glide
                    GeometryReader { geo in
                        let ar = CGFloat(max(item.aspectRatio, 0.3))
                        let fitted = fittedLightboxSize(aspectRatio: ar, maxWidth: geo.size.width, maxHeight: geo.size.height)

                        ZStack {
                            if item.isVideo {
                                AtelierVideoPlayerView(
                                    videoURL: store.videoFileURL(for: item),
                                    posterImage: store.loadImage(for: item),
                                    durationSeconds: item.durationSeconds ?? 3.0,
                                    hasAudio: item.hasAudio ?? true,
                                    width: fitted.width,
                                    height: fitted.height,
                                    theme: theme
                                )
                                .shadow(color: .black.opacity(isDark ? 0.55 : 0.16), radius: 34, y: 16)
                                .id(item.id)
                            } else if isSplitComparing, let afterImg = displayedImage, let beforeImg = displayedBeforeImage {
                                SplitCurtainCompareView(
                                    beforeImage: beforeImg,
                                    afterImage: afterImg,
                                    displayWidth: fitted.width,
                                    displayHeight: fitted.height,
                                    splitFraction: $splitFraction,
                                    language: store.language,
                                    theme: theme
                                )
                                .id("\(item.id)-compare")
                                .transition(.opacity)
                            } else if let img = displayedImage {
                                Image(nsImage: img)
                                    .resizable()
                                    .interpolation(.high)
                                    .aspectRatio(contentMode: .fit)
                                    .frame(width: fitted.width, height: fitted.height)
                                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                                            .strokeBorder(theme.hairlineStrong, lineWidth: 0.75)
                                    )
                                    .shadow(color: .black.opacity(isDark ? 0.56 : 0.16), radius: 36, y: 16)
                                    .scaleEffect(effectiveZoom)
                                    .offset(
                                        x: panOffset.width + gesturePanOffset.width,
                                        y: panOffset.height + gesturePanOffset.height
                                    )
                                    .modifier(
                                        DirectManipulationCanvasModifier(
                                            zoomScale: $zoomScale,
                                            gestureZoomFactor: $gestureZoomFactor,
                                            panOffset: $panOffset,
                                            gesturePanOffset: $gesturePanOffset,
                                            isSnapshot: isSnapshotRendering
                                        )
                                    )
                                    .modifier(SnapshotSafeDraggableFileModifier(url: item.localMediaURL(repoRoot: store.repoRoot)))
                                    .id(item.id)
                                    .transition(
                                        .asymmetric(
                                            insertion: .opacity.combined(with: .offset(x: stepDirection * 24)).combined(with: .scale(scale: 0.97)),
                                            removal: .opacity.combined(with: .offset(x: -stepDirection * 24))
                                        )
                                    )
                            }
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .scaleEffect(show ? 1.0 : 0.90)
                        .opacity(show ? 1.0 : 0.0)
                    }

                    if canNavigate {
                        PicavinciGlassOrbButton(
                            symbol: "chevron.right",
                            tooltip: "",
                            theme: theme,
                            size: 42
                        ) {
                            stepDirection = 1
                            zoomScale = 1.0
                            panOffset = .zero
                            withAnimation(.spring(response: 0.30, dampingFraction: 0.86)) {
                                store.stepLightbox(delta: 1)
                            }
                        }
                        .opacity(show ? 1.0 : 0.0)
                    } else {
                        Color.clear.frame(width: 42)
                    }
                }
                .padding(.horizontal, 24)
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                // Bottom Clean Caption & Counter
                VStack(spacing: 6) {
                    Text(item.humanReadableTitle(in: store.language))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.inkPrimary)
                        .lineLimit(2)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 740)

                    HStack(spacing: 12) {
                        Text("\(currentIndex + 1) / \(max(1, filteredItems.count))")
                            .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(theme.inkPrimary)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 3)
                            .background(theme.hoverFillStrong, in: Capsule())

                        Text("Seed #\(item.seed)")
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(theme.inkSecondary)

                        if item.telemetry.totalSeconds > 0 {
                            Text(String(format: "%.2fs", item.telemetry.totalSeconds))
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(theme.inkSecondary)
                        }

                        if item.telemetry.peakMemoryGB > 0 {
                            Text(String(format: "%.2f GB RAM", item.telemetry.peakMemoryGB))
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(theme.inkSecondary)
                        }
                    }
                }
                .padding(.horizontal, 32)
                .padding(.top, 14)
                .padding(.bottom, 22)
                .opacity(show ? 1.0 : 0.0)
                .offset(y: show ? 0 : 10)
            }
        }
        .ignoresSafeArea(.container, edges: .top)
        .onAppear {
            hydrateFullResolution(for: item)
            if !isSnapshotRendering {
                withAnimation(.spring(response: 0.32, dampingFraction: 0.85)) {
                    isPresented = true
                }
            }
        }
        .onChange(of: item.id) { _, _ in
            zoomScale = 1.0
            panOffset = .zero
            isSplitComparing = false
            splitFraction = 0.5
            hydrateFullResolution(for: item)
        }
    }

    private func fittedLightboxSize(aspectRatio: CGFloat, maxWidth: CGFloat, maxHeight: CGFloat) -> CGSize {
        let safeW = max(240, maxWidth)
        let safeH = max(200, maxHeight)
        if safeW / safeH > aspectRatio {
            return CGSize(width: safeH * aspectRatio, height: safeH)
        } else {
            return CGSize(width: safeW, height: safeW / aspectRatio)
        }
    }
}
