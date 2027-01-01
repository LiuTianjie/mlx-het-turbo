import AppKit
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

struct DesignText: Codable, Identifiable, Equatable {
    var id = UUID()
    var text: String
    var x: CGFloat = 0.08
    var y: CGFloat = 0.09
    var size: CGFloat = 0.09
    var color: UInt32 = 0xffffff
    var bold = true
    var serif = false
}

struct DesignFrame: Codable, Identifiable, Equatable {
    var id = UUID()
    var asset: UUID?
    var title: String
    var prompt = ""
    var width: Int
    var height: Int
    var origin = CGPoint.zero
    var extent: CGFloat = 340
    var layers: [DesignText] = []
    var groupID: UUID?
    var sourceID: UUID?
    var batchID: UUID?
    var batchIndex: Int?

    // Optional backing values keep the original, untransformed document format readable.
    private var degrees: CGFloat?
    private var normalizedCrop: CGRect?
    private var stretchedAspect: CGFloat?
    private var hidden: Bool?
    private var locked: Bool?

    var isHidden: Bool {
        get { hidden ?? false }
        set { hidden = newValue ? true : nil }
    }

    var isLocked: Bool {
        get { locked ?? false }
        set { locked = newValue ? true : nil }
    }

    var rotation: CGFloat {
        get { degrees ?? 0 }
        set {
            guard newValue.isFinite else { return }
            let value = newValue.truncatingRemainder(dividingBy: 360)
            degrees = value == 0 ? nil : value
        }
    }

    static let unitCrop = CGRect(x: 0, y: 0, width: 1, height: 1)
    var crop: CGRect {
        get { normalizedCrop ?? Self.unitCrop }
        set {
            let clamped = newValue.intersection(Self.unitCrop)
            guard !clamped.isEmpty else { return }
            normalizedCrop = clamped == Self.unitCrop ? nil : clamped
            stretchedAspect = nil
        }
    }

    private var naturalAspect: CGFloat { CGFloat(width) * crop.width / (CGFloat(height) * crop.height) }
    var aspect: CGFloat {
        get { stretchedAspect ?? naturalAspect }
        set {
            guard newValue.isFinite, newValue > 0 else { return }
            stretchedAspect = newValue == naturalAspect ? nil : newValue
        }
    }

    var rect: CGRect {
        let ratio = aspect
        return CGRect(x: origin.x, y: origin.y, width: extent * min(1, ratio), height: extent / max(1, ratio))
    }

    var bounds: CGRect {
        let box = rect
        guard rotation != 0 else { return box }
        let radians = rotation * .pi / 180
        let c = abs(cos(radians)), s = abs(sin(radians))
        let w = c * box.width + s * box.height, h = s * box.width + c * box.height
        return CGRect(x: box.midX - w / 2, y: box.midY - h / 2, width: w, height: h)
    }

    var exportSize: CGSize {
        let pixels = max(1, max(CGFloat(width) * crop.width, CGFloat(height) * crop.height).rounded())
        let ratio = aspect
        return CGSize(width: max(1, (pixels * min(1, ratio)).rounded()),
                      height: max(1, (pixels / max(1, ratio)).rounded()))
    }

    init(asset: UUID? = nil, title: String, prompt: String = "", width: Int, height: Int,
         origin: CGPoint = .zero, extent: CGFloat = 340, layers: [DesignText] = []) {
        self.asset = asset
        self.title = title
        self.prompt = prompt
        self.width = width
        self.height = height
        self.origin = origin
        self.extent = extent
        self.layers = layers
    }
}

struct DesignProject: Codable, Identifiable {
    var id = UUID()
    var name = ""
    var frames: [DesignFrame] = []
    var versions: [CanvasVersion]?
}

enum LayerOrder { case front, forward, backward, back }
enum BoardAlignment { case left, centerX, right, top, centerY, bottom, distributeX, distributeY }

@MainActor
final class DesignBoard: ObservableObject {
    private let directory: URL
    private let previews = NSCache<NSString, NSImage>()
    private(set) var previewRevision = 0
    private var pendingPreviews: Set<String> = []
    private(set) var missingAssets: Set<UUID> = []
    private var retiredAssets: Set<UUID> = []
    private var saveTask: Task<Void, Never>?
    private var libraryDirty = false
    var viewport = CGSize(width: 800, height: 600)
    // Background results must never replace the active drag's selection or camera.
    var isInteracting = false
    @Published private(set) var importing = 0
    @Published private(set) var projects: [DesignProject] = [DesignProject()]
    @Published var hand = false
    @Published var additional: Set<UUID> = []
    var selectionIDs: Set<UUID> { additional.union([selection].compactMap { $0 }) }
    @Published var selection: UUID?
    @Published var layerID: UUID?
    @Published var error: String?
    @Published var progress: String?
    @Published var fitRevision = 0
    @Published var draft = ""
    @Published var editingImage = false
    @Published var modelID = ""
    @Published var ratio = StudioAspectRatio.square
    @Published var explore = false

    private struct Snapshot {
        var frames: [DesignFrame]
        var selection: UUID?
        var additional: Set<UUID>
        var layerID: UUID?
        var refit: Bool
    }
    private func snapshot(refit: Bool) -> Snapshot {
        Snapshot(frames: frames, selection: selection, additional: additional, layerID: layerID, refit: refit)
    }
    private var undoStack: [Snapshot] = []
    private var redoStack: [Snapshot] = []
    private var lastEdit: String?
    private var lastEditTime = Date.distantPast
    private var manifest: URL { directory.appendingPathComponent("projects.json") }
    var project: DesignProject { projects[0] }
    var frames: [DesignFrame] { project.frames }
    var selected: DesignFrame? { frames.first { $0.id == selection } }
    var selectedLayer: DesignText? { selected?.layers.first { $0.id == layerID } }
    var canUndo: Bool { !undoStack.isEmpty }
    var canRedo: Bool { !redoStack.isEmpty }

    init(directory: URL = URL.applicationSupportDirectory.appending(path: "Picavinci/Canvas")) {
        self.directory = directory
        previews.totalCostLimit = 96 * 1024 * 1024
        guard FileManager.default.fileExists(atPath: manifest.path) else { return }
        do {
            let saved = try JSONDecoder().decode([DesignProject].self, from: Data(contentsOf: manifest))
            guard !saved.isEmpty, saved.allSatisfy({ project in
                ([project.frames] + (project.versions ?? []).map(\.frames)).allSatisfy { list in
                    Set(list.map(\.id)).count == list.count && list.allSatisfy {
                        $0.width > 0 && $0.height > 0 && $0.extent > 0 &&
                        $0.aspect > 0 && $0.aspect.isFinite && !$0.crop.isEmpty
                    }
                }
            }) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            projects = saved
            selection = frames.last(where: { !$0.isHidden && !$0.isLocked })?.id
        } catch {
            // Never replace a library we couldn't read.
            self.error = error.localizedDescription
            readOnly = true
        }
    }

    private(set) var readOnly = false

    func finishSession() {
        guard libraryDirty || !retiredAssets.isEmpty else { return }
        undoStack.removeAll()
        redoStack.removeAll()
        save()
    }

    private func save(deferred: Bool = false) {
        saveTask?.cancel()
        libraryDirty = true
        if deferred {
            saveTask = Task { [weak self] in
                do { try await Task.sleep(for: .milliseconds(240)) } catch { return }
                self?.save()
            }
            return
        }
        guard !readOnly else { return }
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try JSONEncoder().encode(projects).write(to: manifest, options: .atomic)
            libraryDirty = false
            error = nil
            if !retiredAssets.isEmpty {
                // Only reclaim our own copies once neither history stack can restore them.
                let saved = projects.flatMap { [$0.frames] + ($0.versions ?? []).map(\.frames) }
                let history = undoStack.map(\.frames) + redoStack.map(\.frames)
                let referenced = Set((saved + history).flatMap { $0.compactMap(\.asset) })
                for id in retiredAssets.subtracting(referenced) {
                    try? FileManager.default.removeItem(at: assetURL(id))
                    retiredAssets.remove(id)
                }
            }
        } catch {
            self.error = error.localizedDescription
        }
    }

    func rename(_ name: String) {
        projects[0].name = name
        save(deferred: true)
    }

    func setVersions(_ versions: [CanvasVersion]) {
        guard !readOnly else { return }
        let old = Set((project.versions ?? []).flatMap { $0.frames.compactMap(\.asset) })
        retiredAssets.formUnion(old.subtracting(versions.flatMap { $0.frames.compactMap(\.asset) }))
        projects[0].versions = versions
        save()
    }

    func restoreFrames(_ frames: [DesignFrame]) {
        guard !readOnly, progress == nil, importing == 0 else { return }
        commit(frames, refit: true)
        select(frames.last(where: { !$0.isHidden && !$0.isLocked })?.id)
        editingImage = false
    }

    func open(_ id: UUID? = nil) {
        guard !readOnly, progress == nil, importing == 0, id != project.id else { return }
        let target = id.flatMap { id in projects.firstIndex { $0.id == id } }
        var reordered = projects
        let next = target.map { reordered.remove(at: $0) } ?? DesignProject()
        reordered.insert(next, at: 0)
        projects = reordered
        undoStack.removeAll()
        redoStack.removeAll()
        lastEdit = nil
        draft = ""
        select(frames.last(where: { !$0.isHidden && !$0.isLocked })?.id)
        editingImage = false
        fitRevision += 1
        save()
    }

    func select(_ id: UUID?, layer: UUID? = nil) {
        if selection != id || layerID != layer || !additional.isEmpty { lastEdit = nil }
        if selection != id || layer != nil { editingImage = false }
        additional = []
        selection = id
        layerID = layer
    }

    private func commit(_ next: [DesignFrame], group: String? = nil, refit: Bool = false) {
        guard !readOnly, next != frames else { return }
        if group == nil || lastEdit != group || Date().timeIntervalSince(lastEditTime) > 0.7 {
            undoStack.append(snapshot(refit: refit))
            if undoStack.count > 60 { undoStack.removeFirst() }
        }
        lastEditTime = Date()
        lastEdit = group
        redoStack.removeAll()
        retiredAssets.formUnion(Set(frames.compactMap(\.asset)).subtracting(next.compactMap(\.asset)))
        projects[0].frames = next
        if refit { fitRevision += 1 }
        save(deferred: group != nil)
    }

    func undo(redo: Bool = false) {
        guard !readOnly, let target = redo ? redoStack.popLast() : undoStack.popLast() else { return }
        let current = snapshot(refit: target.refit)
        if redo { undoStack.append(current) } else { redoStack.append(current) }
        retiredAssets.formUnion(Set(frames.compactMap(\.asset)).subtracting(target.frames.compactMap(\.asset)))
        projects[0].frames = target.frames
        lastEdit = nil
        editingImage = false
        selection = target.selection
        additional = target.additional
        layerID = target.layerID
        if target.refit { fitRevision += 1 }
        save()
    }

    func change(_ id: UUID, group: String? = nil, _ update: (inout DesignFrame) -> Void) {
        var result = frames
        guard let i = result.firstIndex(where: { $0.id == id }), !result[i].isLocked, !result[i].isHidden else { return }
        update(&result[i])
        commit(result, group: group)
    }

    func editText(_ id: UUID, group: String? = nil, _ update: (inout DesignText) -> Void) {
        guard let selection else { return }
        change(selection, group: group.map { id.uuidString + $0 }) { frame in
            guard let i = frame.layers.firstIndex(where: { $0.id == id }) else { return }
            update(&frame.layers[i])
        }
    }

    private func initialInk(_ layer: DesignText, on frame: DesignFrame) -> UInt32 {
        guard let asset = frame.asset else { return 0x191c21 }
        guard let image = preview(asset),
              let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return 0xffffff }
        let w = CGFloat(cg.width), h = CGFloat(cg.height)
        let crop = frame.crop
        let area = CGRect(x: w * (crop.minX + crop.width * layer.x), y: h * (crop.minY + crop.height * layer.y),
                          width: w * crop.width * 0.42, height: h * crop.height * frame.aspect * layer.size)
        guard let region = cg.cropping(to: area.integral),
              let sample = CGContext(data: nil, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
              let data = sample.data?.assumingMemoryBound(to: UInt8.self) else { return 0xffffff }
        sample.interpolationQuality = .high
        sample.draw(region, in: CGRect(x: 0, y: 0, width: 1, height: 1))
        let luma = 0.213 * Double(data[0]) + 0.715 * Double(data[1]) + 0.072 * Double(data[2])
        return luma > 145 ? 0x191c21 : 0xffffff
    }

    func addText(_ text: String) {
        guard let frame = selected, !frame.isLocked, !frame.isHidden else { return }
        var layer = DesignText(text: text)
        layer.y = 0.09 + CGFloat(frame.layers.count % 5) * 0.15
        layer.color = initialInk(layer, on: frame)
        change(frame.id) { $0.layers.append(layer) }
        layerID = layer.id
    }

    private var editableIDs: Set<UUID> {
        let ids = selectionIDs
        return Set(frames.filter { ids.contains($0.id) && !$0.isLocked && !$0.isHidden }.map(\.id))
    }

    var selectionBlockCount: Int {
        let ids = selectionIDs
        return Set(frames.compactMap { frame -> UUID? in
            guard ids.contains(frame.id), !frame.isLocked, !frame.isHidden else { return nil }
            return frame.groupID ?? frame.id
        }).count
    }

    func remove() {
        guard selection != nil else { return }
        if let layerID, let selection {
            change(selection) { $0.layers.removeAll { $0.id == layerID } }
            self.layerID = nil
        } else {
            let ids = editableIDs
            guard !ids.isEmpty else { return }
            var next = frames.filter { !ids.contains($0.id) }
            dissolveSingletons(&next)
            commit(next)
            select(nil)
        }
    }

    func selectMany(_ ids: Set<UUID>) {
        editingImage = false
        let members = frames.filter { ids.contains($0.id) }.map(\.id)
        select(members.last)
        additional = Set(members.dropLast())
    }

    func idsInGroup(_ id: UUID) -> Set<UUID> {
        expandedSelection([id])
    }

    func expandedSelection(_ ids: Set<UUID>) -> Set<UUID> {
        var groups = Set<UUID>()
        var result = Set<UUID>()
        for frame in frames where ids.contains(frame.id) && !frame.isLocked && !frame.isHidden {
            result.insert(frame.id)
            if let group = frame.groupID { groups.insert(group) }
        }
        if !groups.isEmpty {
            for frame in frames where !frame.isLocked && !frame.isHidden {
                if let group = frame.groupID, groups.contains(group) { result.insert(frame.id) }
            }
        }
        return result
    }

    private func dissolveSingletons(_ list: inout [DesignFrame]) {
        let counts = list.reduce(into: [UUID: Int]()) { counts, frame in
            if let group = frame.groupID { counts[group, default: 0] += 1 }
        }
        for i in list.indices {
            if let group = list[i].groupID, counts[group] == 1 { list[i].groupID = nil }
        }
    }

    func groupSelection() {
        let ids = editableIDs
        guard ids.count > 1 else { return }
        let group = UUID()
        var next = frames
        for i in next.indices where ids.contains(next[i].id) { next[i].groupID = group }
        dissolveSingletons(&next)
        commit(next)
        selectMany(ids)
    }

    func ungroupSelection() {
        let ids = editableIDs
        let groups = Set(frames.filter { ids.contains($0.id) }.compactMap(\.groupID))
        var next = frames
        for i in next.indices {
            if let group = next[i].groupID, groups.contains(group) { next[i].groupID = nil }
        }
        commit(next)
    }

    func setLocked(_ locked: Bool, ids: Set<UUID>) {
        var next = frames
        for i in next.indices where ids.contains(next[i].id) { next[i].isLocked = locked }
        commit(next)
        if locked, !selectionIDs.isDisjoint(with: ids) { selectMany(selectionIDs.subtracting(ids)) }
    }

    func setHidden(_ hidden: Bool, ids: Set<UUID>) {
        var next = frames
        for i in next.indices where ids.contains(next[i].id) { next[i].isHidden = hidden }
        commit(next)
        if hidden, !selectionIDs.isDisjoint(with: ids) { selectMany(selectionIDs.subtracting(ids)) }
    }

    func reorder(_ order: LayerOrder) {
        let ids = editableIDs
        guard !ids.isEmpty, frames.count > 1 else { return }
        var next = frames
        switch order {
        case .front, .back:
            let moving = frames.filter { ids.contains($0.id) }
            let rest = frames.filter { !ids.contains($0.id) }
            next = order == .front ? rest + moving : moving + rest
        case .forward:
            for i in next.indices.dropLast().reversed()
                where ids.contains(next[i].id) && !ids.contains(next[i + 1].id) {
                next.swapAt(i, i + 1)
            }
        case .backward:
            for i in next.indices.dropFirst()
                where ids.contains(next[i].id) && !ids.contains(next[i - 1].id) {
                next.swapAt(i, i - 1)
            }
        }
        commit(next)
    }

    func place(_ id: UUID, relativeTo target: UUID, above: Bool) {
        var next = frames
        guard id != target, let i = next.firstIndex(where: { $0.id == id }), !next[i].isLocked else { return }
        let frame = next.remove(at: i)
        guard let other = next.firstIndex(where: { $0.id == target }) else { return }
        next.insert(frame, at: other + (above ? 1 : 0))
        commit(next)
    }

    func move(_ ids: Set<UUID>, by delta: CGSize, group: String? = nil) {
        var next = frames
        for i in next.indices where ids.contains(next[i].id) && !next[i].isHidden && !next[i].isLocked {
            next[i].origin.x += delta.width
            next[i].origin.y += delta.height
        }
        commit(next, group: group)
    }

    func transformSelection(_ updates: [UUID: DesignFrame]) {
        let ids = editableIDs
        var next = frames
        for i in next.indices where ids.contains(next[i].id) {
            guard let value = updates[next[i].id] else { continue }
            next[i].origin = value.origin
            next[i].extent = value.extent
            next[i].aspect = value.aspect
            next[i].rotation = value.rotation
        }
        commit(next)
    }

    // Alignment operates on the rotated envelope of each selected group. Its members
    // keep their relative positions even when a different group is much larger.
    private struct Block {
        var indices: [Int]
        var rect: CGRect

        func translate(_ list: inout [DesignFrame], dx: CGFloat, dy: CGFloat) {
            for i in indices {
                list[i].origin.x += dx
                list[i].origin.y += dy
            }
        }
    }

    private func blocks(in ids: Set<UUID>) -> [Block] {
        var result = [Block]()
        var positions = [UUID: Int]()
        let list = frames
        for i in list.indices where ids.contains(list[i].id) {
            let frame = list[i]
            if let group = frame.groupID, let index = positions[group] {
                result[index].indices.append(i)
                result[index].rect = result[index].rect.union(frame.bounds)
            } else {
                if let group = frame.groupID { positions[group] = result.count }
                result.append(Block(indices: [i], rect: frame.bounds))
            }
        }
        return result
    }

    func align(_ alignment: BoardAlignment) {
        var units = blocks(in: editableIDs)
        guard units.count > 1 else { return }
        let envelope = units.reduce(CGRect.null) { $0.union($1.rect) }
        var next = frames
        if alignment == .distributeX || alignment == .distributeY {
            guard units.count > 2 else { return }
            let x = alignment == .distributeX
            units.sort { x ? $0.rect.midX < $1.rect.midX : $0.rect.midY < $1.rect.midY }
            let span = x ? envelope.width : envelope.height
            let occupied = units.reduce(CGFloat.zero) { $0 + (x ? $1.rect.width : $1.rect.height) }
            // Stacked objects have no usable spread. Open a gutter instead
            // of pushing the smaller items into the interior of larger ones.
            let spacing = span < occupied ? (x ? CGFloat(34) : CGFloat(56)) : (span - occupied) / CGFloat(units.count - 1)
            var cursor = x ? envelope.minX : envelope.minY
            for unit in units {
                unit.translate(&next, dx: x ? cursor - unit.rect.minX : 0, dy: x ? 0 : cursor - unit.rect.minY)
                cursor += (x ? unit.rect.width : unit.rect.height) + spacing
            }
        } else {
            for unit in units {
                var dx: CGFloat = 0, dy: CGFloat = 0
                switch alignment {
                case .left: dx = envelope.minX - unit.rect.minX
                case .centerX: dx = envelope.midX - unit.rect.midX
                case .right: dx = envelope.maxX - unit.rect.maxX
                case .top: dy = envelope.minY - unit.rect.minY
                case .centerY: dy = envelope.midY - unit.rect.midY
                case .bottom: dy = envelope.maxY - unit.rect.maxY
                case .distributeX, .distributeY: break
                }
                unit.translate(&next, dx: dx, dy: dy)
            }
        }
        commit(next)
    }

    // A source and its revisions form a horizontal reading path. Alternate
    // revisions branch below it. A batch follows generation order when no
    // source exists. Edges reference stable IDs, independent of canvas z-order.
    private func revisionFamilies(_ units: [Block], frames list: inout [DesignFrame]) -> [Block] {
        var owners = [UUID: Int]()
        for (index, unit) in units.enumerated() {
            for i in unit.indices { owners[list[i].id] = index }
        }
        var batches = [UUID: [(order: Int, unit: Int)]]()
        var children = [Int: [Int]]()
        var attached = Set<Int>()
        for (index, unit) in units.enumerated() {
            var parent: Int?
            for i in unit.indices {
                let frame = list[i]
                if let source = frame.sourceID, let origin = owners[source], origin != index {
                    parent = origin
                } else if let batch = frame.batchID {
                    batches[batch, default: []].append((frame.batchIndex ?? index, index))
                }
            }
            if let parent {
                children[parent, default: []].append(index)
                attached.insert(index)
            }
        }
        for batch in batches.values {
            var previous: Int?
            var seen = Set<Int>()
            for item in batch.sorted(by: { $0.order < $1.order }) where seen.insert(item.unit).inserted {
                if let previous, attached.insert(item.unit).inserted {
                    children[previous, default: []].insert(item.unit, at: 0)
                }
                previous = item.unit
            }
        }
        var visited = Set<Int>()
        var result = [Block]()
        // Grouping can fold branches into cycles. Give each node one location.
        let roots = units.indices.filter { !attached.contains($0) }
        for root in roots + Array(units.indices) where !visited.contains(root) {
            var stack: [(Int, CGFloat, Bool)] = [(root, 0, false)]
            var bounds = CGRect.null, y: CGFloat = 0
            var indices = [Int]()
            while let (node, x, branch) = stack.popLast() {
                guard visited.insert(node).inserted else { continue }
                let unit = units[node]
                if branch { y = bounds.maxY + 56 }
                unit.translate(&list, dx: x - unit.rect.minX, dy: y - unit.rect.minY)
                indices.append(contentsOf: unit.indices)
                let placed = CGRect(origin: CGPoint(x: x, y: y), size: unit.rect.size)
                bounds = bounds.union(placed)
                for (n, child) in (children[node] ?? []).enumerated().reversed() {
                    stack.append((child, placed.maxX + 34, n > 0))
                }
            }
            result.append(Block(indices: indices, rect: bounds))
        }
        return result
    }

    func arrange(in viewport: CGSize) {
        let all = blocks(in: Set(frames.map(\.id)))
        let original = frames
        var movable = [Block](), obstacles = [CGRect]()
        for unit in all {
            if unit.indices.contains(where: { original[$0].isLocked || original[$0].isHidden }) {
                obstacles.append(unit.rect)
            } else { movable.append(unit) }
        }
        guard !movable.isEmpty else { return }
        var layout = original
        let families = revisionFamilies(movable, frames: &layout)
        let start = movable.reduce(CGRect.null) { $0.union($1.rect) }.origin
        let fixed = obstacles.reduce(CGRect.null) { $0.union($1) }
        let padding = obstacles.map { $0.insetBy(dx: -33, dy: -55) }.sorted { $0.maxX < $1.maxX }
        var bestScale: CGFloat = -1, placements = [CGPoint]()
        let total = families.count
        let maxColumns = min(total, max(6, Int(sqrt(Double(total))) * 3))
        for cols in 1...maxColumns {
            var points = [CGPoint]()
            var x = start.x, y = start.y, rowHeight: CGFloat = 0, bounds = fixed
            for (i, family) in families.enumerated() {
                if i > 0 && i.isMultiple(of: cols) {
                    y += rowHeight + 60
                    rowHeight = 0
                    x = start.x
                }
                var candidate = CGRect(origin: CGPoint(x: x, y: y), size: family.rect.size)
                for obstacle in padding where obstacle.intersects(candidate) {
                    candidate.origin.x = obstacle.maxX + 1
                }
                points.append(candidate.origin)
                bounds = bounds.union(candidate)
                rowHeight = max(rowHeight, candidate.height)
                x = candidate.maxX + 48
            }
            let scale = min(max(1, viewport.width) / bounds.width, max(1, viewport.height) / bounds.height)
            if scale > bestScale { bestScale = scale; placements = points }
        }
        for (family, point) in zip(families, placements) {
            family.translate(&layout, dx: point.x, dy: point.y)
        }
        if layout == original { fitRevision += 1 }
        else { commit(layout, refit: true) }
    }

    // Choose a free slot without relaying out any existing content. Revisions
    // prefer the next column; unrelated imports optimize the resulting fit.
    private func vacantOrigin(for size: CGSize, by anchor: CGRect, related: Bool) -> CGPoint {
        let boxes = frames.map(\.bounds)
        let envelope = boxes.reduce(CGRect.null) { $0.union($1) }
        let points = [
            CGPoint(x: anchor.maxX + 34, y: anchor.minY),
            CGPoint(x: anchor.minX, y: anchor.maxY + 56),
            CGPoint(x: envelope.minX, y: envelope.maxY + 56),
            CGPoint(x: envelope.maxX + 34, y: envelope.minY)
        ]
        if related {
            var branch = CGRect(origin: points[0], size: size)
            let occupied = boxes.map { $0.insetBy(dx: -30, dy: -52) }.sorted { $0.maxY < $1.maxY }
            for box in occupied where box.intersects(branch) { branch.origin.y = box.maxY + 4 }
            return branch.origin
        }
        var best = points[2], bestScale: CGFloat = -1
        for point in points {
            let candidate = CGRect(origin: point, size: size)
            guard !boxes.contains(where: { $0.insetBy(dx: -30, dy: -52).intersects(candidate) }) else { continue }
            let union = envelope.union(candidate)
            let score = min(max(1, viewport.width) / union.width, max(1, viewport.height) / union.height)
            if score > bestScale { bestScale = score; best = point }
        }
        return best
    }

    func duplicate(by delta: CGSize? = nil) {
        let ids = editableIDs
        var copies = frames.filter { ids.contains($0.id) }
        guard !copies.isEmpty else { return }
        let bounds = copies.reduce(CGRect.null) { $0.union($1.bounds) }
        let shift: CGSize
        if let delta { shift = delta }
        else {
            let point = vacantOrigin(for: bounds.size, by: bounds, related: true)
            shift = CGSize(width: point.x - bounds.minX, height: point.y - bounds.minY)
        }
        var groups = [UUID: UUID]()
        var remap = [UUID: UUID]()
        for frame in copies { remap[frame.id] = UUID() }
        for i in copies.indices {
            let old = copies[i]
            copies[i].id = remap[old.id] ?? UUID()
            copies[i].sourceID = old.sourceID.flatMap { remap[$0] } ?? old.id
            copies[i].batchID = nil
            copies[i].batchIndex = nil
            copies[i].origin.x += shift.width
            copies[i].origin.y += shift.height
            if let group = old.groupID {
                let newID = groups[group] ?? UUID()
                groups[group] = newID
                copies[i].groupID = newID
            }
            copies[i].layers = old.layers.map { layer in
                var copy = layer
                copy.id = UUID()
                return copy
            }
        }
        dissolveSingletons(&copies)
        commit(frames + copies, refit: delta == nil)
        selectMany(Set(copies.map(\.id)))
    }

    func insert(_ frame: DesignFrame, after source: DesignFrame? = nil, at center: CGPoint? = nil) {
        guard !readOnly else { return }
        var item = frame
        if let source { item.sourceID = source.id }
        let sibling = item.batchID.flatMap { batch in
            frames.filter { $0.batchID == batch }.max { ($0.batchIndex ?? 0) < ($1.batchIndex ?? 0) }
        }
        if item.batchID != nil { item.batchIndex = (sibling?.batchIndex ?? -1) + 1 }
        if let center {
            item.origin = CGPoint(x: center.x - item.rect.width / 2, y: center.y - item.rect.height / 2)
        } else {
            let parent = source.flatMap { old in frames.first { $0.id == old.id } }
            if let anchor = parent ?? sibling ?? frames.last {
                let box = item.bounds
                let point = vacantOrigin(for: box.size, by: anchor.bounds, related: sibling != nil || parent != nil)
                item.origin.x += point.x - box.minX
                item.origin.y += point.y - box.minY
            }
        }
        commit(frames + [item], refit: center == nil && !isInteracting)
        if !isInteracting { select(item.id) }
    }

    func assetURL(_ id: UUID) -> URL {
        directory.appendingPathComponent(id.uuidString).appendingPathExtension("png")
    }

    func preview(_ id: UUID, pixels: CGFloat = 160) -> NSImage? {
        let size = pixels <= 160 ? 160 : pixels <= 512 ? 512 : 1280
        let key = id.uuidString + "-\(size)"
        if let hit = previews.object(forKey: key as NSString) { return hit }
        if !missingAssets.contains(id), pendingPreviews.insert(key).inserted {
            let url = assetURL(id)
            Task {
                let cg = await CanvasImageIO.shared.decode(url, size: size)
                pendingPreviews.remove(key)
                if let cg {
                    previews.setObject(NSImage(cgImage: cg, size: .zero), forKey: key as NSString, cost: cg.bytesPerRow * cg.height)
                } else { missingAssets.insert(id) }
                previewRevision &+= 1
                objectWillChange.send()
            }
        }
        for level in [160, 512, 1280] where level != size {
            if let hit = previews.object(forKey: (id.uuidString + "-\(level)") as NSString) { return hit }
        }
        return nil
    }

    func precisePreview(_ id: UUID) -> NSImage? {
        _ = preview(id, pixels: 1280)
        return previews.object(forKey: (id.uuidString + "-1280") as NSString)
    }

    func importImage(_ url: URL, title: String, prompt: String = "", source: DesignFrame? = nil,
                     batchID: UUID? = nil, at center: CGPoint? = nil) async throws {
        guard !readOnly else { throw CocoaError(.fileWriteNoPermission) }
        importing += 1
        defer { importing -= 1 }
        let id = UUID()
        let size = try await CanvasImageIO.shared.copyImage(.file(url), to: assetURL(id))
        var frame = DesignFrame(asset: id, title: title, prompt: prompt, width: size.width, height: size.height)
        frame.batchID = batchID
        if let source {
            frame.layers = source.layers
            frame.crop = source.crop
            frame.aspect = source.aspect
            frame.rotation = source.rotation
            frame.extent = source.extent
        }
        insert(frame, after: source, at: center)
    }

    func pasteImage(_ data: Data, title: String, at center: CGPoint? = nil) async throws {
        guard !readOnly else { throw CocoaError(.fileWriteNoPermission) }
        importing += 1
        defer { importing -= 1 }
        let id = UUID()
        let size = try await CanvasImageIO.shared.copyImage(.data(data), to: assetURL(id))
        insert(DesignFrame(asset: id, title: title, width: size.width, height: size.height), at: center)
    }
}

// Serial ImageIO work bounds peak memory when dropping a whole folder of references.
private actor CanvasImageIO {
    static let shared = CanvasImageIO()

    func decode(_ url: URL, size: Int) -> CGImage? {
        let opts: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                     kCGImageSourceThumbnailMaxPixelSize: size,
                                     kCGImageSourceShouldCacheImmediately: true,
                                     kCGImageSourceCreateThumbnailWithTransform: true]
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
    }

    enum Input: Sendable { case file(URL), data(Data) }

    func copyImage(_ input: Input, to dest: URL) throws -> (width: Int, height: Int) {
        let source: CGImageSource?
        switch input {
        case .file(let url):
            guard url.isFileURL else { throw CocoaError(.fileReadUnsupportedScheme) }
            source = CGImageSourceCreateWithURL(url as CFURL, nil)
        case .data(let data):
            source = CGImageSourceCreateWithData(data as CFData, nil)
        }
        guard let src = source,
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int,
              let h = props[kCGImagePropertyPixelHeight] as? Int,
              w > 0, h > 0, w <= 16384, h <= 16384, w * h <= 48_000_000 else {
            throw CocoaError(.fileReadCorruptFile)
        }
        try FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
        if case .file(let url) = input, CGImageSourceGetType(src) == UTType.png.identifier as CFString,
           (try url.resourceValues(forKeys: [.isSymbolicLinkKey])).isSymbolicLink != true,
           (props[kCGImagePropertyOrientation] as? Int ?? 1) == 1,
           CGImageSourceGetStatus(src) == .statusComplete {
            try FileManager.default.copyItem(at: url, to: dest)
            return (w, h)
        }
        // Normalize orientation and format once. Projects remain usable after a gallery item is deleted.
        let opts: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                     kCGImageSourceThumbnailMaxPixelSize: max(w, h),
                                     kCGImageSourceCreateThumbnailWithTransform: true]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary),
              let writer = CGImageDestinationCreateWithURL(dest as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { throw CocoaError(.fileReadCorruptFile) }
        CGImageDestinationAddImage(writer, cg, nil)
        guard CGImageDestinationFinalize(writer) else {
            try? FileManager.default.removeItem(at: dest)
            throw CocoaError(.fileWriteUnknown)
        }
        return (cg.width, cg.height)
    }
}
