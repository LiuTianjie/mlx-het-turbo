import SwiftUI

// Snapshots reference the same immutable project assets, even after deleting a frame.
struct CanvasVersion: Codable, Identifiable {
    var id = UUID()
    var date = Date()
    let title: String
    let frames: [DesignFrame]
}

struct CanvasVersions: View {
    @ObservedObject var board: DesignBoard
    let theme: InstrumentTheme
    let language: AppLanguage
    @Environment(\.dismiss) private var dismiss
    @State private var title = ""
    @State private var deleting: CanvasVersion?
    private var versions: [CanvasVersion] { board.project.versions ?? [] }
    private func L(_ zh: String, _ en: String) -> String { language.tr(zh, en) }
    private var busy: Bool { board.importing > 0 || board.progress != nil }
    private var placeholder: String { L("版本 \(versions.count + 1)", "Version \(versions.count + 1)") }

    private func save() {
        guard !busy, !board.frames.isEmpty else { return }
        let name = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let item = CanvasVersion(title: name.isEmpty ? placeholder : name, frames: board.frames)
        board.setVersions([item] + versions)
        title = ""
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 13) {
            Text(L("项目版本", "Project versions")).font(.system(size: 14, weight: .semibold))
            HStack(spacing: 8) {
                TextField(placeholder, text: $title)
                    .textFieldStyle(.plain).onSubmit(save)
                    .padding(.horizontal, 12).frame(height: 34)
                    .background(theme.boardField, in: RoundedRectangle(cornerRadius: 10))
                CanvasAction(title: L("保存版本", "Save version"), symbol: "plus", theme: theme,
                             primary: true, height: 34, action: save)
                    .disabled(busy || board.frames.isEmpty)
            }
            if !versions.isEmpty {
                ScrollView {
                    LazyVStack(spacing: 3) {
                        ForEach(versions) { version in
                            HStack(spacing: 9) {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(version.title).lineLimit(1)
                                    Text(version.date.formatted(date: .abbreviated, time: .shortened)
                                         + L(" · \(version.frames.count) 层", " · \(version.frames.count) layers"))
                                        .font(.system(size: 11)).foregroundStyle(theme.boardMuted)
                                }
                                Spacer(minLength: 0)
                                Button {
                                    board.restoreFrames(version.frames)
                                    dismiss()
                                } label: {
                                    Text(L("恢复", "Restore")).padding(.horizontal, 9).frame(height: 28)
                                }.disabled(busy || version.frames == board.frames)
                                Button { deleting = version } label: {
                                    Image(systemName: "trash").frame(width: 26, height: 28)
                                }.help(L("删除版本", "Delete version"))
                            }
                            .padding(.vertical, 8)
                        }
                    }
                }
                .frame(height: min(270, CGFloat(versions.count) * 56))
            }
            Text(L("版本保存在这个项目中。恢复后可按 ⌘Z 撤销。", "Versions stay in this project. Undo a restore with ⌘Z."))
                .font(.system(size: 11.5, weight: .regular)).foregroundStyle(theme.boardMuted)
                .fixedSize(horizontal: false, vertical: true)
        }
        .buttonStyle(CanvasToolStyle(theme: theme))
        .padding(16).frame(width: 344).foregroundStyle(theme.boardInk)
        .alert(L("删除已保存版本？", "Delete saved version?"),
               isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
               presenting: deleting) { item in
            Button(L("删除", "Delete"), role: .destructive) {
                board.setVersions(versions.filter { $0.id != item.id })
            }
            Button(L("取消", "Cancel"), role: .cancel) {}
        } message: { item in
            Text(item.title + L(" 将被永久删除。当前画布不受影响。", " will be permanently deleted. Your current canvas is unaffected."))
        }
    }
}

extension DesignBoard {
    var comparisonPair: [DesignFrame] {
        guard let current = selected, current.asset != nil, !current.isHidden else { return [] }
        if additional.count == 1 {
            return frames.filter { selectionIDs.contains($0.id) && $0.asset != nil && !$0.isHidden }
        }
        guard additional.isEmpty, let source = current.sourceID,
              let parent = frames.first(where: { $0.id == source && $0.asset != nil }) else { return [] }
        return [parent, current]
    }
}

struct CanvasComparison: View {
    @ObservedObject var board: DesignBoard
    let pair: [DesignFrame]
    let theme: InstrumentTheme
    let language: AppLanguage
    @Environment(\.dismiss) private var dismiss
    @State private var position: CGFloat = 0.5
    @State private var split = true
    @State private var previews: [CGImage] = []
    @State private var failed = false
    private func L(_ zh: String, _ en: String) -> String { language.tr(zh, en) }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(L("版本对比", "Compare")).font(.system(size: 15, weight: .semibold))
                Spacer()
                mode(true, "rectangle.split.2x1", L("滑动", "Wipe"))
                mode(false, "rectangle.on.rectangle.angled", L("并排", "Side by side"))
                Spacer()
                CanvasAction(title: L("完成", "Done"), symbol: "checkmark", theme: theme, primary: true) { dismiss() }
                    .keyboardShortcut(.cancelAction)
            }.padding(16)
            ZStack {
                theme.boardDesk
                if previews.count == 2 {
                    if split {
                        GeometryReader { g in
                            let x = position * g.size.width
                            ZStack(alignment: .leading) {
                                picture(1)
                                picture(0).mask(alignment: .leading) { Rectangle().frame(width: x) }
                                Rectangle().fill(.white).frame(width: 2)
                                    .shadow(color: .black.opacity(0.35), radius: 2).offset(x: x - 1)
                                Image(systemName: "arrow.left.and.right").font(.system(size: 14, weight: .semibold))
                                    .frame(width: 36, height: 36).background(theme.boardPaper, in: Circle())
                                    .shadow(color: .black.opacity(0.15), radius: 6, y: 1).offset(x: x - 18)
                            }
                            .contentShape(Rectangle())
                            .gesture(DragGesture(minimumDistance: 0).onChanged {
                                position = min(1, max(0, $0.location.x / max(1, g.size.width)))
                            })
                            .accessibilityElement(children: .ignore)
                            .accessibilityLabel(L("对比位置", "Comparison position"))
                            .accessibilityValue("\(Int(position * 100))%")
                            .accessibilityAdjustableAction { direction in
                                position = min(1, max(0, position + (direction == .increment ? 0.05 : -0.05)))
                            }
                        }.padding(22)
                    } else {
                        HStack(spacing: 12) { picture(0); picture(1) }.padding(16)
                    }
                } else if failed { Text(L("无法读取图片", "Unable to load image")) }
                else { ProgressView().controlSize(.small) }
            }
            HStack(spacing: 12) {
                caption("A", pair[0])
                Spacer()
                caption("B", pair[1])
            }.padding(.horizontal, 20).frame(height: 48)
        }
        .frame(width: 884, height: 556)
        .background(theme.boardPaper).foregroundStyle(theme.boardInk)
        .task(id: board.previewRevision) {
            guard previews.isEmpty else { return }
            for item in pair {
                if let id = item.asset, board.precisePreview(id) == nil {
                    failed = board.missingAssets.contains(id)
                    return
                }
            }
            do {
                previews = try pair.map { item in
                    var visible = item
                    visible.isHidden = false
                    return try FramePainter.render([visible], board: board, maxPixelSize: 1440)
                }
            } catch { failed = true }
        }
    }

    private func picture(_ index: Int) -> some View {
        ZStack {
            theme.boardDesk
            Image(decorative: previews[index], scale: 1).resizable().scaledToFit()
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func caption(_ prefix: String, _ frame: DesignFrame) -> some View {
        HStack(spacing: 8) {
            Text(prefix).font(.system(size: 11, weight: .bold))
                .frame(width: 22, height: 22).background(theme.boardField, in: RoundedRectangle(cornerRadius: 6))
            Text(frame.title).font(.system(size: 12, weight: .medium)).lineLimit(1)
        }
    }

    private func mode(_ wipe: Bool, _ icon: String, _ label: String) -> some View {
        Button { split = wipe } label: {
            Label(label, systemImage: icon).font(.system(size: 12, weight: .medium))
                .padding(.horizontal, 12).frame(height: 30)
                .background(wipe == split ? theme.boardField : .clear, in: RoundedRectangle(cornerRadius: 9))
        }.buttonStyle(CanvasToolStyle(theme: theme))
    }
}
