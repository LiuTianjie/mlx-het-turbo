import AppKit
import AVFoundation
import AVKit
import SwiftUI

// MARK: - Native AppKit AVPlayerView Wrapper (Zero-Chrome Darkroom Cinema Playback)

struct AtelierVideoPlayerView: View {
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering

    let videoURL: URL?
    let posterImage: NSImage?
    let durationSeconds: Double
    let hasAudio: Bool
    let width: CGFloat
    let height: CGFloat
    let theme: InstrumentTheme

    var body: some View {
        ZStack(alignment: .topTrailing) {
            Group {
                if !isSnapshotRendering, let videoURL {
                    NativeAVPlayerContainer(url: videoURL)
                        .frame(width: width, height: height)
                } else if let posterImage {
                    Image(nsImage: posterImage)
                        .resizable()
                        .interpolation(.high)
                        .aspectRatio(contentMode: .fill)
                        .frame(width: width, height: height)
                } else {
                    ZStack {
                        Color(hex: 0x10100F)
                        Image(systemName: "film")
                            .font(.system(size: 32, weight: .light))
                            .foregroundStyle(theme.inkTertiary)
                    }
                    .frame(width: width, height: height)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .strokeBorder(.black.opacity(0.08), lineWidth: 0.5)
            )

            // Subtle top-right cinema metadata badge
            HStack(spacing: 5) {
                Image(systemName: "film.fill")
                    .font(.system(size: 9.5, weight: .semibold))
                if durationSeconds > 0 {
                    Text(String(format: "%.1fs", durationSeconds))
                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                }
                if hasAudio {
                    Text("·")
                        .opacity(0.6)
                    Image(systemName: "waveform")
                        .font(.system(size: 9.5, weight: .semibold))
                    Text("32kHz")
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                }
            }
            .foregroundStyle(.white.opacity(0.95))
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(Color(hex: 0x141413).opacity(0.72))
            .clipShape(Capsule())
            .padding(10)
            .allowsHitTesting(false)
        }
        .padding(6)
        .background(theme.surface)
        .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 13, style: .continuous)
                .strokeBorder(theme.hairline, lineWidth: 0.8)
        )
        .shadow(
            color: .black.opacity(theme.isDark ? 0.42 : 0.085),
            radius: 24,
            y: 9
        )
    }
}

private struct NativeAVPlayerContainer: NSViewRepresentable {
    let url: URL

    final class Coordinator {
        var currentURL: URL?
        var player: AVPlayer?
        var loopObserver: NSObjectProtocol?

        deinit {
            cleanup()
        }

        func cleanup() {
            if let obs = loopObserver {
                NotificationCenter.default.removeObserver(obs)
                loopObserver = nil
            }
            player?.pause()
            player = nil
            currentURL = nil
        }

        @MainActor
        func bind(url: URL, to view: AVPlayerView) {
            if currentURL == url, player != nil {
                return
            }
            cleanup()
            currentURL = url
            let item = AVPlayerItem(url: url)
            let p = AVPlayer(playerItem: item)
            p.actionAtItemEnd = .none
            self.player = p
            view.player = p
            loopObserver = NotificationCenter.default.addObserver(
                forName: .AVPlayerItemDidPlayToEndTime,
                object: item,
                queue: .main
            ) { [weak p] _ in
                p?.seek(to: .zero)
                p?.play()
            }
            p.play()
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .floating
        view.showsFullScreenToggleButton = true
        view.videoGravity = .resizeAspect
        context.coordinator.bind(url: url, to: view)
        return view
    }

    func updateNSView(_ nsView: AVPlayerView, context: Context) {
        context.coordinator.bind(url: url, to: nsView)
    }

    static func dismantleNSView(_ nsView: AVPlayerView, coordinator: Coordinator) {
        nsView.player = nil
        coordinator.cleanup()
    }
}

// MARK: - Synchronous Frame-0 Poster Extractor (Fallback if .poster.jpg missing)

enum VideoPosterExtractor {
    static func extractFirstFrame(from url: URL) -> NSImage? {
        let asset = AVURLAsset(url: url)
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.maximumSize = CGSize(width: 960, height: 960)
        var actualTime = CMTime.zero
        guard let cgImg = try? gen.copyCGImage(at: .zero, actualTime: &actualTime) else {
            return nil
        }
        return NSImage(cgImage: cgImg, size: NSSize(width: cgImg.width, height: cgImg.height))
    }
}
