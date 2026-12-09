import AppKit
import AVFoundation
import AVKit
import SwiftUI

// MARK: - Observable Cinema Playback Controller (Zero-Chrome QuickTime X Transport)

@MainActor
final class CinemaPlaybackController: ObservableObject {
    @Published var isPlaying: Bool = true
    @Published var isMuted: Bool = false
    @Published var currentTime: Double = 0.0
    @Published var duration: Double = 3.0
    @Published var isScrubbing: Bool = false

    private(set) var player: AVPlayer?
    private var boundURL: URL?
    private var timeObserverToken: Any?
    private var loopObserver: NSObjectProtocol?

    func bind(url: URL, fallbackDuration: Double) {
        if boundURL == url, player != nil {
            return
        }
        teardown()
        boundURL = url
        duration = max(fallbackDuration, 0.1)
        currentTime = 0.0

        let item = AVPlayerItem(url: url)
        let avPlayer = AVPlayer(playerItem: item)
        avPlayer.actionAtItemEnd = .none
        avPlayer.isMuted = isMuted
        self.player = avPlayer

        let interval = CMTime(seconds: 1.0 / 24.0, preferredTimescale: 600)
        timeObserverToken = avPlayer.addPeriodicTimeObserver(forInterval: interval, queue: .main) { [weak self] cmTime in
            let sec = CMTimeGetSeconds(cmTime)
            let itemDur = item.duration.isNumeric ? CMTimeGetSeconds(item.duration) : 0
            Task { @MainActor [weak self] in
                guard let self else { return }
                if itemDur > 0.1 {
                    self.duration = itemDur
                }
                if !self.isScrubbing, sec.isFinite {
                    self.currentTime = max(0, min(self.duration, sec))
                }
            }
        }

        loopObserver = NotificationCenter.default.addObserver(
            forName: .AVPlayerItemDidPlayToEndTime,
            object: item,
            queue: .main
        ) { [weak avPlayer] _ in
            avPlayer?.seek(to: .zero)
            avPlayer?.play()
        }

        avPlayer.play()
        isPlaying = true
    }

    func togglePlay() {
        guard let player else { return }
        if isPlaying {
            player.pause()
            isPlaying = false
        } else {
            player.play()
            isPlaying = true
        }
        PicavinciHaptics.generic()
    }

    func toggleMute() {
        isMuted.toggle()
        player?.isMuted = isMuted
        PicavinciHaptics.generic()
    }

    func seek(to fraction: Double) {
        let clamped = min(max(fraction, 0.0), 1.0)
        let targetSec = clamped * max(duration, 0.1)
        currentTime = targetSec
        let cm = CMTime(seconds: targetSec, preferredTimescale: 600)
        player?.seek(to: cm, toleranceBefore: .zero, toleranceAfter: .zero)
    }

    func teardown() {
        if let token = timeObserverToken, let p = player {
            p.removeTimeObserver(token)
        }
        timeObserverToken = nil
        if let obs = loopObserver {
            NotificationCenter.default.removeObserver(obs)
            loopObserver = nil
        }
        player?.pause()
        player = nil
        boundURL = nil
    }
}

// MARK: - Native AppKit AVPlayerView Wrapper (Zero Default Chrome + Floating Cinema HUD)

struct AtelierVideoPlayerView: View {
    @Environment(\.isSnapshotRendering) private var isSnapshotRendering
    @StateObject private var controller = CinemaPlaybackController()

    let videoURL: URL?
    let posterImage: NSImage?
    let durationSeconds: Double
    let hasAudio: Bool
    let width: CGFloat
    let height: CGFloat
    let theme: InstrumentTheme
    var onExpand: (() -> Void)? = nil

    @State private var isHovered: Bool = false

    private var effectiveDuration: Double {
        max(durationSeconds > 0 ? durationSeconds : controller.duration, 0.1)
    }

    private var displayCurrentTime: Double {
        isSnapshotRendering ? (effectiveDuration * 0.46) : controller.currentTime
    }

    var body: some View {
        ZStack {
            // Pure Frameless 16:9 Cinema Frame
            Group {
                if !isSnapshotRendering, let videoURL {
                    ZeroChromeAVPlayerContainer(controller: controller, url: videoURL, fallbackDuration: durationSeconds)
                        .frame(width: width, height: height)
                } else if let posterImage {
                    Image(nsImage: posterImage)
                        .resizable()
                        .interpolation(.high)
                        .aspectRatio(contentMode: .fill)
                        .frame(width: width, height: height)
                } else {
                    ZStack {
                        theme.bezelTray
                        PicavinciIcon(symbol: .cinema, size: 32, strokeWidth: 1.45)
                            .foregroundStyle(theme.inkTertiary)
                    }
                    .frame(width: width, height: height)
                }
            }
            .frame(width: width, height: height)
            .contentShape(Rectangle())
            .onTapGesture {
                if !isSnapshotRendering {
                    controller.togglePlay()
                }
            }

            // Subtle Top-Right Cinema Spec Pill
            VStack {
                HStack {
                    Spacer()
                    HStack(spacing: 6) {
                        Circle()
                            .fill(theme.sage)
                            .frame(width: 5.5, height: 5.5)
                        Text(String(format: "%.1fs", effectiveDuration))
                            .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                        if hasAudio {
                            Text("·").opacity(0.45)
                            Text("32kHz")
                                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        }
                    }
                    .foregroundStyle(.white.opacity(0.92))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4.5)
                    .background(Color(hex: 0x0A0D12, alpha: 0.62))
                    .clipShape(Capsule())
                    .overlay(Capsule().strokeBorder(.white.opacity(0.14), lineWidth: 0.7))
                    .padding(14)
                    .allowsHitTesting(false)
                }
                Spacer()
            }

            // QuickTime X / Final Cut Style Floating Smoked-Glass Cinema Transport HUD
            VStack {
                Spacer()
                cinemaTransportHUD
                    .padding(.horizontal, 18)
                    .padding(.bottom, 14)
                    .opacity((isSnapshotRendering || isHovered || !controller.isPlaying || controller.isScrubbing) ? 1.0 : 0.78)
                    .animation(.easeOut(duration: 0.22), value: isHovered)
            }
        }
        .frame(width: width, height: height)
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(
                    LinearGradient(
                        colors: [.white.opacity(0.16), .white.opacity(0.04)],
                        startPoint: .top,
                        endPoint: .bottom
                    ),
                    lineWidth: 0.9
                )
        )
        .shadow(color: .black.opacity(0.62), radius: 36, y: 14)
        .onHover { hovering in
            isHovered = hovering
        }
        .onDisappear {
            controller.teardown()
        }
    }

    private var cinemaTransportHUD: some View {
        let progress = min(max(displayCurrentTime / effectiveDuration, 0.0), 1.0)
        let darkHUD = theme.isDark
        let fgPrimary: Color = darkHUD ? .white : theme.inkPrimary
        let fgSecondary: Color = darkHUD ? .white.opacity(0.86) : theme.inkSecondary
        return HStack(spacing: 12) {
            // Play / Pause Button
            Button {
                controller.togglePlay()
            } label: {
                PicavinciIcon(symbol: (isSnapshotRendering || controller.isPlaying) ? .pause : .play, size: 13)
                    .foregroundStyle(fgPrimary)
                    .frame(width: 28, height: 28)
                    .background((darkHUD ? Color.white.opacity(0.10) : Color.black.opacity(0.07)), in: Circle())
                    .contentShape(Circle())
            }
            .buttonStyle(TactilePressButtonStyle(pressedScale: 0.92))
            .pointingHandCursor()
            .picavinciTooltip(controller.isPlaying ? "暂停 (Space)" : "播放 (Space)", edge: .top)

            // Frame-Accurate Timeline Scrubber
            GeometryReader { geo in
                let barW = max(geo.size.width, 1)
                let knobX = CGFloat(progress) * barW
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(darkHUD ? Color.white.opacity(0.18) : Color.black.opacity(0.14))
                        .frame(height: 3.5)
                    Capsule()
                        .fill(theme.accent)
                        .frame(width: max(4, knobX), height: 3.5)
                    Circle()
                        .fill(darkHUD ? .white : theme.inkPrimary)
                        .frame(width: controller.isScrubbing ? 12 : 9.5, height: controller.isScrubbing ? 12 : 9.5)
                        .shadow(color: .black.opacity(0.32), radius: 3, y: 1)
                        .offset(x: min(max(knobX - 5, 0), max(barW - 10, 0)))
                }
                .frame(maxHeight: .infinity)
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { val in
                            controller.isScrubbing = true
                            controller.seek(to: Double(val.location.x / barW))
                        }
                        .onEnded { val in
                            controller.seek(to: Double(val.location.x / barW))
                            controller.isScrubbing = false
                            PicavinciHaptics.alignment()
                        }
                )
            }
            .frame(height: 22)
            .pointingHandCursor()

            // Tabular Timecode Readout
            Text(String(format: "00:%04.1f / %04.1f", displayCurrentTime, effectiveDuration))
                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(fgSecondary)
                .fixedSize()

            // Live 32 kHz Stereo Audio Waveform Micro-Bars
            if hasAudio {
                CinemaAudioWaveformView(
                    isPlaying: isSnapshotRendering ? false : (controller.isPlaying && !controller.isMuted),
                    isStaticShowcase: isSnapshotRendering,
                    emerald: theme.sage,
                    cyan: theme.neuralCyan
                )
                .frame(width: 58, height: 18)
            }

            // Mute / Volume Button
            if hasAudio {
                Button {
                    controller.toggleMute()
                } label: {
                    PicavinciIcon(symbol: controller.isMuted ? .volumeOff : .volumeOn, size: 13.5, strokeWidth: 1.7)
                        .foregroundStyle(controller.isMuted ? fgPrimary.opacity(0.42) : fgSecondary)
                        .frame(width: 26, height: 26)
                        .contentShape(Circle())
                }
                .buttonStyle(TactilePressButtonStyle(pressedScale: 0.92))
                .pointingHandCursor()
                .picavinciTooltip(controller.isMuted ? "取消静音" : "静音", edge: .top)
            }

            if let onExpand {
                Button(action: onExpand) {
                    PicavinciIcon(symbol: .expand, size: 13, strokeWidth: 1.7)
                        .foregroundStyle(fgSecondary)
                        .frame(width: 26, height: 26)
                        .contentShape(Circle())
                }
                .buttonStyle(TactilePressButtonStyle(pressedScale: 0.92))
                .pointingHandCursor()
                .picavinciTooltip("全屏大图播放", edge: .top)
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 42)
        .frame(maxWidth: min(width - 28, 560))
        .picavinciGlass(in: Capsule(), theme: theme, elevated: true, interactive: true)
    }
}

// MARK: - Live 32 kHz Stereo Audio Waveform Bars

private struct CinemaAudioWaveformView: View {
    let isPlaying: Bool
    let isStaticShowcase: Bool
    let emerald: Color
    let cyan: Color

    private let barCount = 12

    var body: some View {
        if isPlaying && !isStaticShowcase {
            TimelineView(.animation(minimumInterval: 1.0 / 24.0)) { timeline in
                let t = timeline.date.timeIntervalSinceReferenceDate
                waveformCanvas(phase: t * 5.2, active: true)
            }
        } else {
            waveformCanvas(phase: 1.7, active: isStaticShowcase)
        }
    }

    private func waveformCanvas(phase: Double, active: Bool) -> some View {
        Canvas { ctx, size in
            let spacing: CGFloat = 2.2
            let totalSpacing = spacing * CGFloat(barCount - 1)
            let barW = max(2.2, (size.width - totalSpacing) / CGFloat(barCount))
            for i in 0..<barCount {
                let norm = active
                    ? (0.24 + 0.72 * abs(sin(phase + Double(i) * 0.62) * cos(phase * 0.45 + Double(i) * 0.31)))
                    : 0.16
                let h = max(3.0, CGFloat(norm) * size.height)
                let x = CGFloat(i) * (barW + spacing)
                let y = (size.height - h) * 0.5
                let rect = CGRect(x: x, y: y, width: barW, height: h)
                let col = (i % 2 == 0) ? emerald : cyan
                ctx.fill(
                    RoundedRectangle(cornerRadius: barW * 0.5, style: .continuous).path(in: rect),
                    with: .color(col.opacity(active ? 0.92 : 0.45))
                )
            }
        }
    }
}

// MARK: - Zero-Chrome Native AVPlayerView

private struct ZeroChromeAVPlayerContainer: NSViewRepresentable {
    let controller: CinemaPlaybackController
    let url: URL
    let fallbackDuration: Double

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .none
        view.showsFullScreenToggleButton = false
        view.videoGravity = .resizeAspectFill
        controller.bind(url: url, fallbackDuration: fallbackDuration)
        view.player = controller.player
        return view
    }

    func updateNSView(_ nsView: AVPlayerView, context: Context) {
        controller.bind(url: url, fallbackDuration: fallbackDuration)
        if nsView.player !== controller.player {
            nsView.player = controller.player
        }
    }

    static func dismantleNSView(_ nsView: AVPlayerView, coordinator: ()) {
        nsView.player = nil
    }
}

// MARK: - Frame-0 Poster Extractor (Background-Safe CGImage + NSImage Fallback)

enum VideoPosterExtractor {
    nonisolated static func extractFirstFrameCGImage(from url: URL, maxSize: CGFloat = 960) -> CGImage? {
        let asset = AVURLAsset(url: url)
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.maximumSize = CGSize(width: maxSize, height: maxSize)
        var actualTime = CMTime.zero
        return try? gen.copyCGImage(at: .zero, actualTime: &actualTime)
    }

    static func extractFirstFrame(from url: URL) -> NSImage? {
        guard let cgImg = extractFirstFrameCGImage(from: url) else {
            return nil
        }
        return NSImage(cgImage: cgImg, size: NSSize(width: cgImg.width, height: cgImg.height))
    }
}
