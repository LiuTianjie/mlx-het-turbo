import AppKit
import Foundation
import Sparkle

// MARK: - Native Sparkle 2 In-App Updater Bridge

/// Bridges Sparkle 2 (`SPUStandardUpdaterController`) cleanly into Swift 6 `@MainActor` SwiftUI.
/// Handles real in-app download, EdDSA signature verification, XPC installation, and automatic relaunch.
@MainActor
final class SparkleUpdaterBridge: NSObject, SPUUpdaterDelegate {
    private var controller: SPUStandardUpdaterController?
    private let onUpdateFound: @MainActor (String, URL?, String?) -> Void
    private let onUpToDate: @MainActor () -> Void

    init(
        startUpdater: Bool,
        onUpdateFound: @escaping @MainActor (String, URL?, String?) -> Void,
        onUpToDate: @escaping @MainActor () -> Void
    ) {
        self.onUpdateFound = onUpdateFound
        self.onUpToDate = onUpToDate
        super.init()

        // Only start Sparkle inside a real .app bundle (never in headless --self-test or raw CLI binaries).
        let isAppBundle = Bundle.main.bundlePath.hasSuffix(".app")
        let shouldStart = startUpdater && isAppBundle
        self.controller = SPUStandardUpdaterController(
            startingUpdater: shouldStart,
            updaterDelegate: self,
            userDriverDelegate: nil
        )
    }

    var isAvailable: Bool {
        controller != nil && Bundle.main.bundlePath.hasSuffix(".app")
    }

    var canCheckForUpdates: Bool {
        controller?.updater.canCheckForUpdates ?? false
    }

    var automaticallyChecksForUpdates: Bool {
        get { controller?.updater.automaticallyChecksForUpdates ?? true }
        set { controller?.updater.automaticallyChecksForUpdates = newValue }
    }

    /// Launches Sparkle 2's native interactive update UI (progress bar, release notes, Install & Relaunch).
    func checkForUpdatesInteractive() {
        guard let controller else { return }
        NSApp.activate(ignoringOtherApps: true)
        controller.checkForUpdates(nil)
    }

    /// Runs a quiet background check via Sparkle 2 (respecting feedURL + EdDSA public key).
    func checkForUpdatesInBackground() {
        guard let controller, controller.updater.canCheckForUpdates else { return }
        controller.updater.checkForUpdatesInBackground()
    }

    // MARK: - SPUUpdaterDelegate

    func updater(_ updater: SPUUpdater, didFindValidUpdate item: SUAppcastItem) {
        let ver = item.displayVersionString.isEmpty ? item.versionString : item.displayVersionString
        let notes = item.itemDescription
        onUpdateFound(ver, item.releaseNotesURL ?? item.fileURL, notes)
    }

    func updaterDidNotFindUpdate(_ updater: SPUUpdater, error: any Error) {
        onUpToDate()
    }
}
