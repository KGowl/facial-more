import Foundation

/// Xcode console is not available (the app is built in CI and sideloaded),
/// so every log line goes to the on-screen log and to the PC as an FMP LOG message.
final class AppLog {
    static let shared = AppLog()
    var sink: ((String) -> Void)?

    func add(_ message: String) {
        print(message)
        sink?(message)
    }
}

func appLog(_ message: String) {
    AppLog.shared.add(message)
}
