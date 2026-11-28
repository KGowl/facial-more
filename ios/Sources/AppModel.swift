import Foundation
import SwiftUI

final class AppModel: ObservableObject {
    @Published var ip = "-"
    @Published var clients = 0
    @Published var fps = 0.0
    @Published var tracked = false
    @Published var logs: [String] = []
    @Published var meshEnabled = true {
        didSet { capture.meshEnabled = meshEnabled }
    }
    @Published var showPreview = true

    let server: StreamServer
    let capture: FaceCapture
    private var started = false

    init() {
        let s = StreamServer()
        server = s
        capture = FaceCapture(server: s)
    }

    func start() {
        if started { return }
        started = true

        AppLog.shared.sink = { [weak self] message in
            guard let self = self else { return }
            self.server.broadcast(FMP.frame(type: .log, payload: Data(message.utf8), timestamp: FMP.now()), droppable: false)
            DispatchQueue.main.async {
                self.logs.append(message)
                if self.logs.count > 200 { self.logs.removeFirst(self.logs.count - 200) }
            }
        }
        server.preamble = { [weak self] in
            self?.capture.preamble() ?? []
        }
        server.onPeerCount = { [weak self] count in
            DispatchQueue.main.async { self?.clients = count }
        }
        server.onConfig = { [weak self] config in
            DispatchQueue.main.async {
                if let mesh = config["mesh"] as? Bool { self?.meshEnabled = mesh }
            }
        }
        capture.onStats = { [weak self] fps, tracked in
            DispatchQueue.main.async {
                self?.fps = fps
                self?.tracked = tracked
            }
        }

        appLog("Facial More starting")
        server.start()
        capture.run()
        refreshIP()
    }

    /// Called whenever the app becomes active again.
    func resume() {
        guard started else { return }
        server.ensureRunning()
        refreshIP()
    }

    func refreshIP() {
        ip = wifiIPAddress() ?? "Wi-Fi 없음"
    }
}

/// IPv4 address of the Wi-Fi interface (en0).
func wifiIPAddress() -> String? {
    var result: String?
    var ifaddr: UnsafeMutablePointer<ifaddrs>?
    guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return nil }
    defer { freeifaddrs(ifaddr) }
    var cursor: UnsafeMutablePointer<ifaddrs>? = first
    while let ptr = cursor {
        let ifa = ptr.pointee
        cursor = ifa.ifa_next
        guard let sa = ifa.ifa_addr, sa.pointee.sa_family == UInt8(AF_INET) else { continue }
        guard String(cString: ifa.ifa_name) == "en0" else { continue }
        var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
        if getnameinfo(sa, socklen_t(sa.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 {
            result = String(cString: host)
        }
    }
    return result
}
