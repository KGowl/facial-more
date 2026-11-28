import Foundation
import Network

/// TCP server the PC connects to. Everything runs on one serial queue.
final class StreamServer {
    private let queue = DispatchQueue(label: "fmp.server")
    private var listener: NWListener?
    private var peers: [Peer] = []
    private var port: UInt16 = FMP.defaultPort

    /// Messages every new client receives first (HELLO, TOPOLOGY, CAMERA). Called on the server queue.
    var preamble: (() -> [Data])?
    var onConfig: (([String: Any]) -> Void)?
    var onPeerCount: ((Int) -> Void)?

    func start(port: UInt16 = FMP.defaultPort) {
        queue.async {
            self.port = port
            self.startListener()
        }
    }

    /// Call when the app returns to the foreground; the listener may have died in the background.
    func ensureRunning() {
        queue.async {
            if self.listener == nil { self.startListener() }
        }
    }

    private func startListener() {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        let params = NWParameters(tls: nil, tcp: tcp)
        params.allowLocalEndpointReuse = true
        guard let nwPort = NWEndpoint.Port(rawValue: port) else { return }
        let l: NWListener
        do {
            l = try NWListener(using: params, on: nwPort)
        } catch {
            appLog("listener create failed: \(error)")
            return
        }
        // Advertising also triggers the Local Network permission prompt.
        l.service = NWListener.Service(type: "_facialmore._tcp")
        l.newConnectionHandler = { [weak self] conn in
            self?.accept(conn)
        }
        l.stateUpdateHandler = { [weak self] state in
            switch state {
            case .ready:
                appLog("listening on port \(nwPort.rawValue)")
            case .failed(let error):
                appLog("listener failed: \(error)")
                self?.listener?.cancel()
                self?.listener = nil
            case .cancelled:
                self?.listener = nil
            default:
                break
            }
        }
        listener = l
        l.start(queue: queue)
    }

    private func accept(_ conn: NWConnection) {
        let peer = Peer(conn: conn, queue: queue)
        peer.onMessage = { [weak self, weak peer] type, seq, payload in
            guard let self = self, let peer = peer else { return }
            self.handle(type: type, seq: seq, payload: payload, from: peer)
        }
        peer.onClose = { [weak self, weak peer] in
            guard let self = self, let peer = peer else { return }
            self.peers.removeAll { $0 === peer }
            self.onPeerCount?(self.peers.count)
            appLog("client disconnected (\(self.peers.count) left)")
        }
        peers.append(peer)
        onPeerCount?(peers.count)
        peer.start()
        for data in preamble?() ?? [] {
            peer.send(data, droppable: false)
        }
        appLog("client connected: \(conn.endpoint)")
    }

    private func handle(type: UInt8, seq: UInt32, payload: [UInt8], from peer: Peer) {
        switch FMPType(rawValue: type) {
        case .ping:
            peer.send(FMP.frame(type: .pong, payload: Data(payload), seq: seq, timestamp: FMP.now()), droppable: false)
        case .config:
            if let obj = try? JSONSerialization.jsonObject(with: Data(payload)), let dict = obj as? [String: Any] {
                onConfig?(dict)
            }
        default:
            break
        }
    }

    /// droppable frames are skipped for a client whose send queue is backed up (slow Wi-Fi),
    /// so latency stays bounded instead of growing.
    func broadcast(_ data: Data, droppable: Bool) {
        queue.async {
            for peer in self.peers {
                peer.send(data, droppable: droppable)
            }
        }
    }
}

private final class Peer {
    let conn: NWConnection
    private let queue: DispatchQueue
    private var pending = 0
    private var buffer: [UInt8] = []
    private var closed = false
    var onMessage: ((UInt8, UInt32, [UInt8]) -> Void)?
    var onClose: (() -> Void)?

    init(conn: NWConnection, queue: DispatchQueue) {
        self.conn = conn
        self.queue = queue
    }

    func start() {
        conn.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled:
                self?.close()
            default:
                break
            }
        }
        conn.start(queue: queue)
        receive()
    }

    func send(_ data: Data, droppable: Bool) {
        if closed { return }
        if droppable && pending > 6 { return }
        pending += 1
        conn.send(content: data, completion: .contentProcessed { [weak self] error in
            guard let self = self else { return }
            self.pending -= 1
            if error != nil { self.close() }
        })
    }

    private func receive() {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self = self else { return }
            if let data = data, !data.isEmpty {
                self.buffer.append(contentsOf: data)
                if !self.parse() {
                    self.close()
                    return
                }
            }
            if isComplete || error != nil {
                self.close()
                return
            }
            self.receive()
        }
    }

    /// Returns false on a protocol violation.
    private func parse() -> Bool {
        while buffer.count >= FMP.headerSize {
            if Array(buffer[0..<4]) != FMP.magic { return false }
            let type = buffer[4]
            let seq = readLE(buffer, 8, as: UInt32.self)
            let length = Int(readLE(buffer, 20, as: UInt32.self))
            if length > FMP.maxPayload { return false }
            let end = FMP.headerSize + length
            if buffer.count < end { break }
            let payload = Array(buffer[FMP.headerSize..<end])
            buffer.removeFirst(end)
            onMessage?(type, seq, payload)
        }
        return true
    }

    private func close() {
        if closed { return }
        closed = true
        conn.cancel()
        onClose?()
    }
}
