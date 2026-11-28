import Foundation
import simd

/// FMP v1 wire format. See protocol/FMP.md — keep in sync with pc/facialmore/protocol.py.
enum FMPType: UInt8 {
    case hello = 1, topology = 2, face = 3, camera = 4, video = 5, depth = 6, log = 7
    case config = 16, ping = 17, pong = 18
}

enum FMP {
    static let magic: [UInt8] = [0x46, 0x4D, 0x50, 0x31]  // "FMP1"
    static let headerSize = 24
    static let defaultPort: UInt16 = 39540
    static let maxPayload = 1 << 20  // PC -> phone messages are tiny

    static func frame(type: FMPType, payload: Data, seq: UInt32 = 0, timestamp: Double, flags: UInt8 = 0) -> Data {
        var d = Data(capacity: headerSize + payload.count)
        d.append(contentsOf: magic)
        d.append(type.rawValue)
        d.append(flags)
        d.appendLE(UInt16(0))
        d.appendLE(seq)
        d.appendLE(timestamp.bitPattern)
        d.appendLE(UInt32(payload.count))
        d.append(payload)
        return d
    }

    static func now() -> Double {
        // Same timebase as ARFrame.timestamp.
        return ProcessInfo.processInfo.systemUptime
    }
}

extension Data {
    mutating func appendLE<T: FixedWidthInteger>(_ value: T) {
        var v = value.littleEndian
        Swift.withUnsafeBytes(of: &v) { self.append(contentsOf: $0) }
    }

    /// arm64 is little-endian, so the in-memory float layout is the wire layout.
    mutating func appendFloats(_ values: [Float]) {
        values.withUnsafeBytes { self.append(contentsOf: $0) }
    }

    /// 16 floats, column-major.
    mutating func appendMatrix(_ m: simd_float4x4) {
        let c = m.columns
        appendFloats([
            c.0.x, c.0.y, c.0.z, c.0.w,
            c.1.x, c.1.y, c.1.z, c.1.w,
            c.2.x, c.2.y, c.2.z, c.2.w,
            c.3.x, c.3.y, c.3.z, c.3.w,
        ])
    }
}

func readLE<T: FixedWidthInteger>(_ bytes: [UInt8], _ offset: Int, as type: T.Type) -> T {
    var v: T = 0
    for i in 0..<MemoryLayout<T>.size {
        v |= T(truncatingIfNeeded: bytes[offset + i]) << T(8 * i)
    }
    return v
}
