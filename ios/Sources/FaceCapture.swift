import ARKit
import Foundation
import UIKit

/// Runs ARKit face tracking and turns every ARFrame into FMP messages.
final class FaceCapture: NSObject, ARSessionDelegate {
    static let shapes: [(String, ARFaceAnchor.BlendShapeLocation)] = [
        ("eyeBlinkLeft", .eyeBlinkLeft),
        ("eyeLookDownLeft", .eyeLookDownLeft),
        ("eyeLookInLeft", .eyeLookInLeft),
        ("eyeLookOutLeft", .eyeLookOutLeft),
        ("eyeLookUpLeft", .eyeLookUpLeft),
        ("eyeSquintLeft", .eyeSquintLeft),
        ("eyeWideLeft", .eyeWideLeft),
        ("eyeBlinkRight", .eyeBlinkRight),
        ("eyeLookDownRight", .eyeLookDownRight),
        ("eyeLookInRight", .eyeLookInRight),
        ("eyeLookOutRight", .eyeLookOutRight),
        ("eyeLookUpRight", .eyeLookUpRight),
        ("eyeSquintRight", .eyeSquintRight),
        ("eyeWideRight", .eyeWideRight),
        ("jawForward", .jawForward),
        ("jawLeft", .jawLeft),
        ("jawRight", .jawRight),
        ("jawOpen", .jawOpen),
        ("mouthClose", .mouthClose),
        ("mouthFunnel", .mouthFunnel),
        ("mouthPucker", .mouthPucker),
        ("mouthLeft", .mouthLeft),
        ("mouthRight", .mouthRight),
        ("mouthSmileLeft", .mouthSmileLeft),
        ("mouthSmileRight", .mouthSmileRight),
        ("mouthFrownLeft", .mouthFrownLeft),
        ("mouthFrownRight", .mouthFrownRight),
        ("mouthDimpleLeft", .mouthDimpleLeft),
        ("mouthDimpleRight", .mouthDimpleRight),
        ("mouthStretchLeft", .mouthStretchLeft),
        ("mouthStretchRight", .mouthStretchRight),
        ("mouthRollLower", .mouthRollLower),
        ("mouthRollUpper", .mouthRollUpper),
        ("mouthShrugLower", .mouthShrugLower),
        ("mouthShrugUpper", .mouthShrugUpper),
        ("mouthPressLeft", .mouthPressLeft),
        ("mouthPressRight", .mouthPressRight),
        ("mouthLowerDownLeft", .mouthLowerDownLeft),
        ("mouthLowerDownRight", .mouthLowerDownRight),
        ("mouthUpperUpLeft", .mouthUpperUpLeft),
        ("mouthUpperUpRight", .mouthUpperUpRight),
        ("browDownLeft", .browDownLeft),
        ("browDownRight", .browDownRight),
        ("browInnerUp", .browInnerUp),
        ("browOuterUpLeft", .browOuterUpLeft),
        ("browOuterUpRight", .browOuterUpRight),
        ("cheekPuff", .cheekPuff),
        ("cheekSquintLeft", .cheekSquintLeft),
        ("cheekSquintRight", .cheekSquintRight),
        ("noseSneerLeft", .noseSneerLeft),
        ("noseSneerRight", .noseSneerRight),
        ("tongueOut", .tongueOut),
    ]

    let session = ARSession()
    private let server: StreamServer
    private let queue = DispatchQueue(label: "fmp.capture", qos: .userInteractive)
    private let stateLock = NSLock()

    private var seq: UInt32 = 0
    private var topology: Data?
    private var camera: Data?
    private var frames = 0
    private var statsStart = 0.0
    private var statsFrames = 0

    /// Set from the UI or a CONFIG message; read on the capture queue.
    var meshEnabled = true
    var onStats: ((Double, Bool) -> Void)?

    init(server: StreamServer) {
        self.server = server
        super.init()
        session.delegate = self
        session.delegateQueue = queue
    }

    func run() {
        guard ARFaceTrackingConfiguration.isSupported else {
            appLog("ARKit face tracking is not supported on this device")
            return
        }
        let config = ARFaceTrackingConfiguration()
        config.maximumNumberOfTrackedFaces = 1
        config.isLightEstimationEnabled = false
        let f = config.videoFormat
        appLog("ARKit run: \(Int(f.imageResolution.width))x\(Int(f.imageResolution.height)) @ \(f.framesPerSecond) fps")
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    /// HELLO + whatever static data is known so far. Thread-safe.
    func preamble() -> [Data] {
        var out = [FMP.frame(type: .hello, payload: helloPayload(), timestamp: FMP.now())]
        stateLock.lock()
        if let t = topology { out.append(t) }
        if let c = camera { out.append(c) }
        stateLock.unlock()
        return out
    }

    private func helloPayload() -> Data {
        var sys = utsname()
        uname(&sys)
        let machine = withUnsafeBytes(of: &sys.machine) { raw -> String in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
        let info: [String: Any] = [
            "device": machine,
            "os": UIDevice.current.systemVersion,
            "app_version": Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "?",
            "blendshape_names": FaceCapture.shapes.map { $0.0 },
            "vertex_count": ARFaceGeometry(blendShapes: [:])?.vertices.count ?? 0,
        ]
        return (try? JSONSerialization.data(withJSONObject: info)) ?? Data()
    }

    // MARK: ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let ts = frame.timestamp
        frames += 1
        reportStats(ts)

        if camera == nil || frames % 300 == 0 {
            sendCamera(frame.camera, timestamp: ts)
        }

        var faceAnchor: ARFaceAnchor?
        for anchor in frame.anchors {
            if let f = anchor as? ARFaceAnchor {
                faceAnchor = f
                break
            }
        }

        guard let face = faceAnchor else {
            sendUntracked(camera: frame.camera.transform, timestamp: ts)
            lastTracked = false
            return
        }
        lastTracked = face.isTracked

        if topology == nil {
            sendTopology(face.geometry, timestamp: ts)
        }

        let shapes = FaceCapture.shapes
        let vertices = face.geometry.vertices
        let nv = meshEnabled ? min(vertices.count, 65535) : 0

        var d = Data(capacity: 4 + 4 * (67 + shapes.count + nv * 3))
        d.append(UInt8(face.isTracked ? 1 : 0))
        d.append(UInt8(shapes.count))
        d.appendLE(UInt16(nv))
        d.appendMatrix(face.transform)
        d.appendMatrix(face.leftEyeTransform)
        d.appendMatrix(face.rightEyeTransform)
        let look = face.lookAtPoint
        d.appendFloats([look.x, look.y, look.z])
        d.appendMatrix(frame.camera.transform)

        let blend = face.blendShapes
        var values = [Float](repeating: 0, count: shapes.count)
        for i in 0..<shapes.count {
            values[i] = blend[shapes[i].1]?.floatValue ?? 0
        }
        d.appendFloats(values)

        if nv > 0 {
            // simd_float3 is padded to 16 bytes; the wire format is 12 bytes per vertex.
            var packed = [Float](repeating: 0, count: nv * 3)
            for i in 0..<nv {
                let v = vertices[i]
                packed[i * 3] = v.x
                packed[i * 3 + 1] = v.y
                packed[i * 3 + 2] = v.z
            }
            d.appendFloats(packed)
        }

        server.broadcast(FMP.frame(type: .face, payload: d, seq: seq, timestamp: ts), droppable: true)
        seq &+= 1
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        appLog("ARSession failed: \(error.localizedDescription)")
        queue.asyncAfter(deadline: .now() + 1.0) { [weak self] in
            self?.run()
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        appLog("ARSession interrupted")
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        appLog("ARSession interruption ended")
        run()
    }

    // MARK: messages

    private var lastTracked = false

    private func sendUntracked(camera: simd_float4x4, timestamp: Double) {
        var d = Data(capacity: 4 + 4 * 67)
        d.append(UInt8(0))
        d.append(UInt8(0))
        d.appendLE(UInt16(0))
        d.appendMatrix(matrix_identity_float4x4)
        d.appendMatrix(matrix_identity_float4x4)
        d.appendMatrix(matrix_identity_float4x4)
        d.appendFloats([0, 0, 0])
        d.appendMatrix(camera)
        server.broadcast(FMP.frame(type: .face, payload: d, seq: seq, timestamp: timestamp), droppable: true)
        seq &+= 1
    }

    private func sendTopology(_ g: ARFaceGeometry, timestamp: Double) {
        let uvs = g.textureCoordinates
        let indices = g.triangleIndices
        var d = Data(capacity: 8 + uvs.count * 8 + indices.count * 2)
        d.appendLE(UInt32(uvs.count))
        d.appendLE(UInt32(indices.count))
        var uvFloats = [Float](repeating: 0, count: uvs.count * 2)
        for i in 0..<uvs.count {
            uvFloats[i * 2] = uvs[i].x
            uvFloats[i * 2 + 1] = uvs[i].y
        }
        d.appendFloats(uvFloats)
        for index in indices {
            d.appendLE(UInt16(truncatingIfNeeded: index))
        }
        let msg = FMP.frame(type: .topology, payload: d, timestamp: timestamp)
        stateLock.lock()
        topology = msg
        stateLock.unlock()
        server.broadcast(msg, droppable: false)
        appLog("topology: \(uvs.count) vertices, \(indices.count / 3) triangles")
    }

    private func sendCamera(_ cam: ARCamera, timestamp: Double) {
        var d = Data(capacity: 4 + 36)
        d.appendLE(UInt16(cam.imageResolution.width))
        d.appendLE(UInt16(cam.imageResolution.height))
        let k = cam.intrinsics.columns
        d.appendFloats([k.0.x, k.0.y, k.0.z, k.1.x, k.1.y, k.1.z, k.2.x, k.2.y, k.2.z])
        let msg = FMP.frame(type: .camera, payload: d, timestamp: timestamp)
        stateLock.lock()
        camera = msg
        stateLock.unlock()
        server.broadcast(msg, droppable: false)
    }

    private func reportStats(_ ts: Double) {
        statsFrames += 1
        if statsStart == 0 {
            statsStart = ts
            return
        }
        let span = ts - statsStart
        if span >= 0.5 {
            onStats?(Double(statsFrames - 1) / span, lastTracked)
            statsStart = ts
            statsFrames = 1
        }
    }
}
