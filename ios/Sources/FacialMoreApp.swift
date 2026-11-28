import ARKit
import SceneKit
import SwiftUI

@main
struct FacialMoreApp: App {
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
        }
    }
}

struct ContentView: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Facial More")
                .font(.title2.bold())

            VStack(alignment: .leading, spacing: 4) {
                Text("PC에서 접속할 주소")
                    .font(.caption)
                    .foregroundColor(.secondary)
                Text("\(model.ip) : \(String(FMP.defaultPort))")
                    .font(.system(.title3, design: .monospaced))
            }

            HStack(spacing: 16) {
                Label(model.tracked ? "추적 중" : "얼굴 없음", systemImage: model.tracked ? "face.smiling" : "face.dashed")
                    .foregroundColor(model.tracked ? .green : .orange)
                Text(String(format: "%.0f fps", model.fps))
                Text("PC \(model.clients)대")
                    .foregroundColor(model.clients > 0 ? .green : .secondary)
            }
            .font(.subheadline)

            Toggle("메시 전송 (1220 버텍스)", isOn: $model.meshEnabled)
            Toggle("카메라 미리보기", isOn: $model.showPreview)

            if model.showPreview {
                CameraPreview(capture: model.capture)
                    .aspectRatio(3.0 / 4.0, contentMode: .fit)
                    .frame(maxHeight: 260)
                    .cornerRadius(12)
            }

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        ForEach(Array(model.logs.enumerated()), id: \.offset) { item in
                            Text(item.element)
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(.secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .id(item.offset)
                        }
                    }
                }
                .onChange(of: model.logs.count) { count in
                    if count > 0 { proxy.scrollTo(count - 1, anchor: .bottom) }
                }
            }
        }
        .padding()
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            model.start()
        }
        .onChange(of: scenePhase) { phase in
            if phase == .active { model.resume() }
        }
    }
}

/// Shows the ARKit camera feed so the face can be framed. Shares the capture session.
struct CameraPreview: UIViewRepresentable {
    let capture: FaceCapture

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = capture.session
        // ARSCNView must not take over the session delegate: FaceCapture owns it.
        capture.session.delegate = capture
        view.automaticallyUpdatesLighting = false
        view.rendersContinuously = false
        view.preferredFramesPerSecond = 30
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}
