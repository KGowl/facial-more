# FMP — Facial More Protocol (v1)

아이폰 앱과 PC Hub 사이의 바이너리 프로토콜. 기준 구현은 `pc/facialmore/protocol.py`.

## 전송
- 아이폰이 TCP 서버(기본 포트 **39540**), PC가 클라이언트. TCP_NODELAY.
- Wi-Fi: 아이폰 IP로 직접 접속. USB: usbmux 포트 포워딩 후 `127.0.0.1`로 접속.
- 모든 정수/실수는 **리틀 엔디언**. 행렬은 **열 우선(column-major)** float32 x16 (simd_float4x4 메모리 순서).
- 좌표계는 ARKit 그대로: 오른손, +Y 위, 미터. 얼굴 로컬에서 +Z는 얼굴 앞쪽.

## 프레임
모든 메시지는 24바이트 헤더 + payload.

| 오프셋 | 타입 | 필드 | 설명 |
|---|---|---|---|
| 0 | char[4] | magic | `FMP1` |
| 4 | u8 | type | 메시지 타입 |
| 5 | u8 | flags | 타입별 플래그 (기본 0) |
| 6 | u16 | reserved | 0 |
| 8 | u32 | seq | 타입별 순번 (드롭 검출용) |
| 12 | f64 | timestamp | 보낸 쪽 단조 시계(초). 아이폰은 ARFrame.timestamp / systemUptime |
| 20 | u32 | payload_len | 뒤따르는 payload 바이트 수 |

## 메시지 타입

### 아이폰 → PC
| type | 이름 | payload |
|---|---|---|
| 1 | HELLO | UTF-8 JSON: `{"device","app_version","blendshape_names":[...],"vertex_count",...}`. 접속 직후 1회. FACE의 blend 배열 순서는 여기 `blendshape_names` 순서를 따른다. |
| 2 | TOPOLOGY | `u32 vertexCount, u32 indexCount, f32 uv[vertexCount*2], u16 indices[indexCount]`. 접속 직후 1회. |
| 3 | FACE | 아래 참조. 매 ARKit 프레임(60Hz). |
| 4 | CAMERA | `u16 width, u16 height, f32 intrinsics[9]`(열 우선 3x3). 변경 시/주기적. |
| 5 | VIDEO | `u8 codec(1=H.264 AnnexB), u8 keyframe, u16 width, u16 height, bytes` (M3) |
| 6 | DEPTH | `u16 width, u16 height, u8 format(1=u16 mm + zlib), u8[3] pad, f32 fx,fy,cx,cy, bytes` (M3) |
| 7 | LOG | UTF-8 텍스트. 앱 로그를 PC로 전달. |
| 8 | IMAGE | 얼굴 일부를 잘라낸 영상. 아래 참조. 같은 프레임의 FACE와 timestamp가 같고 FACE보다 먼저 온다. |
| 18 | PONG | PING payload를 그대로 반환. 헤더 timestamp = 아이폰 시계. |

### PC → 아이폰
| type | 이름 | payload |
|---|---|---|
| 16 | CONFIG | UTF-8 JSON: `{"face":true,"mesh":true,"video":false,"depth":false,...}` |
| 17 | PING | `f64 pc_send_time`. 시계 오프셋/지연 측정용. |

### FACE payload
| 타입 | 필드 |
|---|---|
| u8 | flags (bit0 = isTracked) |
| u8 | blendCount |
| u16 | vertexCount (메시 채널이 꺼져 있으면 0) |
| f32[16] | head — 얼굴 앵커의 월드 변환 |
| f32[16] | leftEye — 얼굴 로컬 기준 |
| f32[16] | rightEye — 얼굴 로컬 기준 |
| f32[3] | lookAt — 얼굴 로컬 기준 시선 지점 |
| f32[16] | camera — 카메라의 월드 변환 |
| f32[blendCount] | blend — 0..1 |
| f32[vertexCount*3] | vertices — 얼굴 로컬 (x,y,z) |

### IMAGE payload
PC 쪽 솔버가 블렌드셰이프로 표현되지 않는 채널(혀 등)을 영상에서 추정하는 데 쓴다.

| 타입 | 필드 |
|---|---|
| u8 | codec (1 = JPEG) |
| u8 | kind (1 = 입 주변) |
| u16 | width |
| u16 | height |
| u8 | pointCount |
| u8 | pad |
| f32[4] | roi — 원본(바로 선) 영상에서의 중심 x, 중심 y, 한 변 길이(모두 영상 너비 기준 정규화), 회전(rad) |
| f32[pointCount*2] | points — 잘라낸 영상 안에서의 정규화 좌표 (입 안쪽 윤곽) |
| bytes | 인코딩된 영상 |

입 주변 영상은 양 입꼬리가 수평이 되도록 회전해 잘라낸다.

## 시계 동기
PC가 PING(t0)을 보내고 PONG을 t1에 받으면 `offset = pong.timestamp - (t0+t1)/2`.
프레임 지연 = `pc_now - (frame.timestamp - offset)`. 왕복 시간이 가장 짧은 표본의 offset을 쓴다.

## 녹화 파일 (.fmrec)
`FMREC1\n` 뒤에 `[f64 pc_recv_time][FMP 프레임 원본]` 반복. 원본 스트림을 그대로 보존하므로 재생/회귀 테스트에 사용.
