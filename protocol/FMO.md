# FMO — Hub 출력 프로토콜 (v1)

PC Hub가 Blender / Unity 등으로 보내는 UDP 데이터그램. 기본 대상 `127.0.0.1:39550`. 리틀 엔디언.
채널 개수와 이름이 가변이므로 52개 고정에 묶이지 않는다. 기준 구현은 `pc/facialmore/outputs.py`.

## 공통 헤더 (24바이트)
| 오프셋 | 타입 | 필드 |
|---|---|---|
| 0 | char[4] | `FMO1` |
| 4 | u8 | kind (1 = schema, 2 = data) |
| 5 | u8 | tracked (data에서만 의미) |
| 6 | u16 | count — 채널 수 |
| 8 | u32 | schema_id — 채널 이름 목록의 CRC32 |
| 12 | u32 | seq |
| 16 | f64 | timestamp (Hub 시계, 초) |

## schema (kind 1)
헤더 뒤에 count개의 `u8 길이 + UTF-8 이름`. 1초마다, 그리고 목록이 바뀔 때 전송.

## data (kind 2)
헤더 뒤에 `f32 head_pos[3], f32 head_quat[4], f32 left_eye_quat[4], f32 right_eye_quat[4], f32 values[count]`.
- 쿼터니언은 (x, y, z, w).
- 머리 자세는 기준 자세(recenter 시점) 대비 상대값, ARKit 좌표계(오른손, +Y 위, +Z 얼굴 앞). 위치는 미터.
- 눈 회전은 얼굴 로컬 기준.
- 수신 측은 자신의 schema_id와 다른 data는 schema가 올 때까지 무시한다.

## 엔진별 좌표 변환
- Blender (오른손, Z 위): 위치 (x, -z, y), 쿼터니언 (w, x, -z, y)
- Unity (왼손, Y 위): 위치 (x, y, -z), 쿼터니언 (-x, -y, z, w)
