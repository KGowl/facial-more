# Facial More

iPhone(TrueDepth)으로 얼굴을 캡처해 ARKit 기본 52 블렌드셰이프보다 풍부한 페이셜 데이터를 PC에서 실시간으로 쓰기 위한 파이프라인.

- `ios/` — 캡처 앱 (Swift/ARKit). GitHub Actions에서 무서명 IPA로 빌드.
- `pc/` — PC Hub (Python): 수신, 녹화, 뷰어, 가짜 아이폰 시뮬레이터.
- `protocol/FMP.md` — 둘 사이의 프로토콜 명세.

## PC

```
cd pc
python -m facialmore.fake_phone                 # 아이폰 없이 테스트용 스트림
python -m facialmore view                       # 뷰어 (R: 녹화, Esc: 종료)
python -m facialmore --host <아이폰 IP> view    # 실제 아이폰에 접속
python -m facialmore monitor --record           # 통계 출력 + .fmrec 녹화
python -m facialmore.fake_phone --replay recordings/xxx.fmrec
python -m pytest                                # 테스트
```

## 엔진 연결

Hub가 아이폰 스트림을 받아 엔진으로 다시 보낸다 (`protocol/FMO.md`).

```
cd pc
python -m facialmore --host <아이폰 IP> hub                       # Blender/Unity로 (UDP 39550)
python -m facialmore --host <아이폰 IP> hub --livelink 127.0.0.1  # Unreal Live Link에도 함께 송출 (UDP 11111)
```

- **Blender** (4.3 / 4.5 / 5.3에서 테스트): 환경설정 → 애드온 → 디스크에서 설치로 `integrations/blender/facialmore_blender.py`를 설치. 3D 뷰포트 사이드바(N) → Facial More에서 얼굴 메시를 지정하고 Start. 셰이프키는 이름으로 매칭된다(`jawOpen`, `JawOpen`, `jaw_open`, `eyeBlink_L` 모두 인식). Record Keyframes를 켜면 현재 프레임부터 키프레임을 기록한다.
- **Unity** (2022.3 이상): Package Manager → Add package from disk로 `integrations/unity/com.facialmore.receiver/package.json`을 추가하고, 캐릭터에 `FacialMoreReceiver` 컴포넌트를 붙여 SkinnedMeshRenderer를 지정한다.
- **Unreal**: Live Link 창에 `FacialMore` 서브젝트가 Live Link Face(ARKit) 소스로 나타난다. 표준 52개 커브와 머리/눈 회전만 전달된다. Unreal이 설치되지 않은 환경에서 작성되어 실제 엔진 연결은 아직 확인하지 못했다.

## 혀 추적

MediaPipe와 ARKit의 52개로는 혀의 방향을 알 수 없어서, 앱이 보내는 입 주변 영상으로 작은 신경망을 본인 얼굴에 맞춰 학습한다. 채널 `tongueOut`, `tongueLeft`, `tongueRight`, `tongueUp`, `tongueDown`이 Hub 출력에 추가된다. 입 밖으로 보이는 혀만 추정할 수 있다.

```
cd pc
python -m facialmore --host <폰 IP> tongue-capture   # 화면 안내에 따라 약 1분 15초 촬영 (스페이스바로 시작)
python -m facialmore tongue-train                    # 학습, 검증 정확도 출력
python -m facialmore --host <폰 IP> hub              # 모델이 있으면 자동으로 사용
```

촬영을 여러 번 하면 모두 합쳐서 학습한다. 조명이나 폰 위치가 달라지면 그 환경에서 한 번 더 촬영해 다시 학습하는 것이 좋다. 데이터(`pc/data/`)와 모델(`pc/models/`)은 git에 올라가지 않는다.

## 안드로이드 앱 설치 (케이블 없이)

`android/`의 앱은 MediaPipe Face Landmarker로 전면 카메라 영상을 추적해 블렌드셰이프 52개, 랜드마크 478개, 머리 자세를 같은 프로토콜로 보낸다. 깊이 센서를 쓰지 않으므로 랜드마크의 3D 위치는 근삿값이다.

1. 폰 브라우저에서 https://github.com/KGowl/facial-more/releases/tag/android-latest 를 열어 `FacialMore.apk`를 받는다.
2. 받은 파일을 열어 설치한다(처음에는 브라우저의 "출처를 알 수 없는 앱 설치"를 허용해야 한다).
3. 앱을 실행해 카메라 권한을 허용하고, 화면에 표시된 IP로 PC에서 접속한다: `python -m facialmore --host <폰 IP> view`

`android/`를 수정해 푸시하면 GitHub Actions가 새 APK를 같은 주소에 다시 올린다.

## 아이폰 앱 설치 (Mac 없이)

1. GitHub Actions의 **iOS build** 워크플로 실행 결과에서 `FacialMore-ipa` 아티팩트를 내려받아 압축을 푼다.
2. PC에 Apple 사이트 배포판 iTunes(Microsoft Store 버전 아님)와 Sideloadly를 설치한다.
3. 아이폰을 USB로 연결하고 Sideloadly에서 `FacialMore.ipa`를 Apple ID로 서명·설치한다.
4. 아이폰: 설정 → 일반 → VPN 및 기기 관리에서 개발자 앱 신뢰, 설정 → 개인정보 보호 및 보안 → 개발자 모드 켜기.
5. 앱을 실행해 카메라와 로컬 네트워크 권한을 허용하고, 화면에 표시된 IP로 PC에서 접속한다.

무료 Apple ID로 서명한 앱은 7일 뒤 만료되므로 같은 방법으로 다시 설치해야 한다.
