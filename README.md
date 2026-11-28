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

## 아이폰 앱 설치 (Mac 없이)

1. GitHub Actions의 **iOS build** 워크플로 실행 결과에서 `FacialMore-ipa` 아티팩트를 내려받아 압축을 푼다.
2. PC에 Apple 사이트 배포판 iTunes(Microsoft Store 버전 아님)와 Sideloadly를 설치한다.
3. 아이폰을 USB로 연결하고 Sideloadly에서 `FacialMore.ipa`를 Apple ID로 서명·설치한다.
4. 아이폰: 설정 → 일반 → VPN 및 기기 관리에서 개발자 앱 신뢰, 설정 → 개인정보 보호 및 보안 → 개발자 모드 켜기.
5. 앱을 실행해 카메라와 로컬 네트워크 권한을 허용하고, 화면에 표시된 IP로 PC에서 접속한다.

무료 Apple ID로 서명한 앱은 7일 뒤 만료되므로 같은 방법으로 다시 설치해야 한다.
