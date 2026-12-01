<div align="center">

# d405eval

**로봇 툴 끝에 다는 Intel RealSense D405, 몇 cm에 달아야 점군이 가장 잘 모일까?**

카메라 장착 거리를 감이 아니라 **실측 수치**로 정하기 위한 근거리 depth / point-cloud 품질 평가 도구

[![CI](https://github.com/WholeLottaYong/d405-close-range-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/WholeLottaYong/d405-close-range-eval/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10–3.12-3776AB?logo=python&logoColor=white)
![RealSense](https://img.shields.io/badge/Intel%20RealSense-D405-0071C5?logo=intel&logoColor=white)
![Qt](https://img.shields.io/badge/PySide6-desktop%20app-41CD52?logo=qt&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## 왜 만들었나

로봇 엔드이펙터의 툴(석션 팁) 위에 D405를 올려, **툴 끝 바로 앞의 표면을 점군으로 인식**해야 했습니다.
카메라를 어디에 달지에 따라 기구 설계가 바뀌는데, 후보 범위는 **툴 끝까지 120 ~ 230 mm**.

이 범위에서는 서로 반대 방향으로 움직이는 요소들이 맞물립니다.

| 가까이 달면 (120 mm) | 멀리 달면 (230 mm) |
|---|---|
| ✅ depth 노이즈 ↓, 점 밀도 ↑ | ✅ 시야(FOV) ↑ — 주변 맥락이 보임 |
| ❌ 시야가 좁고, 툴이 화면을 더 많이 가림 | ❌ 노이즈가 Z²로 증가, 점 밀도 ↓ |
| ❌ 최소 측정 거리(min-Z)에 근접 | ❌ 기구가 길어지고 진동에 취약 |

데이터시트 한 줄("ideal range 7–50 cm")로는 이 판단을 내릴 수 없어서, **툴 끝 주변의 점군 품질을 실시간으로 보고 기록하는 데스크톱 앱**을 만들었습니다.

<p align="center"><img src="docs/app.png" alt="D405 Mount Lab: live color and depth, real-time 3D point cloud, tool-tip ROI metrics and per-distance comparison in one window" width="100%"></p>
<p align="center"><sub><b>D405 Mount Lab</b> — 컬러·depth(좌) · 실시간 3D 점군과 ROI 강조(중앙) · 장착 거리별 비교(하단) · 실시간 지표와 판정(우)</sub></p>

## 이론으로 먼저 본 후보 구간

<p align="center"><img src="docs/theory.png" alt="Theoretical depth noise, lateral resolution and field of view of the D405 versus depth" width="100%"></p>

스테레오 카메라의 기본 관계식 (f: 초점거리[px], b: 베이스라인 18 mm, σ<sub>d</sub>: 서브픽셀 정밀도 ≈ 0.08 px)

| 관계 | 식 | 의미 |
|---|---|---|
| depth 노이즈 | σ<sub>z</sub> = z² · σ<sub>d</sub> / (f · b) | 거리의 **제곱**에 비례 |
| 최소 측정 거리 | z<sub>min</sub> = f · b / d<sub>max</sub> (d<sub>max</sub> = 126 px) | 해상도가 높을수록 **멀어짐** |
| 픽셀 하나의 크기 | z / f [mm/px] | 점 간격 = 표면 해상도 |

| 장착 거리 | σ<sub>z</sub> 848×480 | σ<sub>z</sub> 1280×720 | mm/px 848 | mm/px 1280 | FOV (W×H) |
|---:|---:|---:|---:|---:|---:|
| 120 mm | 0.15 mm | 0.10 mm | 0.28 | 0.19 | 237 × 134 mm |
| 150 mm | 0.23 mm | 0.15 mm | 0.35 | 0.23 | 296 × 168 mm |
| 180 mm | 0.34 mm | 0.22 mm | 0.42 | 0.28 | 356 × 201 mm |
| 230 mm | 0.55 mm | 0.36 mm | 0.54 | 0.36 | 454 × 257 mm |

> 1280×720의 min-Z는 약 93 mm, 848×480은 약 61 mm로 후보 구간 전체가 두 해상도 모두에서 측정 가능합니다.
> 다만 D405는 **적외선 패턴 프로젝터가 없는 패시브 스테레오**라, 실제 품질은 표면 텍스처와 조명에 크게 좌우됩니다. 그래서 이론값만으로 끝내지 않고 실측합니다.

## 무엇을 하나

```mermaid
flowchart LR
    CAM["D405<br/>depth + color"] --> ALIGN["color→depth<br/>정렬"]
    ALIGN --> BUF["프레임 버퍼<br/>(N frames)"]
    BUF --> ROI["툴 끝 ROI<br/>실제 20×20 mm"]
    ROI --> MET["fill · 시간노이즈<br/>평면RMS · 밀도"]
    ALIGN --> PCD["OpenGL<br/>실시간 점군"]
    MET --> UI["2D 패널"]
    MET --> SNAP["스냅샷<br/>CSV · PLY · PNG"]
    SNAP --> PLOT["d405-analyze<br/>거리별 리포트"]
```

| 명령 | 하는 일 |
|---|---|
| `d405-live` | **D405 Mount Lab 앱.** 컬러·depth·3D 점군·지표·추이·거리별 비교를 한 창에. 툴 끝을 클릭하면 그 주변 ROI의 품질이 실시간으로 갱신되고, 스냅샷이 거리별로 쌓임 |
| `d405-sweep` | 평판 타깃을 50 → 300 mm로 옮기며 **가이드에 따라 단계별 캡처** (N프레임 평균) |
| `d405-analyze` | 이론 곡선(`theory`), 측정 CSV → 거리별 그래프 + 마크다운 표(`results`) |
| `d405-info` | 연결된 장치, 펌웨어, USB 링크, 지원 depth 모드 출력 |

### 품질 지표

| 지표 | 정의 | 읽는 법 |
|---|---|---|
| **fill %** | ROI 픽셀 중 시간 창의 50 % 이상에서 depth가 나온 비율 | 점군의 **구멍** — 95 % 이상 목표 |
| **temporal std** | 픽셀별 N프레임 표준편차의 중앙값 | 점이 **떨리는** 정도 — 0.5 mm 미만 목표 |
| **plane RMS** | ROI 점(시간 평균)에 최소자승 평면을 맞춘 잔차 | 평판 타깃에서의 **표면 거칠기** |
| **tilt** | 피팅 평면 법선과 광축 사이 각 | 타깃이 정면을 보는지 확인용 |
| **density** | ROI 유효 점 수 / ROI 실면적 [pts/cm²] | 표면을 얼마나 **촘촘히** 덮는가 |

## 설계에서 신경 쓴 점

- **ROI를 픽셀이 아니라 실제 크기(mm)로 고정.** 거리가 바뀌어도 항상 같은 물리 면적(기본 20×20 mm)을 평가하므로, 장착 거리끼리 공정하게 비교됩니다. ROI 중심 depth로 매 프레임 픽셀 크기를 다시 계산합니다.
- **공간 노이즈와 시간 노이즈를 분리.** 평면 피팅은 시간 평균 위에서 하고, 떨림은 픽셀별 표준편차로 따로 봅니다.
- **USB 2 / USB 3 자동 대응.** 같은 코드가 링크에 맞춰 가능한 최고 fps를 고릅니다 (USB 2: 848×480@10, 1280×720@5).
- **UI와 카메라 처리를 분리.** 프레임 수신·정렬·지표·점군 계산은 별도 스레드(`QThread`)에서 하고, UI는 결과만 그려서 10 fps 스트림에서도 조작이 끊기지 않습니다. 스냅샷 파일 쓰기도 카메라 스레드에서 처리합니다.
- **측정 실수 방지.** 입력 칸은 포커스가 있을 때만 휠이 먹어, 패널을 스크롤하다 장착 거리 라벨이 바뀌는 일이 없습니다.
- **원본 vs 후처리 비교.** `F` 키로 RealSense spatial + temporal 필터를 켜고 꺼서 차이를 바로 확인합니다.
- **계측 로직은 카메라 없이 테스트.** `metrics.py`는 numpy만 의존하며, 합성 평면(정면, 20° 기울기, 노이즈, 구멍)으로 지표가 알려진 정답을 복원하는지 CI에서 검증합니다.

## 빠른 시작

```powershell
# Python 3.10–3.12 (pyrealsense2 휠 기준) · uv 권장
git clone https://github.com/WholeLottaYong/d405-close-range-eval.git
cd d405-close-range-eval
uv sync

uv run d405-live                     # D405 Mount Lab 앱 (기본 848x480)
uv run d405-live --res 1280          # 1280x720
uv run d405-info                     # 장치 / USB 링크 / 지원 모드 확인
uv run d405-sweep --tag textured     # 평판 거리 스윕 (OpenCV 창)
uv run d405-analyze theory           # docs/theory.png 재생성
uv run d405-analyze results captures/session_*/snapshots.csv --out report.png
```

### D405 Mount Lab 사용법

| 화면 | 기능 |
|---|---|
| **COLOR / DEPTH** (좌) | 좌클릭 = 그 지점(툴 끝)을 ROI 중심으로 · 우클릭 = 화면 중앙으로 |
| **3D 점군** (중앙) | 왼쪽 드래그 회전 · 휠 줌 · 가운데 드래그 이동. ROI 점은 초록, 원점 축 = 카메라 |
| **실시간 추이** 탭 | ROI fill / 시간 노이즈의 시간 그래프 + 판정 기준선 |
| **거리별 비교** 탭 | 스냅샷을 장착 거리별로 모아 fill · 노이즈 · 밀도 비교 (점 = 개별, 선 = 평균) |
| **스냅샷 기록** 탭 | 저장한 측정값 표 |
| **측정 조건** (우) | 장착 거리 라벨 · ROI 실제 크기 · 시간 창 · 후처리 필터 |
| **판정 기준** (우) | fill ≥ / 시간 노이즈 < 기준 — 배지와 그래프 기준선에 바로 반영 |
| **버튼** | 스냅샷 저장 · 리포트 저장(PNG) · 폴더 열기 · CSV 불러오기(이어서 기록) · 새 세션 |

단축키: `Space` 스냅샷 · `F` 필터 토글 · `R` 3D 시점 초기화.
세션마다 `captures/session_<시각>/` 에 `snapshots.csv`, 스냅샷별 `.ply`(전체 해상도 점군, 미터 단위) · `.png` 가 저장됩니다.

## 실험 절차

1. **기준선 (`d405-sweep`)** — 무늬 있는 평판과 무지 흰 판을 각각 50 → 300 mm로 스윕해, 텍스처 의존성과 거리별 노이즈 곡선을 확보합니다.
2. **실장 조건 (`d405-live`)** — 카메라를 툴 위 후보 위치(120 · 150 · 180 · 230 mm)에 고정하고, 실제 대상 앞에서 툴 끝을 ROI로 지정해 위치마다 스냅샷을 3장 이상 남깁니다.
3. **판정 (거리별 비교 탭 / 리포트)** — fill ≥ 95 %, 시간 노이즈 < 0.5 mm를 만족하는 구간 중 **시야가 가장 넓은 거리**를 장착 위치로 선택합니다.

## 결과

> 🚧 실측 진행 중 — 장착 거리별 리포트와 점군 스냅샷을 이 자리에 추가합니다.

## 구조

```
src/d405eval/
├── camera.py    # 파이프라인 시작(USB2/3 자동 fps), 장치 정보
├── metrics.py   # ROI 지표 · 이론식 (numpy only, 단위 테스트 대상)
├── app.py       # D405 Mount Lab (PySide6 + pyqtgraph OpenGL, 카메라 스레드 분리)
├── sweep.py     # 가이드형 거리 스윕
├── analyze.py   # 이론 곡선 / 측정 리포트 그래프
└── viz.py       # depth 컬러맵, 오버레이 텍스트
tests/test_metrics.py   # 합성 평면으로 지표 검증
```

## 환경

- Intel RealSense D405 (FW 5.17), Windows 11, Python 3.12
- pyrealsense2 2.59 · PySide6 · pyqtgraph (OpenGL) · OpenCV · NumPy · Matplotlib

## License

[MIT](LICENSE)
