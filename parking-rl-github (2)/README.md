# 센서 기반 강화학습 자율주차 (T자 · 평행)

라이다 광선만 보고 좁은 칸에 T자·평행 주차하는 소형 차량 자율주차 시스템이에요. 이동은 경로를 따라가는 RL 모델, 주차는 T자·평행을 하나로 합친(증류) RL 모델이 맡아요.

- 작성: 주아
- 개발 기간: 2026-11-04 ~ 2026-12-02
- 알고리즘: SAC + HER (stable-baselines3), 증류(DAgger), 도메인 랜덤화, 광선 기반 쉴드

## 구조
```
목표 칸 선택
   → Hybrid A* 경로점 (모르는 상자가 보이면 재계획)
   → 이동 RL  n3_nav  : 경로점을 따라 통로/차선 주행
   → 인계 구역 (칸 중심 반경 1 m 원, 칸을 지나 원을 나가기 직전 정지, 방향 ±20°)
   → 주차 RL  d2_park : T자·평행 하나의 모델 (칸 종류 입력 없음)
```

## 최종 성능 (100판, 쉴드 켬, 랜덤 차, 성공 = 5 cm · 5° · 정지)
| | 상자 없음 | 지도에 없는 상자 있음 |
|---|---|---|
| T자 (이동 + 주차) | **96%** | **90%** |
| 평행 (이동 + 주차) | **93%** | **85%** |

주차 단독: T자 92%, 평행 91%. 자세한 결과와 출처는 `RESULTS.md`, `docs/`에 있어요.

## 1. 설치 (처음 한 번)
```bash
cd parking-rl-github
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu     # CPU로 충분해요 (GPU면 requirements.txt 주석 참고)
pip install -r requirements.txt
```
Windows: `python -m venv .venv` 다음 `.venv\Scripts\activate`

## 2. 실행
가장 쉬운 방법: `./run_demo.sh perp` (Windows: `run_demo.bat perp`). 처음 실행하면 .venv를 만들고 설치까지 해요. 상자를 넣으려면 `./run_demo.sh parallel --boxes`.

```bash
python run_final.py --scene perp --render                 # T자: 이동 → 인계 → 주차 보기 (5판)
python run_final.py --scene parallel --render             # 평행
python run_final.py --scene parallel --boxes --render     # 모르는 상자 넣기 (보이면 재계획)
python run_final.py --scene perp --episodes 100           # 화면 없이 성공률 (시드 30000부터, 위 결과와 같은 조건)
python run_final.py --park-only --scene parallel --render # 주차 모델만 (인계 지점 근처 출발)
python run_final.py --nav-only --render                   # 이동 모델만 (학습 장면: 상자 1-3개)
```
- 다른 판: `--seed 30010`, 느리게/빠르게: `--fps 3` / `--fps 10`
- 화면: 파란 원 = 인계 구역, 주황 선 = 이동 경로, 검은 원 = 정지점, 초록 상자 = 목표 칸
- `run_final.py`는 `full_demo.py`(합침), `eval_nav.py`(단독)를 최종 설정으로 부르는 바로가기예요. 직접 쓰려면:
  `python full_demo.py --scene perp --replan-fallback --zone --zone-slot-r 1 --zone-slot-d 1 --park models/d2_park/model.zip --render`

## 3. 폴더
| 경로 | 내용 |
|---|---|
| `models/n3_nav/` | 이동 모델 (final.zip + config.yaml) |
| `models/d2_park/` | 주차 모델 (model.zip + config.yaml) |
| `models/b5_T/config.yaml` | T자 주차 단독 평가 장면 설정 (모델 아님) |
| `parking_rl/` | 시뮬레이터: 주차장, 광선 센서, 차 모델, Hybrid A*, 쉴드 |
| `run_final.py`, `full_demo.py`, `eval_nav.py`, `train_nav.py` | 실행 / 합침 / 단독 평가 / 모델 불러오기 |
| `RESULTS.md` | 최종 결과 정리 |
| `docs/` | 발표 흐름, 보상·증류·주행 로직 정확한 수치, 결과 원본(고전 방식 비교, 강건성, 알고리즘 비교, 합침 100판 원자료) |

## 참고
- 고전 방식(Pure Pursuit) 비교 코드는 포함하지 않았어요. 결과는 docs/results/baseline_vs_rl.md에 있어요.
- 유니티 등 다른 엔진으로 옮길 때는 별도 ONNX 패키지(입출력 명세 포함)를 쓰세요.

---
개발 도구: Claude Code(AI)를 보조로 사용했어요.
