# 자율주차 RL 학습 기록 · 학습 코드

최종 시스템(이동 n3_nav + 주차 d2_park)을 만든 과정과 학습 코드예요. 실행 가능한 최종 시스템은 `parking-rl-github`에 따로 있어요.

- 작성: 주아 · 개발 기간: 2026-11-04 ~ 2026-12-02

## 들어 있는 것
| 경로 | 내용 |
|---|---|
| `history/WORKLOG.md` | 날짜별로 바꾼 것(보상, 관찰, 커리큘럼, 쉴드, 인계 등), 이유, 결과 |
| `history/CHANGES_간단정리.md` | 단계별 변경 요약 |
| `configs/config_*.yaml` | 단계별 학습 설정. 실험 순서: 주차 lot* → a* → b* → c1par, 이동 n1 → n4. 두 파일을 비교하면 어디를 고쳤는지 보여요 (예: `diff configs/config_b5par.yaml configs/config_c1par.yaml`) |
| `models/*/config.yaml`, `args.yaml` | 각 모델(n3_nav, b5_T, c1_T, c1_par, par_best_159x)을 학습할 때 실제로 쓴 설정과 명령 인자. 모델 파일은 없어요 |
| `train.py` | 초기 주차 학습 |
| `train_nav.py` | 이동·주차 공용 학습 (n3_nav) |
| `train_T_anchor.py` | T자 선생 c1_T (b5_T에서 시작, 원래 정책에 묶어 두고 미세조정) |
| `train_par_anchor.py` | 평행 선생 c1_par (par_best_159x에서 시작) |
| `distill.py` | 두 선생 → 하나의 주차 모델 d2_park (DAgger 5라운드) |
| `algo_compare.py`, `algo_compare_plot.py` | PPO / SAC / SAC+HER 학습 곡선 비교 (T자) |

## 돌려 보려면
이 코드는 시뮬레이터(`parking_rl/`)가 필요해요. `parking-rl-github` 폴더에 이 폴더의 `.py`와 `configs/` 안의 yaml을 최상위로 복사해서 실행하세요. 예:
```bash
python train_nav.py --config config_n3.yaml --run-name my_nav --env lot --task to_zone
python algo_compare.py
```
선생 학습과 증류는 시작 모델(b5_T, par_best_159x, c1_T, c1_par) 파일이 필요해서 이 묶음만으로는 다시 돌릴 수 없어요.

---
개발 도구: Claude Code(AI)를 보조로 사용했어요.
