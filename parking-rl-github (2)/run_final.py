"""최종 시스템 실행: 이동 n3_nav -> 인계 구역(칸 중심 1 m 원) -> 주차 d2_park.
full_demo.py를 최종 설정으로 부르는 바로가기예요.

    python run_final.py --scene perp --render --episodes 5          # T자 보기
    python run_final.py --scene parallel --boxes --render           # 평행 + 모르는 상자
    python run_final.py --scene perp --episodes 100                 # 화면 없이 성공률 (시드 30000부터)
    python run_final.py --nav-only --scene perp                     # 이동 모델 n3_nav만 (학습 장면: 상자 1-3개, 인계 지점까지)
    python run_final.py --park-only --scene parallel                # 주차 모델 d2_park만 (인계 지점 근처 출발)
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--scene", choices=["perp", "parallel"], required=True)
ap.add_argument("--boxes", action="store_true", help="지도에 없는 상자 (이동 중 보이면 재계획)")
ap.add_argument("--episodes", type=int, default=5)
ap.add_argument("--seed", type=int, default=30000)
ap.add_argument("--render", action="store_true")
ap.add_argument("--fps", type=int, default=5)
g = ap.add_mutually_exclusive_group()
g.add_argument("--nav-only", action="store_true")
g.add_argument("--park-only", action="store_true")
a = ap.parse_args()
diff = "1.0" if a.scene == "perp" else "0.825"
if a.nav_only:
    argv = ["eval_nav.py", "--model", "models/n3_nav/final.zip", "--env", "lot", "--task", "to_zone", "--shield",
            "--difficulty", "0.6", "--episodes", str(a.episodes), "--seed", str(a.seed)]   # n3 학습 장면 그대로 (상자 1-3개)
    import eval_nav as mod
elif a.park_only:
    argv = ["eval_nav.py", "--model", "models/d2_park/model.zip", "--env", "lot", "--scene", a.scene, "--difficulty", diff,
            "--shield", "--episodes", str(a.episodes), "--seed", str(a.seed)]
    if a.scene == "perp":
        argv += ["--config", "models/b5_T/config.yaml"]   # T자 단독 평가 장면(상자 50% 판에 1-2개) - 설정 파일만
    import eval_nav as mod
else:
    argv = ["full_demo.py", "--scene", a.scene, "--replan-fallback", "--zone", "--zone-slot-r", "1", "--zone-slot-d", "1",
            "--park", "models/d2_park/model.zip", "--episodes", str(a.episodes), "--seed", str(a.seed)]
    if a.boxes:
        argv.append("--boxes")
    import full_demo as mod
if a.render:
    argv += ["--render", "--fps", str(a.fps)]
sys.argv = argv
mod.main()
