from environments.base_reward import BaseReward
from ._cca_reward_common import FAIL_REWARD, CD_MIN_SOFT, cd_floor, solve_alpha_for_cl, weighted_mean, save_reward_json

POINTS = [{'name': 'c1', 'cl_target': 0.206, 'velocity': 58.0, 'altitude_m': 400.0, 'weight': 0.35}, {'name': 'c2', 'cl_target': 0.22, 'velocity': 56.0, 'altitude_m': 500.0, 'weight': 0.2}, {'name': 'c3', 'cl_target': 0.206, 'velocity': 54.0, 'altitude_m': 800.0, 'weight': 0.15}, {'name': 'c4', 'cl_target': 0.23, 'velocity': 52.0, 'altitude_m': 700.0, 'weight': 0.2}, {'name': 'c5', 'cl_target': 0.206, 'velocity': 60.0, 'altitude_m': 300.0, 'weight': 0.1}]


class CcaCase6CdWeightedReward(BaseReward):
    """Case-6 style multi-condition CD objective."""

    def __init__(self, bisect_iters=8, **kwargs):
        self.bisect_iters = int(bisect_iters)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--bisect_iters", type=int, default=8)

    def evaluate(self, run_sim, design_path: str, case_dir: str) -> tuple:
        try:
            cds, ws, rows, images = [], [], [], []
            for i, p in enumerate(POINTS):
                alpha, raw = solve_alpha_for_cl(
                    run_sim, design_path, case_dir,
                    velocity=p["velocity"], altitude_m=p["altitude_m"],
                    cl_target=p["cl_target"], bisect_iters=self.bisect_iters,
                    tag=f"case6_pt{i}_{p['name']}",
                )
                cd = cd_floor(float(raw.get("CD", 0.0)), CD_MIN_SOFT)
                cds.append(cd)
                ws.append(float(p["weight"]))
                rows.append({"name": p["name"], "alpha_solved": alpha, "CD": cd, "CL": float(raw.get("CL", 0.0))})
                if i == 0:
                    images = raw.get("images", [])

            mean_cd = weighted_mean(cds, ws)
            reward = -mean_cd
            save_reward_json(case_dir, {"reward": reward, "mean_CD": mean_cd, "points": rows})
            return reward, {
                "metrics": {"mean_CD": mean_cd, "reward": reward},
                "images": images,
                "feedback": f"case6 mean CD={mean_cd:.6f}",
            }
        except Exception as e:
            print(f"[CcaCase6CdWeightedReward] FAILED: {e}")
            return float(FAIL_REWARD), {"metrics": {"reward": FAIL_REWARD}, "images": [], "feedback": "Simulation failed."}
