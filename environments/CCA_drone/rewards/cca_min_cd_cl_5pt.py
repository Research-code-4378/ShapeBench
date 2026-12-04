from environments.base_reward import BaseReward
from ._cca_reward_common import FAIL_REWARD, CD_MIN_SOFT, cd_floor, solve_alpha_for_cl, weighted_mean, save_reward_json

POINTS = [{'name': 'pt1', 'cl_target': 0.18, 'velocity': 55.0, 'altitude_m': 500.0, 'weight': 0.2}, {'name': 'pt2', 'cl_target': 0.2, 'velocity': 50.0, 'altitude_m': 500.0, 'weight': 0.2}, {'name': 'pt3', 'cl_target': 0.22, 'velocity': 47.0, 'altitude_m': 700.0, 'weight': 0.2}, {'name': 'pt4', 'cl_target': 0.19, 'velocity': 60.0, 'altitude_m': 300.0, 'weight': 0.2}, {'name': 'pt5', 'cl_target': 0.24, 'velocity': 42.0, 'altitude_m': 1000.0, 'weight': 0.2}]


class CcaMinCdCl5PtReward(BaseReward):
    """Minimize weighted mean CD at CL targets (5 points)."""

    def __init__(self, w_cl=10.0, bisect_iters=8, **kwargs):
        self.w_cl = float(w_cl)
        self.bisect_iters = int(bisect_iters)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--w_cl", type=float, default=10.0)
        parser.add_argument("--bisect_iters", type=int, default=8)

    def evaluate(self, run_sim, design_path: str, case_dir: str) -> tuple:
        try:
            point_rewards, ws, rows, images = [], [], [], []
            for i, p in enumerate(POINTS):
                alpha, raw = solve_alpha_for_cl(
                    run_sim, design_path, case_dir,
                    velocity=p["velocity"], altitude_m=p["altitude_m"],
                    cl_target=p["cl_target"], bisect_iters=self.bisect_iters,
                    tag=f"pt{i}_{p['name']}",
                )
                cl = float(raw.get("CL", 0.0))
                cd = cd_floor(float(raw.get("CD", 0.0)), CD_MIN_SOFT)
                pr = -cd - self.w_cl * (cl - float(p["cl_target"])) ** 2
                point_rewards.append(pr)
                ws.append(float(p["weight"]))
                rows.append({"name": p["name"], "alpha_solved": alpha, "CL": cl, "CD": cd, "point_reward": pr})
                if i == 0:
                    images = raw.get("images", [])

            reward = weighted_mean(point_rewards, ws)
            save_reward_json(case_dir, {"reward": reward, "points": rows})
            return reward, {
                "metrics": {"reward": reward, "weighted_point_reward": reward},
                "images": images,
                "feedback": "weighted min-CD@CL complete",
            }
        except Exception as e:
            print(f"[CcaMinCdCl5PtReward] FAILED: {e}")
            return float(FAIL_REWARD), {"metrics": {"reward": FAIL_REWARD}, "images": [], "feedback": "Simulation failed."}
