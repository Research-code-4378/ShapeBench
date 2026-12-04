from environments.base_reward import BaseReward
from ._cca_reward_common import FAIL_REWARD, CD_MIN_SOFT, cd_floor, solve_alpha_for_cl, save_reward_json

POINTS = [
    {"name": "c1", "cl_target": 0.206, "velocity": 58.0, "altitude_m": 400.0},
    {"name": "c2", "cl_target": 0.220, "velocity": 56.0, "altitude_m": 500.0},
    {"name": "c3", "cl_target": 0.206, "velocity": 54.0, "altitude_m": 800.0},
    {"name": "c4", "cl_target": 0.230, "velocity": 52.0, "altitude_m": 700.0},
    {"name": "c5", "cl_target": 0.206, "velocity": 60.0, "altitude_m": 300.0},
]


class CcaCase6LdUniformReward(BaseReward):
    """Case-6 style objective maximizing mean L/D across 5 conditions."""

    def __init__(self, bisect_iters=8, **kwargs):
        self.bisect_iters = int(bisect_iters)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--bisect_iters", type=int, default=8)

    def evaluate(self, run_sim, design_path: str, case_dir: str) -> tuple:
        try:
            lds, rows, images = [], [], []
            for i, p in enumerate(POINTS):
                alpha, raw = solve_alpha_for_cl(
                    run_sim, design_path, case_dir,
                    velocity=p["velocity"], altitude_m=p["altitude_m"],
                    cl_target=p["cl_target"], bisect_iters=self.bisect_iters,
                    tag=f"case6ld_pt{i}_{p['name']}",
                )
                cl = float(raw.get("CL", 0.0))
                cd = cd_floor(float(raw.get("CD", 0.0)), CD_MIN_SOFT)
                ld = cl / cd if cd > 0 else 0.0
                lds.append(ld)
                rows.append({"name": p["name"], "alpha_solved": alpha, "L_D": ld, "CL": cl, "CD": cd})
                if i == 0:
                    images = raw.get("images", [])

            mean_ld = float(sum(lds) / len(lds))
            reward = mean_ld
            save_reward_json(case_dir, {"reward": reward, "mean_L_D": mean_ld, "points": rows})
            return reward, {
                "metrics": {"mean_L_D": mean_ld, "reward": reward},
                "images": images,
                "feedback": f"case6 mean L/D={mean_ld:.3f}",
            }
        except Exception as e:
            print(f"[cca_case6_ld_uniform] FAILED: {e}")
            return float(FAIL_REWARD), {"metrics": {"reward": FAIL_REWARD}, "images": [], "feedback": "Simulation failed."}
