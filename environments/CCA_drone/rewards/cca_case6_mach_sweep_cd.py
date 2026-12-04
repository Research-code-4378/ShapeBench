from environments.base_reward import BaseReward
from ._cca_reward_common import FAIL_REWARD, CD_MIN_SOFT, cd_floor, solve_alpha_for_cl, save_reward_json

POINTS = [
    {"name": "m_low",  "cl_target": 0.20, "velocity": 40.0, "altitude_m": 300.0},
    {"name": "m_mid1", "cl_target": 0.20, "velocity": 48.0, "altitude_m": 300.0},
    {"name": "m_mid2", "cl_target": 0.20, "velocity": 56.0, "altitude_m": 300.0},
    {"name": "m_high", "cl_target": 0.20, "velocity": 64.0, "altitude_m": 300.0},
]


class CcaCase6MachSweepCdReward(BaseReward):
    """Case-6 variant: fixed-altitude speed sweep minimizing mean CD."""

    def __init__(self, bisect_iters=8, **kwargs):
        self.bisect_iters = int(bisect_iters)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--bisect_iters", type=int, default=8)

    def evaluate(self, run_sim, design_path: str, case_dir: str) -> tuple:
        try:
            cds, rows, images = [], [], []
            for i, p in enumerate(POINTS):
                alpha, raw = solve_alpha_for_cl(
                    run_sim, design_path, case_dir,
                    velocity=p["velocity"], altitude_m=p["altitude_m"],
                    cl_target=p["cl_target"], bisect_iters=self.bisect_iters,
                    tag=f"sweep_pt{i}_{p['name']}",
                )
                cd = cd_floor(float(raw.get("CD", 0.0)), CD_MIN_SOFT)
                cds.append(cd)
                rows.append({"name": p["name"], "alpha_solved": alpha, "CD": cd, "CL": float(raw.get("CL", 0.0))})
                if i == 0:
                    images = raw.get("images", [])

            mean_cd = float(sum(cds) / len(cds))
            reward = -mean_cd
            save_reward_json(case_dir, {"reward": reward, "mean_CD": mean_cd, "points": rows})
            return reward, {
                "metrics": {"mean_CD": mean_cd, "reward": reward},
                "images": images,
                "feedback": f"speed-sweep mean CD={mean_cd:.6f}",
            }
        except Exception as e:
            print(f"[cca_case6_mach_sweep_cd] FAILED: {e}")
            return float(FAIL_REWARD), {"metrics": {"reward": FAIL_REWARD}, "images": [], "feedback": "Simulation failed."}
