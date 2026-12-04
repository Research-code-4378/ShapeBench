from environments.base_reward import BaseReward
from ._cca_reward_common import FAIL_REWARD, CD_MIN_SOFT, cd_floor, solve_alpha_for_cl, save_reward_json

POINTS = [{"name": "cruise", "cl_target": 0.20, "velocity": 50.0, "altitude_m": 500.0}]


class CcaMaxLdCl1PtReward(BaseReward):
    """Maximize L/D at target CL (single condition)."""

    def __init__(self, cl_target=0.20, velocity=50.0, altitude_m=500.0, w_cl=10.0, bisect_iters=8, **kwargs):
        self.cl_target = float(cl_target)
        self.velocity = float(velocity)
        self.altitude_m = float(altitude_m)
        self.w_cl = float(w_cl)
        self.bisect_iters = int(bisect_iters)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--cl_target", type=float, default=0.20)
        parser.add_argument("--velocity", type=float, default=50.0)
        parser.add_argument("--altitude_m", type=float, default=500.0)
        parser.add_argument("--w_cl", type=float, default=10.0)
        parser.add_argument("--bisect_iters", type=int, default=8)

    def evaluate(self, run_sim, design_path: str, case_dir: str) -> tuple:
        try:
            alpha, raw = solve_alpha_for_cl(
                run_sim, design_path, case_dir,
                velocity=self.velocity, altitude_m=self.altitude_m,
                cl_target=self.cl_target, bisect_iters=self.bisect_iters,
                tag="max_ld_cl_1pt",
            )
            cl = float(raw.get("CL", 0.0))
            cd = cd_floor(float(raw.get("CD", 0.0)), CD_MIN_SOFT)
            ld = cl / cd if cd > 0 else 0.0
            reward = ld - self.w_cl * (cl - self.cl_target) ** 2
            save_reward_json(case_dir, {"reward": reward, "alpha_solved": alpha, "CL": cl, "CD": cd, "L_D": ld, "CL_target": self.cl_target})
            return reward, {
                "metrics": {"alpha_solved": alpha, "CL": cl, "CD": cd, "L_D": ld, "CL_target": self.cl_target, "reward": reward},
                "images": raw.get("images", []),
                "feedback": f"alpha={alpha:.3f} CL={cl:.4f} L/D={ld:.3f}",
            }
        except Exception as e:
            print(f"[cca_max_ld_cl_1pt] FAILED: {e}")
            return float(FAIL_REWARD), {"metrics": {"reward": FAIL_REWARD}, "images": [], "feedback": "Simulation failed."}
