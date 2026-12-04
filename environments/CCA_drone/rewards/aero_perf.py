import json
import os

from environments.base_reward import BaseReward
from ._cca_reward_common import FAIL_REWARD, CD_MIN_SOFT, cd_floor


class AeroPerfReward(BaseReward):
    """Simple CCA baseline reward modes."""

    def __init__(self, mode="max_ld", lambda_cd=10.0, **kwargs):
        self.mode = mode
        self.lambda_cd = float(lambda_cd)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--reward_mode", type=str, default="max_ld", choices=["max_ld", "min_cd_cl"])
        parser.add_argument("--lambda_cd", type=float, default=10.0)

    def evaluate(self, run_sim, design_path: str, case_dir: str) -> tuple:
        try:
            raw = run_sim(design_path, case_dir)
            cl = float(raw.get("CL", 0.0))
            cd = cd_floor(float(raw.get("CD", 0.0)), CD_MIN_SOFT)
            ld = cl / cd if cd > 0 else 0.0
            alpha = float(raw.get("alpha_deg", 0.0))

            if self.mode == "max_ld":
                reward = ld
            elif self.mode == "min_cd_cl":
                reward = cl - self.lambda_cd * abs(cd)
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")

            metrics = {
                "CL": cl,
                "CD": cd,
                "L_D": ld,
                "alpha_deg": alpha,
                "reward": float(reward),
            }
            save_dir = raw.get("save_dir", os.path.join(case_dir, "save"))
            os.makedirs(save_dir, exist_ok=True)
            with open(os.path.join(save_dir, "results.json"), "w") as f:
                json.dump({**metrics, "mode": self.mode}, f, indent=2)

            return float(reward), {
                "metrics": metrics,
                "images": raw.get("images", []),
                "feedback": f"mode={self.mode} CL={cl:.4f} CD={cd:.6f} L/D={ld:.3f}",
            }
        except Exception as e:
            print(f"[aero_perf] FAILED: {e}")
            return float(FAIL_REWARD), {
                "metrics": {"reward": FAIL_REWARD},
                "images": [],
                "feedback": "Simulation failed.",
            }

    def get_prompt_blocks(self):
        return None
