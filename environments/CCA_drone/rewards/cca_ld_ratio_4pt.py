from environments.base_reward import BaseReward
from ._cca_reward_common import FAIL_REWARD, CD_MIN_SOFT, cd_floor, _run_with_flight, weighted_mean, save_reward_json

POINTS = [
    {"name": "cruise", "velocity": 50.0, "altitude_m": 500.0, "alpha": 4.0, "weight": 0.40},
    {"name": "climb", "velocity": 42.0, "altitude_m": 1000.0, "alpha": 6.0, "weight": 0.20},
    {"name": "dash", "velocity": 65.0, "altitude_m": 500.0, "alpha": 2.5, "weight": 0.20},
    {"name": "loiter", "velocity": 35.0, "altitude_m": 800.0, "alpha": 7.0, "weight": 0.20},
]


class CcaLdRatio4PtReward(BaseReward):
    """Weighted 4-point mission L/D objective."""

    def __init__(self, **kwargs):
        pass

    @staticmethod
    def add_args(parser):
        pass

    def evaluate(self, run_sim, design_path: str, case_dir: str) -> tuple:
        try:
            vals, ws, images, points = [], [], [], []
            for i, p in enumerate(POINTS):
                raw = _run_with_flight(
                    run_sim,
                    design_path,
                    case_dir,
                    velocity=p["velocity"],
                    altitude_m=p["altitude_m"],
                    alpha_deg=p["alpha"],
                    tag=f"pt{i}_{p['name']}",
                )
                cl = float(raw.get("CL", 0.0))
                cd = cd_floor(float(raw.get("CD", 0.0)), CD_MIN_SOFT)
                ld = cl / cd if cd > 0 else 0.0
                vals.append(ld)
                ws.append(float(p["weight"]))
                if i == 0:
                    images = raw.get("images", [])
                points.append({"name": p["name"], "L_D": ld, "CL": cl, "CD": cd})

            reward = weighted_mean(vals, ws)
            save_reward_json(case_dir, {"reward": reward, "points": points})
            return reward, {
                "metrics": {"mean_L_D": reward, "reward": reward},
                "images": images,
                "feedback": f"4-point weighted L/D={reward:.3f}",
            }
        except Exception as e:
            print(f"[cca_ld_ratio_4pt] FAILED: {e}")
            return float(FAIL_REWARD), {"metrics": {"reward": FAIL_REWARD}, "images": [], "feedback": "Simulation failed."}
