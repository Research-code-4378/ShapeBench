#!/usr/bin/env python3
"""
Check status, convergence, and cost for all cases found in run_result.json files
under a given designs directory.

Usage:
    python scripts/check_status.py <designs_dir>

Example:
    python scripts/check_status.py runs/convergance_CCA

Reads every design_*/run_result.json, fetches each case from Flow360, and reports:
  - Status (running / completed / diverged / error / pending / ...)
  - Elapsed time and compute cost
  - Current step progress
  - Convergence assessment: std-dev of CD and CL over the last 10% of steps
  - Final averaged CD / CL / CMy
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
import flow360 as fl

load_dotenv()
fl.configure(apikey=os.getenv("flow360_api_key"))

# Status categories
TERMINAL_OK   = {"COMPLETED"}
TERMINAL_BAD  = {"DIVERGED", "ERROR", "DELETED", "STOPPED"}
RUNNING_STATES = {"RUNNING", "QUEUED", "PENDING", "SUBMITTED", "PREPROCESSING", "GENERATING"}


def convergence_assessment(case):
    """
    Pull total_forces time history and compute std-dev of CD and CL
    over the last 10% of pseudo-steps as a convergence metric.
    Returns dict with keys: cd_mean, cd_std, cl_mean, cl_std, steps_total, converged_estimate
    """
    try:
        df = case.results.total_forces.as_dataframe()
        n = max(1, len(df) // 10)
        tail = df.tail(n)
        cd_std = float(tail["CD"].std())
        cl_std = float(tail["CL"].std())
        cd_mean = float(tail["CD"].mean())
        cl_mean = float(tail["CL"].mean())
        steps = int(df["pseudo_step"].max()) if "pseudo_step" in df.columns else len(df)
        # Heuristic: converged if CD std < 0.001 and CL std < 0.005 over last 10%
        converged = cd_std < 0.001 and cl_std < 0.005
        return {
            "cd_mean": round(cd_mean, 6),
            "cd_std":  round(cd_std, 8),
            "cl_mean": round(cl_mean, 6),
            "cl_std":  round(cl_std, 8),
            "steps_total": steps,
            "converged_estimate": converged,
        }
    except Exception as e:
        return {"error": str(e)}


def check_case(case_id, job_name):
    case = fl.Case.from_cloud(case_id)
    status_str = case.status.name  # e.g. "COMPLETED", "RUNNING", ...

    info = case.info
    elapsed_s    = getattr(info, "elapsedTimeInSeconds", None)
    compute_cost = getattr(info, "computeCost", None)
    progress     = getattr(info, "currentProgress", None)
    error_type   = getattr(info, "errorType", None)
    start_time   = getattr(info, "caseStartTime", None)
    finish_time  = getattr(info, "caseFinishTime", None)

    result = {
        "case_id":      case_id,
        "job_name":     job_name,
        "status":       status_str,
        "progress":     progress,
        "elapsed_s":    elapsed_s,
        "compute_cost": compute_cost,
        "start_time":   str(start_time) if start_time else None,
        "finish_time":  str(finish_time) if finish_time else None,
        "error_type":   error_type,
        "convergence":  None,
    }

    if status_str in TERMINAL_OK:
        result["convergence"] = convergence_assessment(case)

    return result


def emoji(status):
    if status in TERMINAL_OK:     return "✅"
    if status in TERMINAL_BAD:    return "❌"
    if status in RUNNING_STATES:  return "⏳"
    return "❓"


def print_report(results):
    print("\n" + "=" * 90)
    print(f"{'Design':<18} {'Status':<14} {'Progress':>9} {'Elapsed':>9} {'Cost':>8}  {'CD':>9}  {'CL':>9}  {'Converged?':>11}")
    print("-" * 90)
    for r in results:
        icon    = emoji(r["status"])
        elapsed = f"{r['elapsed_s']:.0f}s" if r["elapsed_s"] else "—"
        cost    = f"{r['compute_cost']:.3f}" if r["compute_cost"] else "—"
        prog    = f"{r['progress']}%" if r["progress"] is not None else "—"
        conv    = r.get("convergence") or {}
        cd      = f"{conv.get('cd_mean', '—'):.4f}" if "cd_mean" in conv else "—"
        cl      = f"{conv.get('cl_mean', '—'):.4f}" if "cl_mean" in conv else "—"
        conv_ok = ("✅ yes" if conv.get("converged_estimate") else "⚠️  no") if "converged_estimate" in conv else "—"
        print(f"{icon} {r['job_name']:<16} {r['status']:<14} {prog:>9} {elapsed:>9} {cost:>8}  {cd:>9}  {cl:>9}  {conv_ok:>11}")
    print("=" * 90)

    # Detail any errors
    bad = [r for r in results if r["status"] in TERMINAL_BAD]
    if bad:
        print("\nFailed cases:")
        for r in bad:
            print(f"  ❌ {r['job_name']} ({r['case_id']}): {r['error_type']}")

    still_running = [r for r in results if r["status"] in RUNNING_STATES]
    if still_running:
        print(f"\n⏳ {len(still_running)} case(s) still running.")


def main():
    parser = argparse.ArgumentParser(description="Check Flow360 case status and convergence")
    parser.add_argument("designs_dir", help="Directory containing design_* folders with run_result.json")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    designs_dir  = Path(args.designs_dir)
    if not designs_dir.is_absolute():
        designs_dir = project_root / designs_dir

    result_files = sorted(designs_dir.glob("design_*/run_result.json"))
    if not result_files:
        print(f"No run_result.json files found under {designs_dir}")
        return 1

    print(f"Checking {len(result_files)} design(s) under {designs_dir.name}...")

    all_results = []
    for rf in result_files:
        data = json.loads(rf.read_text())
        job_name = data.get("job_name", rf.parent.name)
        for c in data.get("cases", []):
            case_id = c["case_id"]
            print(f"  Fetching {job_name} ({case_id[:16]}...)", end="\r")
            result = check_case(case_id, job_name)
            all_results.append(result)

    print_report(all_results)

    # Save full report JSON next to the designs dir
    report_path = designs_dir / "status_report.json"
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "cases": all_results,
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nFull report saved to: {report_path.relative_to(project_root)}\n")


if __name__ == "__main__":
    exit(main())
