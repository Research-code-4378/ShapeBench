"""
Run nTop to generate a design from input parameters.

Usage:
    python run_design.py <input.json> <ntop_file> <output_dir>
"""

import os, sys, json, subprocess, time, threading
from queue import Queue, Empty
from pathlib import Path
from dotenv import load_dotenv


def run_design(input_json: Path, ntop_file: Path, output_dir: Path):
    _here = Path(__file__).parent
    env_path = _here / ".env"
    if not env_path.exists():
        print(f"Error: {env_path} not found (copy .env.template)")
        sys.exit(1)

    load_dotenv(env_path)
    ntopcl_path = os.getenv("ntopcl_path")
    username    = os.getenv("ntop_username")
    password    = os.getenv("ntop_password")

    if not ntopcl_path:
        print("Error: ntopcl_path not set in .env"); sys.exit(1)
    if not username or not password:
        print("Error: ntop_username and ntop_password must be set in .env"); sys.exit(1)
    if not input_json.exists():
        print(f"Error: Input file not found: {input_json}"); sys.exit(1)
    if not ntop_file.exists():
        print(f"Error: nTop file not found: {ntop_file}"); sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    with open(input_json) as f:
        params = json.load(f)
    for param in params.get("inputs", []):
        if param.get("type") == "file_path":
            param["value"] = (output_dir.resolve() / param["value"]).as_posix()
            print(f"Output file: {param['value']}")

    modified_input = output_dir / "input.json"
    with open(modified_input, "w") as f:
        json.dump(params, f, indent=4)

    output_json = output_dir / "output.json"
    cmd = [ntopcl_path, "-u", username, "-w", password,
           "-v", "2", "-j", str(modified_input), "-o", str(output_json),
           str(ntop_file.resolve())]

    print(f"Running: {' '.join(cmd)}")
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    q: Queue = Queue()
    def reader():
        for line in iter(process.stdout.readline, ""):
            if line: q.put(line)
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()

    start = time.time()
    has_errors = False
    error_time = None
    while True:
        try:
            line = q.get(timeout=1)
            if line is None: break
            print(line, end="", flush=True)
            if "nTop exited with errors" in line:
                has_errors = True; error_time = time.time()
        except Empty:
            pass
        if error_time and time.time() - error_time > 5:
            print("\n[WARN] Process stuck after error, terminating..."); process.kill(); break
        if time.time() - start > 600:
            print("\n[WARN] 10-minute timeout reached, terminating..."); process.kill(); break

    process.wait()
    if process.returncode != 0 or has_errors:
        print(f"[FAIL] nTop execution failed (exit code: {process.returncode})"); sys.exit(1)
    print(f"[OK] Design generated in: {output_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python run_design.py <input.json> <ntop_file> <output_dir>")
        sys.exit(1)
    run_design(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
