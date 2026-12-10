"""Run every course script and report which ones pass.

Usage (from the Embeddings-Course folder):
    python tools/run_all.py            # all scripts
    python tools/run_all.py ch05 ch06  # only scripts whose names start with these prefixes
"""
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / "code"
prefixes = sys.argv[1:]
scripts = sorted(p for p in CODE.glob("ch*.py")
                 if not p.name.startswith("ch11_embedding_server")      # imported by the load test
                 and (not prefixes or p.name.startswith(tuple(prefixes))))
env = {**os.environ, "TQDM_DISABLE": "1", "TRANSFORMERS_VERBOSITY": "error",
       "HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONWARNINGS": "ignore"}

failed = []
for script in scripts:
    t = time.perf_counter()
    result = subprocess.run([sys.executable, script.name], cwd=CODE, env=env,
                            capture_output=True, text=True)
    status = "PASS" if result.returncode == 0 else "FAIL"
    print(f"{status}  {script.name:45s} {time.perf_counter() - t:6.1f}s")
    if result.returncode != 0:
        failed.append(script.name)
        print(result.stderr[-2000:])

print(f"\n{len(scripts) - len(failed)}/{len(scripts)} scripts passed.")
sys.exit(1 if failed else 0)
