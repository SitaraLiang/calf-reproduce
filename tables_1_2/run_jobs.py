import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "tables_3_4" / "CALF"
LOGS = HERE / "logs"
CHECKPOINTS = Path(os.environ.get("CALF_CHECKPOINTS", f"/tmp/{os.environ.get('USER', 'calf')}_calf_checkpoints"))


def run(job):
    log, done = LOGS / f"{job['id']}.log", LOGS / f"{job['id']}.done"
    if done.exists():
        return job["id"], "skipped"
    checkpoints = CHECKPOINTS / job["id"]
    start = time.time()
    epochs = int(re.search(r"--train_epochs (\d+)", job["cmd"]).group(1))
    slot = SLOTS.get()
    bar = tqdm(total=epochs, desc=job["id"], unit="ep", position=slot + 1, leave=False)
    with open(log, "w") as out:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        cmd = f"{job['cmd']} --checkpoints {checkpoints}/"
        proc = subprocess.Popen(cmd, shell=True, cwd=CODE, env=env, stdout=out, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(5)
            bar.update(log.read_text(errors="ignore").count("cost time") - bar.n)
        code = proc.returncode
    bar.close()
    SLOTS.put(slot)
    shutil.rmtree(checkpoints, ignore_errors=True)
    minutes = (time.time() - start) / 60
    if code == 0:
        done.write_text(f"{minutes:.1f} min\n")
        return job["id"], f"ok ({minutes:.1f} min)"
    return job["id"], f"FAILED with code {code}, see {log}"


parser = argparse.ArgumentParser()
parser.add_argument("jobs")
parser.add_argument("--parallel", type=int, default=1, help="jobs at once on the GPU")
options = parser.parse_args()

LOGS.mkdir(exist_ok=True)
(HERE / "results" / "raw").mkdir(parents=True, exist_ok=True)
jobs = [json.loads(line) for line in Path(options.jobs).read_text().splitlines() if line.strip()]
SLOTS = queue.Queue()
for slot in range(options.parallel):
    SLOTS.put(slot)
print(f"{len(jobs)} jobs, {options.parallel} at a time", flush=True)
total = tqdm(total=len(jobs), desc="all jobs", unit="job", position=0)
with ThreadPoolExecutor(options.parallel) as pool:
    for i, (job_id, status) in enumerate(pool.map(run, jobs), 1):
        tqdm.write(f"[{i}/{len(jobs)}] {job_id}: {status}")
        total.update(1)
total.close()
