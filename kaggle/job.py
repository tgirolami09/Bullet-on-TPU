#!/usr/bin/env python3
"""Run bullet-tpu jobs on Kaggle (CPU, GPU or TPU sessions) with the kaggle CLI.

The current working tree (tracked + staged files) is packed into the kernel script, built in
`/tmp` (so the session output only holds what the job writes to /kaggle/working) and every step
runs under a hard time budget so a stalled TPU start-up or a hung step cannot burn quota.

    python3 kaggle/job.py push   NAME --accel {cpu,gpu,tpu} [--dataset OWNER/SLUG ...]
                                     [--kernel-source OWNER/SLUG ...] [--budget SECONDS]
                                     [--step-timeout SECONDS] --cmd "shell command" [--cmd ...]
    python3 kaggle/job.py status NAME
    python3 kaggle/job.py wait   NAME [--poll SECONDS]
    python3 kaggle/job.py fetch  NAME DEST [--pattern REGEX]
    python3 kaggle/job.py log    NAME

Set KAGGLE_USERNAME to your Kaggle username. Commands run from the source root with `$OUT` (= /kaggle/working) and `$DATA` (the first .vf
file found under /kaggle/input) set.
"""

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time

USER = os.environ.get("KAGGLE_USERNAME") or sys.exit("Set KAGGLE_USERNAME to your Kaggle username")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RUNNER = r'''
import base64, io, os, signal, subprocess, sys, tarfile, threading, time
T0 = time.time()
BUDGET = float(os.environ.get("BUDGET", "__BUDGET__"))
STEP_TIMEOUT = float("__STEP_TIMEOUT__")
SRC = "/tmp/src"
OUT = "/kaggle/working"

def log(msg):
    print(f"[job {time.time() - T0:7.1f}s] {msg}", flush=True)

def remaining():
    return BUDGET - (time.time() - T0)

CURRENT = []

# hard stop: kill the running step and end the session if the job overruns its budget
def watchdog():
    while True:
        time.sleep(5)
        if remaining() < 0:
            log("BUDGET EXHAUSTED, killing job")
            for p in CURRENT:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
            os._exit(6)
threading.Thread(target=watchdog, daemon=True).start()

os.makedirs(SRC, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(SOURCE))).extractall(SRC)
log("source extracted")

env = dict(os.environ)
env["CARGO_TARGET_DIR"] = "/tmp/target"
env["OUT"] = OUT
env["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + env.get("PATH", "")
if os.path.exists("/usr/local/cuda"):
    env["CUDA_PATH"] = "/usr/local/cuda"
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
vfs = subprocess.run("find /kaggle/input -name '*.vf' 2>/dev/null | head -1", shell=True, capture_output=True, text=True).stdout.strip()
env["DATA"] = vfs
log(f"DATA={vfs!r} cpus={os.cpu_count()}")

def sh(cmd, timeout=None):
    timeout = min(timeout or STEP_TIMEOUT, remaining())
    if timeout <= 0:
        log(f"no time left for: {cmd}")
        sys.exit(3)
    log(f"$ {cmd}  (timeout {timeout:.0f}s)")
    p = subprocess.Popen(cmd, shell=True, cwd=SRC, env=env, start_new_session=True)
    CURRENT[:] = [p]
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        log(f"TIMEOUT after {timeout:.0f}s: {cmd}")
        sys.exit(4)
    if rc != 0:
        log(f"FAILED ({rc}): {cmd}")
        sys.exit(5)

if subprocess.run("command -v cargo", shell=True, env=env, capture_output=True).returncode != 0:
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable", 600)

for cmd in COMMANDS:
    sh(cmd)
log("ALL STEPS DONE")
'''


def pack_source():
    files = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split("\n")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in files:
            if f and os.path.isfile(os.path.join(ROOT, f)):
                tar.add(os.path.join(ROOT, f), arcname=f)
    return base64.b64encode(buf.getvalue()).decode()


def kaggle(*args, check=True):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def push(a):
    src = pack_source()
    script = f"SOURCE = {src!r}\nCOMMANDS = {a.cmd!r}\n" + RUNNER.replace("__BUDGET__", str(a.budget)).replace(
        "__STEP_TIMEOUT__", str(a.step_timeout or a.budget)
    )
    meta = {
        "id": f"{USER}/{a.name}",
        "title": a.name,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": a.accel == "gpu",
        "enable_tpu": a.accel == "tpu",
        "enable_internet": True,
        "dataset_sources": a.dataset or [],
        "kernel_sources": a.kernel_source or [],
        "competition_sources": [],
    }
    if a.accel == "gpu":
        meta["machine_shape"] = "NvidiaTeslaT4"
    if a.accel == "tpu":
        meta["machine_shape"] = "TpuV5E8"
        if a.tpu_image:
            meta["docker_image"] = a.tpu_image
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "job.py"), "w") as f:
            f.write(script)
        with open(os.path.join(d, "kernel-metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"script {len(script) / 1e6:.2f} MB")
        print(kaggle("kernels", "push", "-p", d))


def status(name):
    out = kaggle("kernels", "status", f"{USER}/{name}")
    return out.strip().split('"')[-2] if '"' in out else out.strip()


def wait(a):
    start = time.time()
    while True:
        s = status(a.name)
        print(f"{time.time() - start:6.0f}s {s}", flush=True)
        if any(x in s for x in ("COMPLETE", "ERROR", "CANCEL")):
            return
        time.sleep(a.poll)


def fetch(a):
    os.makedirs(a.dest, exist_ok=True)
    args = ["kernels", "output", f"{USER}/{a.name}", "-p", a.dest, "-o"]
    if a.pattern:
        args += ["--file-pattern", a.pattern]
    print(kaggle(*args))


def log(a):
    with tempfile.TemporaryDirectory() as d:
        kaggle("kernels", "output", f"{USER}/{a.name}", "-p", d, "--file-pattern", r".*\.log$")
        for f in os.listdir(d):
            if f.endswith(".log"):
                for e in json.load(open(os.path.join(d, f))):
                    sys.stdout.write(e.get("data", ""))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    pp = sub.add_parser("push")
    pp.add_argument("name")
    pp.add_argument("--accel", choices=["cpu", "gpu", "tpu"], required=True)
    pp.add_argument("--dataset", action="append")
    pp.add_argument("--kernel-source", action="append")
    pp.add_argument("--budget", type=int, default=1800)
    pp.add_argument("--step-timeout", type=int)
    pp.add_argument("--cmd", action="append", required=True)
    pp.add_argument("--tpu-image", help="pin a Kaggle TPU docker image")
    for n in ("status", "wait", "log"):
        s = sub.add_parser(n)
        s.add_argument("name")
        if n == "wait":
            s.add_argument("--poll", type=int, default=60)
    f = sub.add_parser("fetch")
    f.add_argument("name")
    f.add_argument("dest")
    f.add_argument("--pattern")
    a = p.parse_args()
    if a.action == "push":
        push(a)
    elif a.action == "status":
        print(status(a.name))
    elif a.action == "wait":
        wait(a)
    elif a.action == "fetch":
        fetch(a)
    elif a.action == "log":
        log(a)


if __name__ == "__main__":
    main()
