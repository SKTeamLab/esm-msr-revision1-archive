#!/usr/bin/env python3
"""Multi-cluster distributed training orchestrator for ESM-MSR triplicate ablations.

Distributes triplicate training runs (seeds s1, s2, s3) dynamically across all three
compute targets as GPUs become available (true work-stealing across clusters):
  1. ``fir``    — fir.alliancecan.ca def-skal MIG H100 (2g.20gb, bounded queue depth)
  2. ``subhak`` — subhak-gpu.uwaterloo.ca gpu4 (4x RTX A4500 20 GiB; respects all users & distributed_eval)
  3. ``local``  — local RTX 5090 (32 GiB VRAM, 1 slot; enforces strict nvidia-smi + ps -ef exclusivity guardrail)

Completed checkpoints are automatically harvested (best epoch ckpt -> ``best.ckpt``,
plus ``hparams.yaml`` and ``metrics.csv``) into canonical local:
  ``<MSR_ROOT>/final_checkpoints/<family>/s<seed>/``

Usage:
  python analysis/scoring/distributed_train.py status
  python analysis/scoring/distributed_train.py tick [--dry_run] [--targets fir,subhak,local]
  python analysis/scoring/distributed_train.py daemon --interval 300 [--fir_slots 8] [--subhak_slots 4] [--local_slots 1]
  python analysis/scoring/distributed_train.py harvest
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MSR_ROOT = Path("/home/sareeves/playground/esm-msr-devel")
STATE_DIR = MSR_ROOT / "distributed_train"
STATE_FILE = STATE_DIR / "state.json"
LOCK_FILE = STATE_DIR / "state.lock"
LOCAL_LOG_DIR = STATE_DIR / "logs"
LOCAL_RUN_ROOT = STATE_DIR / "local_runs"
LOCAL_PYTHON = "/home/sareeves/miniconda3/envs/msr_venv/bin/python"
LOCAL_CACHE = MSR_ROOT / "cache_c6_ready"

SSH_CTRL = os.path.expanduser("~/.ssh/cm-%r@%h:%p")
SUBHAK_HOST = "sreeves@subhak-gpu.uwaterloo.ca"
SUBHAK_ROOT = "/home/sreeves/esm-msr-devel"
SUBHAK_RUN_ROOT = f"{SUBHAK_ROOT}/runs_distributed_train"
SUBHAK_CACHE = f"{SUBHAK_ROOT}/cache_c6_ready"
SUBHAK_PYTHON = "/home/sreeves/.conda/envs/msr_venv/bin/python"

FIR_HOST = "sareeves@fir.alliancecan.ca"
FIR_BASE = "/scratch/sareeves/esm-msr-devel"
FIR_RUN_ROOT = f"{FIR_BASE}/runs_revision_ablations"
FIR_CACHE = f"{FIR_BASE}/cache_c6"

SEEDS: tuple[int, ...] = (1, 2, 3)


@dataclasses.dataclass(frozen=True)
class TrainSpec:
    family: str
    worktree: str
    tag: str
    extra_args: tuple[str, ...]
    comet_project: str = "revision-ablations"


# All current ablations requiring triplicate training (s1, s2, s3)
TRAIN_SPECS: tuple[TrainSpec, ...] = (
    TrainSpec(
        family="FINAL_p0_shared",
        worktree="wt-theoretical-ablations",
        tag="shared",
        extra_args=("--shared_adapter",),
    ),
    TrainSpec(
        family="FINAL_p0_wtr16",
        worktree="wt-theoretical-ablations",
        tag="wtr16",
        extra_args=("--lora_rank_wt", "16", "--lora_alpha_wt", "16"),
    ),
    TrainSpec(
        family="FINAL_p0_notf",
        worktree="wt-theoretical-ablations",
        tag="notf",
        extra_args=("--tf_mix", "0.0"),
    ),
    TrainSpec(
        family="FINAL_p0_mlp_probe",
        worktree="wt-theoretical-ablations",
        tag="mlp_probe",
        extra_args=("--mlp_head", "--mlp_hidden_dim", "512"),
    ),
    TrainSpec(
        family="FINAL_p0_halfdata",
        worktree="wt-theoretical-ablations",
        tag="halfdata",
        extra_args=("--train_domain_frac", "0.5"),
    ),
    TrainSpec(
        family="FINAL_p0_sigmoid_mse",
        worktree="wt-sigmoid-head",
        tag="sigmoid_mse",
        extra_args=("--reg_nll", "none", "--sigmoid_head", "--sigmoid_range", "-1.0", "5.0"),
    ),
    TrainSpec(
        family="FINAL_p0_frozen_nn",
        worktree="wt-naive-ablations",
        tag="frozen_nn",
        extra_args=(
            "--freeze_backbone",
            "--mlp_head",
            "--mlp_hidden_dim", "512",
            "--mlp_raw_output",
            "--shared_adapter",
            "--disable_calibration",
            "--tf_mix", "0.0",
            "--plddt_mode", "one",
            "--block_mask_wt", "0.0",
            "--block_mask_mt", "0.0",
            "--learning_rate", "1e-3",
            "--wt_plateau_patience", "2",
            "--mt_plateau_patience", "2",
            "--num_epochs", "25",
            "--mt_convergence_metric", "val_unmasked_rho_combined_avg",
        ),
    ),
    TrainSpec(
        family="FINAL_p1_naive_marg",
        worktree="wt-naive-ablations",
        tag="naive_marg",
        extra_args=(
            "--shared_adapter",
            "--block_mask_wt", "1.0",
            "--block_mask_mt", "1.0",
            "--block_marginal_mt",
            "--lambda_cond_mt", "0.0",
            "--tf_mix", "0.0",
            "--disable_calibration",
            "--mt_convergence_metric", "val_rho_combined_avg",
        ),
    ),
    TrainSpec(
        family="FINAL_p0_wtr1",
        worktree="wt-naive-ablations",
        tag="wtr1",
        extra_args=("--lora_rank_wt", "1", "--lora_alpha_wt", "2"),
    ),
    TrainSpec(
        family="FINAL_p0_r32a32",
        worktree="wt-naive-ablations",
        tag="r32a32",
        extra_args=("--lora_rank_wt", "32", "--lora_alpha_wt", "32", "--lora_rank_mt", "32", "--lora_alpha_mt", "32"),
    ),
)

SPEC_BY_FAMILY: dict[str, TrainSpec] = {s.family: s for s in TRAIN_SPECS}


@dataclasses.dataclass(frozen=True)
class TrainTask:
    family: str
    seed: int

    @property
    def exp_name(self) -> str:
        return f"{self.family}_s{self.seed}"

    @property
    def task_id(self) -> str:
        return f"{self.family}__s{self.seed}"

    @property
    def spec(self) -> TrainSpec:
        return SPEC_BY_FAMILY[self.family]


def all_tasks(families: set[str] | None = None) -> list[TrainTask]:
    """Round-robin by seed (s1 across all families, then s2, then s3)."""
    out: list[TrainTask] = []
    for seed in SEEDS:
        for spec in TRAIN_SPECS:
            if families is not None and spec.family not in families:
                continue
            out.append(TrainTask(family=spec.family, seed=seed))
    return out


# ---------------------------------------------------------------------------
# Subprocess & SSH helpers
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def run_cmd(cmd: list[str], timeout: int = 60, check: bool = False) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check)
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(
            cmd, 124,
            stdout=e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""),
            stderr=f"timeout after {timeout}s",
        )


def ssh_base_args() -> list[str]:
    return [
        "ssh",
        "-o", f"ControlPath={SSH_CTRL}",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
    ]


def ssh_cmd(host: str, remote_cmd: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return run_cmd(ssh_base_args() + [host, remote_cmd], timeout=timeout)


def rsync_pull(host: str, remote_path: str, local_path: Path, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    ssh_e = " ".join(shlex.quote(a) for a in ssh_base_args())
    return run_cmd(["rsync", "-az", "-e", ssh_e, f"{host}:{remote_path}", str(local_path)], timeout=timeout)


# ---------------------------------------------------------------------------
# State management (atomic JSON + flock)
# ---------------------------------------------------------------------------

def load_state() -> dict[str, Any]:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if not STATE_FILE.is_file():
        return {"claims": {}, "history": [], "failures": {}}
    try:
        data = json.loads(STATE_FILE.read_text())
        data.setdefault("claims", {})
        data.setdefault("history", [])
        data.setdefault("failures", {})
        return data
    except Exception:
        return {"claims": {}, "history": [], "failures": {}}


def save_state(state: dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, STATE_FILE)


# ---------------------------------------------------------------------------
# Completion detection & best-checkpoint selection
# ---------------------------------------------------------------------------

_CKPT_SCORE_RE = re.compile(r"val_[^=]+=([-+]?\d+(?:\.\d+)?)\.ckpt$")


def pick_best_ckpt_name(ckpt_names: list[str]) -> str | None:
    """Pick the highest monitored val-score epoch checkpoint (fallback: last.ckpt)."""
    scored: list[tuple[float, str]] = []
    for name in ckpt_names:
        m = _CKPT_SCORE_RE.search(name)
        if m:
            scored.append((float(m.group(1)), name))
    if scored:
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return scored[0][1]
    if "best.ckpt" in ckpt_names:
        return "best.ckpt"
    if "last.ckpt" in ckpt_names:
        return "last.ckpt"
    return None


def local_ckpt_dir(task: TrainTask) -> Path:
    return MSR_ROOT / "final_checkpoints" / task.family / f"s{task.seed}"


def is_task_done(task: TrainTask) -> bool:
    d = local_ckpt_dir(task)
    best = d / "best.ckpt"
    hp = d / "hparams.yaml"
    return best.is_file() and best.stat().st_size > 1_000_000 and hp.is_file() and hp.stat().st_size > 50


# ---------------------------------------------------------------------------
# Capacity probing (with strict local GPU exclusivity guardrail)
# ---------------------------------------------------------------------------

def probe_local_capacity(max_slots: int = 1) -> dict[str, Any]:
    """Strictly enforce local GPU occupancy guardrail: BOTH nvidia-smi AND ps -ef."""
    info: dict[str, Any] = {"target": "local", "reachable": True, "free_slots": 0, "reason": ""}
    if max_slots <= 0:
        info["reason"] = "disabled (max_slots=0)"
        return info
    try:
        smi = run_cmd(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            timeout=10,
        )
        if smi.returncode != 0 or not smi.stdout.strip():
            info["reason"] = "nvidia-smi failed"
            return info
        parts = [p.strip() for p in smi.stdout.strip().splitlines()[0].split(",")]
        mem_used, mem_total, util = int(parts[0]), int(parts[1]), int(parts[2])
        info["mem_used_mib"] = mem_used
        info["mem_total_mib"] = mem_total
        info["gpu_util_pct"] = util

        ps = run_cmd(["ps", "-ef"], timeout=10)
        gpu_procs = [
            ln for ln in ps.stdout.splitlines()
            if ("esm_msr_testing.py" in ln or "esm_msr/training.py" in ln or "eval_ptmul" in ln)
            and "grep" not in ln
        ]
        info["active_gpu_procs"] = len(gpu_procs)
        if gpu_procs:
            info["reason"] = f"busy: {len(gpu_procs)} local GPU process(es) running ({mem_used}/{mem_total} MiB, {util}% util)"
            return info
        if mem_used >= 6500 or util >= 20:
            info["reason"] = f"busy: GPU occupied ({mem_used}/{mem_total} MiB, {util}% util)"
            return info
        info["free_slots"] = 1
        info["reason"] = f"idle ({mem_used}/{mem_total} MiB, {util}% util)"
        return info
    except Exception as e:
        info["reason"] = f"probe error: {e}"
        return info


def probe_subhak_capacity(max_slots: int = 4) -> dict[str, Any]:
    """Probe subhak-gpu gpu4 free GPU slots (respects ALL users and distributed_eval)."""
    info: dict[str, Any] = {"target": "subhak", "reachable": False, "free_slots": 0, "reason": "", "squeue": []}
    if max_slots <= 0:
        info["reachable"] = True
        info["reason"] = "disabled (max_slots=0)"
        return info
    r = ssh_cmd(SUBHAK_HOST, "squeue -h -w gpu4 -o '%i|%u|%t|%j'", timeout=20)
    if r.returncode != 0:
        info["reason"] = f"ssh/squeue error: {r.stderr.strip()}"
        return info
    info["reachable"] = True
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    running = [ln for ln in lines if "|R|" in ln]
    pending = [ln for ln in lines if "|PD|" in ln]
    occupied = len(running) + len(pending)
    free = max(0, min(4, max_slots) - occupied)
    info["squeue"] = lines
    info["free_slots"] = free
    info["reason"] = f"gpu4 {len(running)} running, {len(pending)} pending (cap={min(4, max_slots)})"
    return info


def probe_fir_capacity(max_slots: int = 8) -> dict[str, Any]:
    """Probe fir.alliancecan.ca total queue depth for $USER."""
    info: dict[str, Any] = {"target": "fir", "reachable": False, "free_slots": 0, "reason": "", "squeue": []}
    if max_slots <= 0:
        info["reachable"] = True
        info["reason"] = "disabled (max_slots=0)"
        return info
    r = ssh_cmd(FIR_HOST, "squeue -h -u $USER -o '%i|%t|%j'", timeout=20)
    if r.returncode != 0:
        info["reason"] = f"ssh/squeue error: {r.stderr.strip()}"
        return info
    info["reachable"] = True
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    running = sum(1 for ln in lines if "|R|" in ln)
    pending = sum(1 for ln in lines if "|PD|" in ln)
    free = max(0, max_slots - len(lines))
    info["squeue"] = lines
    info["free_slots"] = free
    info["reason"] = f"fir {running} running, {pending} pending (cap={max_slots})"
    return info


# ---------------------------------------------------------------------------
# Adopt existing remote SLURM jobs + harvest finished runs
# ---------------------------------------------------------------------------

def reconcile_external_jobs(state: dict[str, Any], probes: dict[str, dict[str, Any]]) -> None:
    """Adopt any already-submitted matching SLURM jobs on fir or subhak so we never duplicate."""
    exp_to_task = {t.exp_name: t for t in all_tasks()}
    claims = state["claims"]

    # fir: %i|%t|%j
    if "fir" in probes and probes["fir"].get("reachable"):
        for ln in probes["fir"].get("squeue", []):
            parts = ln.split("|")
            if len(parts) < 3:
                continue
            job_id, st, jname = parts[0].strip(), parts[1].strip(), parts[2].strip()
            task = exp_to_task.get(jname)
            if task and task.task_id not in claims and not is_task_done(task):
                claims[task.task_id] = {
                    "target": "fir",
                    "job_id": job_id,
                    "run_dir": f"{FIR_RUN_ROOT}/{task.exp_name}/0",
                    "since": now_iso(),
                    "adopted": True,
                    "state": st,
                }
                print(f"[ADOPT] {task.task_id} -> fir job {job_id} ({st})", flush=True)

    # subhak: %i|%u|%t|%j
    if "subhak" in probes and probes["subhak"].get("reachable"):
        for ln in probes["subhak"].get("squeue", []):
            parts = ln.split("|")
            if len(parts) < 4:
                continue
            job_id, user, st, jname = parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip()
            if user != "sreeves":
                continue
            task = exp_to_task.get(jname)
            if task and task.task_id not in claims and not is_task_done(task):
                claims[task.task_id] = {
                    "target": "subhak",
                    "job_id": job_id,
                    "run_dir": f"{SUBHAK_RUN_ROOT}/{task.exp_name}/0",
                    "since": now_iso(),
                    "adopted": True,
                    "state": st,
                }
                print(f"[ADOPT] {task.task_id} -> subhak job {job_id} ({st})", flush=True)


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _harvest_remote(host: str, task: TrainTask, run_dir: str) -> tuple[bool, str]:
    """Pull best epoch checkpoint + hparams.yaml + metrics.csv from remote cluster to final_checkpoints."""
    r = ssh_cmd(host, f"ls -1 {shlex.quote(run_dir)}/*.ckpt 2>/dev/null | xargs -r -n1 basename", timeout=20)
    if r.returncode != 0:
        return False, f"remote ls failed: {r.stderr.strip()}"
    ckpts = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    best_name = pick_best_ckpt_name(ckpts)
    if not best_name:
        return False, f"no checkpoints found in {run_dir}"

    dst_dir = local_ckpt_dir(task)
    dst_dir.mkdir(parents=True, exist_ok=True)

    tmp_ckpt = dst_dir / "best.ckpt.tmp"
    p1 = rsync_pull(host, f"{run_dir}/{best_name}", tmp_ckpt, timeout=600)
    if p1.returncode != 0 or not tmp_ckpt.is_file() or tmp_ckpt.stat().st_size < 1_000_000:
        tmp_ckpt.unlink(missing_ok=True)
        return False, f"rsync ckpt failed ({best_name}): {p1.stderr.strip()}"

    tmp_hp = dst_dir / "hparams.yaml.tmp"
    p2 = rsync_pull(host, f"{run_dir}/hparams.yaml", tmp_hp, timeout=60)
    if p2.returncode != 0 or not tmp_hp.is_file():
        tmp_ckpt.unlink(missing_ok=True)
        tmp_hp.unlink(missing_ok=True)
        return False, f"rsync hparams.yaml failed: {p2.stderr.strip()}"

    # Optional metrics.csv
    tmp_m = dst_dir / "metrics.csv.tmp"
    p3 = rsync_pull(host, f"{run_dir}/metrics.csv", tmp_m, timeout=60)
    if p3.returncode == 0 and tmp_m.is_file():
        os.replace(tmp_m, dst_dir / "metrics.csv")
    else:
        tmp_m.unlink(missing_ok=True)

    os.replace(tmp_hp, dst_dir / "hparams.yaml")
    os.replace(tmp_ckpt, dst_dir / "best.ckpt")
    (dst_dir / "source_ckpt.txt").write_text(f"{host}:{run_dir}/{best_name}\n")
    return True, f"harvested {best_name} -> {dst_dir / 'best.ckpt'}"


def _harvest_local(task: TrainTask, run_dir: Path) -> tuple[bool, str]:
    ckpts = [p.name for p in run_dir.glob("*.ckpt")] if run_dir.is_dir() else []
    best_name = pick_best_ckpt_name(ckpts)
    if not best_name:
        return False, f"no checkpoints found in {run_dir}"
    hp_src = run_dir / "hparams.yaml"
    if not hp_src.is_file():
        return False, f"missing hparams.yaml in {run_dir}"

    dst_dir = local_ckpt_dir(task)
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = dst_dir / "best.ckpt.tmp"
    shutil.copy2(run_dir / best_name, tmp_ckpt)
    shutil.copy2(hp_src, dst_dir / "hparams.yaml.tmp")
    if (run_dir / "metrics.csv").is_file():
        shutil.copy2(run_dir / "metrics.csv", dst_dir / "metrics.csv.tmp")
        os.replace(dst_dir / "metrics.csv.tmp", dst_dir / "metrics.csv")
    os.replace(dst_dir / "hparams.yaml.tmp", dst_dir / "hparams.yaml")
    os.replace(tmp_ckpt, dst_dir / "best.ckpt")
    (dst_dir / "source_ckpt.txt").write_text(f"local:{run_dir / best_name}\n")
    return True, f"harvested {best_name} -> {dst_dir / 'best.ckpt'}"


def check_and_harvest_claims(state: dict[str, Any], probes: dict[str, dict[str, Any]]) -> None:
    """Check active claims; harvest completed ones and release failed ones cleanly."""
    task_map = {t.task_id: t for t in all_tasks()}
    claims = state["claims"]

    fir_live = {ln.split("|")[0].strip() for ln in probes.get("fir", {}).get("squeue", []) if "|" in ln}
    subhak_live = {ln.split("|")[0].strip() for ln in probes.get("subhak", {}).get("squeue", []) if "|" in ln}

    for tid in list(claims.keys()):
        c = claims[tid]
        task = task_map.get(tid)
        if task is None:
            del claims[tid]
            continue
        if is_task_done(task):
            print(f"[DONE] {tid} already present in final_checkpoints -> clearing claim", flush=True)
            del claims[tid]
            continue

        target = c["target"]
        job_id = str(c["job_id"])
        run_dir = str(c["run_dir"])

        if target == "fir":
            if not probes.get("fir", {}).get("reachable"):
                continue
            if job_id in fir_live:
                continue
            ok, msg = _harvest_remote(FIR_HOST, task, run_dir)
        elif target == "subhak":
            if not probes.get("subhak", {}).get("reachable"):
                continue
            if job_id in subhak_live:
                continue
            ok, msg = _harvest_remote(SUBHAK_HOST, task, run_dir)
        elif target == "local":
            pid = int(job_id)
            if _is_pid_alive(pid):
                continue
            ok, msg = _harvest_local(task, Path(run_dir))
        else:
            continue

        if ok:
            print(f"[HARVEST OK] {tid} ({target} job {job_id}): {msg}", flush=True)
            state["history"].append({"task_id": tid, "target": target, "job_id": job_id, "status": "done", "at": now_iso(), "detail": msg})
            del claims[tid]
        else:
            fails = int(state["failures"].get(tid, 0)) + 1
            state["failures"][tid] = fails
            print(f"[FAIL #{fails}] {tid} ({target} job {job_id}): {msg}", flush=True)
            state["history"].append({"task_id": tid, "target": target, "job_id": job_id, "status": "failed", "at": now_iso(), "detail": msg})
            del claims[tid]


# ---------------------------------------------------------------------------
# Dispatchers (fir, subhak, local)
# ---------------------------------------------------------------------------

def _extra_args_str(spec: TrainSpec) -> str:
    return " ".join(shlex.quote(a) for a in spec.extra_args)


def submit_fir(task: TrainTask, dry_run: bool = False) -> dict[str, Any] | None:
    spec = task.spec
    sbatch_path = f"{FIR_RUN_ROOT}/launch_{task.exp_name}.sbatch"
    run_dir = f"{FIR_RUN_ROOT}/{task.exp_name}/0"
    script = f"""#!/bin/bash
#SBATCH --account=def-skal
#SBATCH --job-name={task.exp_name}
#SBATCH --gpus=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=28G
#SBATCH --time=1-00:00:00
#SBATCH --output={FIR_RUN_ROOT}/%x-%j.out

set -euo pipefail
hostname
nvidia-smi

BASE={FIR_BASE}/esm-msr
REPO={FIR_BASE}/{spec.worktree}
CACHE={FIR_CACHE}
cd "$REPO"

module --force purge
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 cuda/12.6 openmm/8.4.0 python/3.12
source "$BASE/envs/esm-msr/bin/activate"

export PYTHONPATH="$REPO/src:${{PYTHONPATH:-}}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false

python src/esm_msr/training.py \\
  --config configs/recipe.yaml \\
  --cache_path "$CACHE" \\
  --cache_version c6 \\
  --log_dir "{FIR_RUN_ROOT}" \\
  --version 0 \\
  --comet_project_name {spec.comet_project} \\
  --comet_tags authoritative {spec.tag} \\
  --experiment_name {task.exp_name} \\
  --seed {task.seed} \\
  --block_row_chunk 40 \\
  --num_workers 2 \\
  {_extra_args_str(spec)}
"""
    if dry_run:
        print(f"[DRY-RUN] submit {task.task_id} -> fir ({spec.worktree})", flush=True)
        return None
    remote_cmd = (
        f"mkdir -p {shlex.quote(FIR_RUN_ROOT)} && "
        f"cat > {shlex.quote(sbatch_path)} <<'EOF_SB'\n{script}EOF_SB\n"
        f"chmod +x {shlex.quote(sbatch_path)} && "
        f"sbatch --parsable {shlex.quote(sbatch_path)}"
    )
    r = ssh_cmd(FIR_HOST, remote_cmd, timeout=30)
    if r.returncode != 0 or not r.stdout.strip():
        print(f"[ERROR] fir sbatch failed for {task.task_id}: {r.stderr.strip()}", flush=True)
        return None
    job_id = r.stdout.strip().splitlines()[-1].split(";")[0].strip()
    print(f"[SUBMIT] {task.task_id} -> fir job {job_id} ({spec.worktree})", flush=True)
    return {"target": "fir", "job_id": job_id, "run_dir": run_dir, "since": now_iso()}


def submit_subhak(task: TrainTask, dry_run: bool = False) -> dict[str, Any] | None:
    spec = task.spec
    sbatch_path = f"{SUBHAK_RUN_ROOT}/launch_{task.exp_name}.sbatch"
    run_dir = f"{SUBHAK_RUN_ROOT}/{task.exp_name}/0"
    script = f"""#!/bin/bash
#SBATCH --job-name={task.exp_name}
#SBATCH --nodelist=gpu4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=2-00:00:00
#SBATCH --output={SUBHAK_RUN_ROOT}/%x-%j.out

set -euo pipefail
hostname
nvidia-smi

REPO={SUBHAK_ROOT}/{spec.worktree}
CACHE={SUBHAK_CACHE}
PY={SUBHAK_PYTHON}
cd "$REPO"

export PYTHONPATH="$REPO/src:${{PYTHONPATH:-}}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

"$PY" -u src/esm_msr/training.py \\
  --config configs/recipe.yaml \\
  --cache_path "$CACHE" \\
  --cache_version c6 \\
  --log_dir "{SUBHAK_RUN_ROOT}" \\
  --version 0 \\
  --comet_project_name {spec.comet_project} \\
  --comet_tags authoritative {spec.tag} \\
  --experiment_name {task.exp_name} \\
  --seed {task.seed} \\
  --block_row_chunk 40 \\
  --num_workers 2 \\
  {_extra_args_str(spec)}
"""
    if dry_run:
        print(f"[DRY-RUN] submit {task.task_id} -> subhak gpu4 ({spec.worktree})", flush=True)
        return None
    remote_cmd = (
        f"mkdir -p {shlex.quote(SUBHAK_RUN_ROOT)} && "
        f"cat > {shlex.quote(sbatch_path)} <<'EOF_SB'\n{script}EOF_SB\n"
        f"chmod +x {shlex.quote(sbatch_path)} && "
        f"sbatch --parsable {shlex.quote(sbatch_path)}"
    )
    r = ssh_cmd(SUBHAK_HOST, remote_cmd, timeout=30)
    if r.returncode != 0 or not r.stdout.strip():
        print(f"[ERROR] subhak sbatch failed for {task.task_id}: {r.stderr.strip()}", flush=True)
        return None
    job_id = r.stdout.strip().splitlines()[-1].split(";")[0].strip()
    print(f"[SUBMIT] {task.task_id} -> subhak gpu4 job {job_id} ({spec.worktree})", flush=True)
    return {"target": "subhak", "job_id": job_id, "run_dir": run_dir, "since": now_iso()}


def submit_local(task: TrainTask, dry_run: bool = False) -> dict[str, Any] | None:
    spec = task.spec
    repo_dir = MSR_ROOT / spec.worktree
    run_dir = LOCAL_RUN_ROOT / task.exp_name / "0"
    LOCAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_RUN_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOCAL_LOG_DIR / f"{task.exp_name}.log"

    cmd = [
        LOCAL_PYTHON, "-u", str(repo_dir / "src" / "esm_msr" / "training.py"),
        "--config", "configs/recipe.yaml",
        "--cache_path", str(LOCAL_CACHE),
        "--cache_version", "c6",
        "--log_dir", str(LOCAL_RUN_ROOT),
        "--version", "0",
        "--comet_project_name", spec.comet_project,
        "--comet_tags", "authoritative", spec.tag,
        "--experiment_name", task.exp_name,
        "--seed", str(task.seed),
        "--block_row_chunk", "40",
        "--num_workers", "2",
        *spec.extra_args,
    ]
    if dry_run:
        print(f"[DRY-RUN] launch {task.task_id} -> local RTX 5090 ({spec.worktree})", flush=True)
        return None

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo_dir / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HF_HUB_OFFLINE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"

    with open(log_path, "ab") as lf:
        lf.write(f"\n=== [{now_iso()}] LAUNCH {task.exp_name} ({spec.worktree}) ===\n".encode())
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_dir),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"[SUBMIT] {task.task_id} -> local RTX 5090 pid {proc.pid} (log: {log_path})", flush=True)
    return {"target": "local", "job_id": str(proc.pid), "run_dir": str(run_dir), "log": str(log_path), "since": now_iso()}


# ---------------------------------------------------------------------------
# Status printer & main tick loop
# ---------------------------------------------------------------------------

def print_status(state: dict[str, Any]) -> None:
    claims = state.get("claims", {})
    failures = state.get("failures", {})
    print(f"{'FAMILY':<24} {'WORKTREE':<26} {'s1':<14} {'s2':<14} {'s3':<14}")
    print("-" * 96)
    done_n = active_n = total_n = 0
    for spec in TRAIN_SPECS:
        cells = []
        for seed in SEEDS:
            total_n += 1
            t = TrainTask(spec.family, seed)
            if is_task_done(t):
                done_n += 1
                cells.append("DONE")
            elif t.task_id in claims:
                active_n += 1
                c = claims[t.task_id]
                cells.append(f"{c['target']}:{c['job_id']}")
            else:
                f = int(failures.get(t.task_id, 0))
                cells.append(f"FAIL({f})" if f >= 2 else "PEND")
        print(f"{spec.family:<24} {spec.worktree:<26} {cells[0]:<14} {cells[1]:<14} {cells[2]:<14}")
    print(f"\nOverall: {done_n}/{total_n} DONE, {active_n} active, {total_n - done_n - active_n} pending")


def run_tick(args: argparse.Namespace) -> bool:
    """Run one probe -> adopt -> harvest -> dispatch cycle. Returns True if all tasks DONE."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        state = load_state()

        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
        probes: dict[str, dict[str, Any]] = {}
        print(f"\n=== [{now_iso()}] DISTRIBUTED TRAIN TICK ===", flush=True)
        if "fir" in targets:
            probes["fir"] = probe_fir_capacity(args.fir_slots)
            print(f"  fir      free={probes['fir']['free_slots']:<2} ({probes['fir']['reason']})", flush=True)
        if "subhak" in targets:
            probes["subhak"] = probe_subhak_capacity(args.subhak_slots)
            print(f"  subhak   free={probes['subhak']['free_slots']:<2} ({probes['subhak']['reason']})", flush=True)
        if "local" in targets:
            probes["local"] = probe_local_capacity(args.local_slots)
            print(f"  local    free={probes['local']['free_slots']:<2} ({probes['local']['reason']})", flush=True)

        reconcile_external_jobs(state, probes)
        check_and_harvest_claims(state, probes)

        # Dispatch pending tasks across available slots (priority: fir -> subhak -> local)
        fam_filter = {f.strip() for f in args.families.split(",") if f.strip()} if getattr(args, "families", None) else None
        claims = state["claims"]
        failures = state["failures"]
        pending = [
            t for t in all_tasks(fam_filter)
            if not is_task_done(t) and t.task_id not in claims and int(failures.get(t.task_id, 0)) < 2
        ]

        dispatch_order = [t for t in ("fir", "subhak", "local") if t in probes]
        for target in dispatch_order:
            p = probes[target]
            if not p.get("reachable"):
                continue
            free = int(p.get("free_slots", 0))
            while free > 0 and pending:
                task = pending.pop(0)
                if target == "fir":
                    claim = submit_fir(task, dry_run=args.dry_run)
                elif target == "subhak":
                    claim = submit_subhak(task, dry_run=args.dry_run)
                else:
                    claim = submit_local(task, dry_run=args.dry_run)
                if claim is not None:
                    claims[task.task_id] = claim
                free -= 1

        if not args.dry_run:
            save_state(state)
        print_status(state)

        all_done = all(is_task_done(t) for t in all_tasks(fam_filter))
        return all_done


def main() -> int:
    parser = argparse.ArgumentParser(description="Distributed triplicate training orchestrator (fir + subhak + local)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show training status table from local checkpoints + state.json")

    for name in ("tick", "daemon", "harvest"):
        sp = sub.add_parser(name)
        sp.add_argument("--targets", type=str, default="fir,subhak,local")
        sp.add_argument("--families", type=str, default=None, help="Optional comma-separated family filter")
        sp.add_argument("--fir_slots", type=int, default=8, help="Max total jobs in fir queue")
        sp.add_argument("--subhak_slots", type=int, default=4, help="Max total jobs on subhak gpu4")
        sp.add_argument("--local_slots", type=int, default=1, help="Max local RTX 5090 jobs (0 or 1; strict exclusivity)")
        sp.add_argument("--dry_run", action="store_true")
        if name == "daemon":
            sp.add_argument("--interval", type=int, default=300)

    args = parser.parse_args()
    if args.cmd == "status":
        print_status(load_state())
        return 0
    if args.cmd == "harvest":
        args.fir_slots = args.subhak_slots = args.local_slots = 0
        # Probe only to check running status & harvest finished claims without dispatching
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOCK_FILE, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            state = load_state()
            probes = {
                "fir": probe_fir_capacity(99),
                "subhak": probe_subhak_capacity(4),
                "local": probe_local_capacity(1),
            }
            reconcile_external_jobs(state, probes)
            check_and_harvest_claims(state, probes)
            save_state(state)
            print_status(state)
        return 0
    if args.cmd == "tick":
        run_tick(args)
        return 0
    if args.cmd == "daemon":
        print(f"=== Starting distributed_train daemon (interval={args.interval}s, targets={args.targets}, slots=fir:{args.fir_slots}/subhak:{args.subhak_slots}/local:{args.local_slots}) ===", flush=True)
        while True:
            try:
                all_done = run_tick(args)
                if all_done:
                    print("=== ALL TRIPLICATE TRAINING TASKS COMPLETE! ===", flush=True)
                    return 0
            except Exception as e:
                print(f"[DAEMON ERROR] {e}", flush=True)
            time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
