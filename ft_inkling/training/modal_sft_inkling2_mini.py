"""Launch our Kernelized Halo SFT training for thinkingmachines/Inkling-2-Mini on Modal 4x B200.

Mounts our locally-patched halo_repo/ (containing our 3 custom Inkling-2 Triton kernels,
chunked head_logprobs SFT loss, and StratifiedValAndLiveMonitorCallback) on top of
public.ecr.aws/whitecircle/halo:blackwell-1.3.0, and runs official Halo:
  torchrun --nproc_per_node=4 scripts/training/sft.py <config.yaml>

Live metrics stream to halo-runs-v2:/metrics/current_run.jsonl every step (picked up
automatically by http://127.0.0.1:8766!).

Usage:
  # 10-step smoke test (+ Step-0 & Step-10 Val-200 BPB check!):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run training/modal_sft_inkling2_mini.py --smoke

  # Full 2-epoch SFT run (detached):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach training/modal_sft_inkling2_mini.py
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import modal

app = modal.App("halo-inkling2-mini-sft-4xb200")

halo_vol = modal.Volume.from_name("halo-runs-v2", create_if_missing=True, version=2)

# Mount our entire patched competition-branch halo/ and scripts/ onto /workspace so we get
# ALL Dec 2-6 competition fixes (incl. Inkling-2 thinking-turn training!) + our 3 custom Triton kernels!
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir("halo_repo/halo", remote_path="/workspace/halo")
    .add_local_dir("halo_repo/scripts", remote_path="/workspace/scripts")
    .add_local_dir("training/configs", remote_path="/workspace/training_configs")
)


@app.function(
    image=image,
    gpu="B200:4",
    memory=131072,  # 128 GiB host RAM (zero CPU offload now!)
    volumes={"/mnt/halo": halo_vol},
    timeout=8 * 3600,
)
def run_sft(
    smoke: bool = False,
    max_steps: int = -1,
    val_every: int = 17,
    run_name: str = "inkling2-mini-sft-64k-6kernels",
    config_name: str = "inkling2_mini_sft_64k_4xb200.yaml",
    val_parquet: str = "/mnt/halo/datasets/val_packed_64k_v2_clean.parquet",
    val_meta: str = "/mnt/halo/datasets/val_doc_meta_v2_clean.json",
    hf_token: str = "",
) -> int:
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "metrics", "datasets"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    metrics_path = Path("/mnt/halo/metrics/current_run.jsonl")
    if metrics_path.exists():
        # Archive previous run's metrics cleanly
        metrics_path.rename(Path(f"/mnt/halo/metrics/prev_{int(time.time())}.jsonl"))

    env = dict(os.environ)
    env["HALO_METRICS_JSONL"] = str(metrics_path)
    env["HALO_VAL_PARQUET"] = val_parquet
    env["HALO_VAL_META"] = val_meta
    env["HALO_RUN_NAME"] = f"{run_name}-smoke" if smoke else run_name
    env["HALO_VAL_EVERY_STEPS"] = str(5 if smoke else val_every)
    env["HALO_GPU_HOURLY_USD"] = "25.0"

    # Background volume committer so local dashboard http://127.0.0.1:8766 gets live updates every 15s!
    stop_evt = threading.Event()

    def _committer():
        while not stop_evt.wait(15.0):
            try:
                halo_vol.commit()
            except Exception:
                pass

    t_comm = threading.Thread(target=_committer, daemon=True)
    t_comm.start()

    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "/workspace/scripts/training/sft.py",
        f"/workspace/training_configs/{config_name}",
    ]
    if smoke:
        smoke_steps = max_steps if max_steps > 0 else 10
        cmd.extend([
            f"--max_steps={smoke_steps}",
            "--save_strategy=no",
            "--output_dir=/mnt/halo/checkpoints/inkling2-mini-sft-smoke",
        ])
    elif max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")

    print(f"[Modal Halo SFT] Running: {' '.join(cmd)}", flush=True)
    os.chdir("/workspace")
    try:
        proc = subprocess.run(cmd, env=env, check=False)
        rc = proc.returncode
    finally:
        stop_evt.set()
        t_comm.join(timeout=5.0)
        halo_vol.commit()
    print(f"[Modal Halo SFT] Finished with rc={rc}", flush=True)
    return rc


@app.local_entrypoint()
def main(
    smoke: bool = False,
    max_steps: int = -1,
    val_every: int = 17,
    run_name: str = "inkling2-mini-sft-64k-6kernels",
    config_name: str = "inkling2_mini_sft_64k_4xb200.yaml",
    val_parquet: str = "/mnt/halo/datasets/val_packed_64k_v2_clean.parquet",
    val_meta: str = "/mnt/halo/datasets/val_doc_meta_v2_clean.json",
) -> None:
    hf_tok = ""
    env_p = Path("/Users/hamed/Projects/halo-competition/.env")
    if env_p.exists():
        for line in env_p.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                hf_tok = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    rc = run_sft.remote(
        smoke=smoke,
        max_steps=max_steps,
        val_every=val_every,
        run_name=run_name,
        config_name=config_name,
        val_parquet=val_parquet,
        val_meta=val_meta,
        hf_token=hf_tok,
    )
    if rc != 0:
        raise SystemExit(rc)
