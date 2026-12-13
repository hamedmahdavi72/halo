#!/usr/bin/env python3
"""Turbo 1x NVIDIA B200 (or N-way data-parallel) Modal vLLM 4-track Olympiad + Lean 4.27 evaluator.

Optimizations baked in for thinkingmachines/Inkling-2-Mini:
  1. Native NVFP4 (layers 0-19, fouroversix_mae) + MXFP8 (layers 20-23) expert quantization,
     persisted ONCE to /mnt/halo/served_ckpts/<ckpt>_<quant_mode>/ (0s on subsequent runs).
  2. Official DSpark 7-token lossless speculative decoding via symlinked mtp.safetensors.
  3. --enable-prefix-caching, --gpu-memory-utilization 0.94, exact --max-model-len 71680.
  4. Persistent VLLM_CACHE_ROOT & TORCHINDUCTOR_CACHE_DIR on halo-runs-v2 (fast warm boot).
  5. Streaming SSE client with instant repetition-loop early-abort (frees KV slots immediately).
  6. LPT longest-first + prefix-grouped scheduling (Proof -> Lean -> Answer -> Grading).
  7. Async resumable volume checkpointing (await halo_vol.commit.aio()) per (suite, item_id, seed).
  8. Multi-seed (--seeds 101,102,...) & N-worker Modal data-parallel fan-out (--num-workers N).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

ROOT = Path("/Users/hamed/Projects/halo-competition")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

app = modal.App("halo-inkling2-mini-eval-turbo")
halo_vol = modal.Volume.from_name("halo-runs-v2", create_if_missing=True, version=2)

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini")
    .entrypoint([])
    .run_commands(
        "which python || ln -sf $(which python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' httpx",
    )
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "VLLM_CACHE_ROOT": "/tmp/vllm_cache",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor_cache",
            "TMPDIR": "/tmp",
        }
    )
)


if modal.is_local():
    from training.grpo.modal_lean_image import build_lean_verify_image

    lean_verify_image = build_lean_verify_image(include_v415=True)
else:
    lean_verify_image = modal.Image.debian_slim()


@app.function(
    image=lean_verify_image,
    cpu=16.0,
    memory=49152,
    timeout=30 * 60,
    retries=2,
)
def verify_lean50_modal(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
    import sys as _sys

    if "/workspace" not in _sys.path:
        _sys.path.insert(0, "/workspace")
    from evals.lean.run_lean_eval import extract_lean_code, verify_batch_fast_lean

    codes = [extract_lean_code(res.get("content") or "") for res, _ in items]
    pairs = [(t, code) for (_, t), code in zip(items, codes)]
    ver_list = verify_batch_fast_lean(pairs, timeout_s=60, n_workers=10, cap_heartbeats=1000000)
    return [
        {**res, **t, "extracted_code": code, **ver}
        for (res, t), code, ver in zip(items, codes, ver_list)
    ]


def _detect_live_loop(text: str) -> bool:
    """Fast deterministic repetition-loop detector for live streaming abort.

    Triggers only on unmistakable degenerate loops (e.g., identical 40-char chunk
    repeated >= 6x or 24-char chunk repeated >= 8x in the trailing 2,400 chars).
    """
    if len(text) < 480:
        return False
    tail = text[-2400:]
    # Check 40-char and 24-char sliding chunks (non-overlapping stride = step//2)
    for step, thresh in ((40, 6), (24, 8), (80, 5)):
        if len(tail) < step * thresh:
            continue
        seen: dict[str, int] = {}
        stride = step // 2
        for i in range(0, len(tail) - step + 1, stride):
            sub = tail[i : i + step]
            if not sub.strip():
                continue
            c = seen.get(sub, 0) + 1
            if c >= thresh:
                return True
            seen[sub] = c
    return False


def _prepare_served_checkpoint(
    ckpt_path: str, quant_mode: str = "nvfp4", persist_to_vol: bool = True
) -> tuple[str, Path]:
    """Return (serve_path, base_snap). Quantizes Halo BF16 ckpt -> NVFP4/MXFP8 once on volume."""
    import glob
    import shutil
    import torch
    from safetensors.torch import load_file, save_file

    snap_dirs = glob.glob("/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*")
    if not snap_dirs:
        raise FileNotFoundError("Base thinkingmachines/Inkling-2-Mini snapshot not found in /mnt/halo/hf")
    base_snap = Path(snap_dirs[0])

    if ckpt_path in ("base", "thinkingmachines/Inkling-2-Mini"):
        return str(base_snap), base_snap

    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found on volume: {p}")
    if (p / "hf_quant_config.json").exists():
        return str(p), base_snap

    ckpt_slug = f"{p.parent.name}__{p.name}__{quant_mode}"
    serve_dir = Path("/mnt/halo/served_ckpts") / ckpt_slug
    ready_marker = serve_dir / ".ready_v2"
    if ready_marker.exists() and (serve_dir / "model.safetensors.index.json").exists():
        # Ensure mtp.safetensors symlink is present
        mtp_dst = serve_dir / "mtp.safetensors"
        if not mtp_dst.exists() and (base_snap / "mtp.safetensors").exists():
            mtp_dst.symlink_to(base_snap / "mtp.safetensors")
        print(f"[Turbo vLLM] Reusing cached {quant_mode} checkpoint: {serve_dir}", flush=True)
        return str(serve_dir), base_snap

    tmp_dir = Path(f"/tmp/build_{ckpt_slug}_{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    base_hf_qcfg = json.loads((base_snap / "hf_quant_config.json").read_text(encoding="utf-8"))
    groups = base_hf_qcfg["model"]["parameter_groups"]
    fp32_names: set[str] = set()
    nvfp4_names: set[str] = set()
    mxfp8_names: set[str] = set()
    for g in groups:
        if g.get("output_dtype") == "float32":
            fp32_names.update(g["tensors"])
        elif g.get("compute_dtype") == "nvfp4":
            nvfp4_names.update(g["tensors"])
        elif g.get("compute_dtype") == "mxfp8":
            mxfp8_names.update(g["tensors"])

    if quant_mode == "mxfp8":
        out_qcfg = json.loads(json.dumps(base_hf_qcfg))
        all_exp = sorted(nvfp4_names | mxfp8_names)
        for g in out_qcfg["model"]["parameter_groups"]:
            if g.get("compute_dtype") == "nvfp4":
                g["tensors"] = []
            elif g.get("compute_dtype") == "mxfp8":
                g["tensors"] = all_exp
        out_qcfg["model"]["parameter_groups"] = [g for g in out_qcfg["model"]["parameter_groups"] if g["tensors"]]
        mxfp8_targets = set(all_exp)
        nvfp4_targets: set[str] = set()
    elif quant_mode == "nvfp4":
        out_qcfg = base_hf_qcfg
        nvfp4_targets = nvfp4_names
        mxfp8_targets = mxfp8_names
    elif quant_mode == "none":
        # Serve the merged BF16 expert weights as they are: drop the quantised groups from the config.
        out_qcfg = json.loads(json.dumps(base_hf_qcfg))
        out_qcfg["model"]["parameter_groups"] = [
            g for g in out_qcfg["model"]["parameter_groups"] if g.get("compute_dtype") not in ("nvfp4", "mxfp8")
        ]
        nvfp4_targets = set()
        mxfp8_targets = set()
    else:
        raise ValueError(f"Unknown quant_mode={quant_mode!r}")

    # Copy tokenizer & metadata from checkpoint, exact release config.json & mtp.safetensors from base_snap
    for item in p.iterdir():
        if (
            item.name.endswith(".safetensors")
            or item.name in ("config.json", "model.safetensors.index.json", "resume_adapter")
            or item.name.startswith("optimizer")
        ):
            continue
        if item.is_file():
            shutil.copy2(item, tmp_dir / item.name)
    shutil.copy2(base_snap / "config.json", tmp_dir / "config.json")
    (tmp_dir / "hf_quant_config.json").write_text(json.dumps(out_qcfg, indent=2), encoding="utf-8")
    if (base_snap / "mtp.safetensors").exists():
        (tmp_dir / "mtp.safetensors").symlink_to(base_snap / "mtp.safetensors")

    def quantize_mxfp8_gpu(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        E, N, K = w_bf16.shape
        assert K % 32 == 0
        w = w_bf16.to(device="cuda", dtype=torch.float32)
        blocks = w.view(E, N, K // 32, 32)
        amax = blocks.abs().amax(dim=-1)
        exp = torch.ceil(torch.log2(amax.clamp(min=1e-30) / 448.0)).clamp(-127.0, 127.0)
        scale_u8 = (exp + 127.0).to(torch.uint8)
        inv_scale = torch.exp2(-exp).unsqueeze(-1)
        w_fp8 = (blocks * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(E, N, K)
        return w_fp8.cpu(), scale_u8.cpu()

    # E2M1 positive levels [0..7] for exact fouroversix_mae NVFP4 quantization on GPU
    _e2m1_levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda", dtype=torch.float32)

    def _e2m1_quant_dequant(vals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact round-to-nearest-even E2M1 codes (uint8 0..15) and float32 reconstructed values."""
        a = vals.abs()
        code = torch.where(
            a <= 0.25,
            0,
            torch.where(
                a < 0.75,
                1,
                torch.where(
                    a <= 1.25,
                    2,
                    torch.where(
                        a < 1.75,
                        3,
                        torch.where(
                            a <= 2.5,
                            4,
                            torch.where(a < 3.5, 5, torch.where(a <= 5.0, 6, 7)),
                        ),
                    ),
                ),
            ),
        ).to(torch.uint8)
        mag = _e2m1_levels[code.long()]
        neg = vals < 0
        signed_code = code | (neg.to(torch.uint8) << 3)
        recon = torch.where(neg, -mag, mag)
        return signed_code, recon

    def quantize_nvfp4_gpu(
        w_bf16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Quantize [E, N, K] BF16 -> release NVFP4 (fouroversix_mae, outer_scale = amax / 2688.0)."""
        E, N, K = w_bf16.shape
        assert K % 16 == 0
        denom = 2688.0  # 448.0 * 6.0 (exact E4M3_MAX * E2M1_MAX)
        w = w_bf16.to(device="cuda", dtype=torch.float32)
        expert_amax = w.abs().amax(dim=(1, 2)).clamp(min=1e-12)  # [E]
        outer_scale = expert_amax / denom  # [E]

        # Process in chunks of 32 experts to keep peak VRAM tiny
        packed_chunks = []
        scale_chunks = []
        err_sq_sum = 0.0
        ref_sq_sum = 0.0
        for e0 in range(0, E, 32):
            e1 = min(e0 + 32, E)
            we = w[e0:e1].view(e1 - e0, N, K // 16, 16)
            os_e = outer_scale[e0:e1, None, None, None]  # [c, 1, 1, 1]
            bmax = we.abs().amax(dim=-1, keepdim=True)  # [c, N, K//16, 1]

            s6_fp8 = (bmax / (6.0 * os_e)).clamp(max=448.0).to(torch.float8_e4m3fn)
            s4_fp8 = (bmax / (4.0 * os_e)).clamp(max=448.0).to(torch.float8_e4m3fn)
            s6 = s6_fp8.float() * os_e
            s4 = s4_fp8.float() * os_e

            inv6 = torch.where(s6 > 0, 1.0 / s6, torch.zeros_like(s6))
            inv4 = torch.where(s4 > 0, 1.0 / s4, torch.zeros_like(s4))

            c6, r6 = _e2m1_quant_dequant(we * inv6)
            c4, r4 = _e2m1_quant_dequant(we * inv4)
            rec6 = r6 * s6
            rec4 = r4 * s4
            err6 = (rec6 - we).abs().sum(dim=-1, keepdim=True)
            err4 = (rec4 - we).abs().sum(dim=-1, keepdim=True)
            use4 = err4 < err6

            codes = torch.where(use4, c4, c6).view(e1 - e0, N, K)
            scales = torch.where(use4.squeeze(-1), s4_fp8.squeeze(-1), s6_fp8.squeeze(-1))
            packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
            best_rec = torch.where(use4, rec4, rec6)
            err_sq_sum += float((best_rec - we).pow(2).sum().item())
            ref_sq_sum += float(we.pow(2).sum().item())
            packed_chunks.append(packed.cpu())
            scale_chunks.append(scales.cpu())

        rel_rmse = (err_sq_sum / max(ref_sq_sum, 1e-12)) ** 0.5
        denom_t = torch.tensor([denom], dtype=torch.float32)
        return (
            torch.cat(packed_chunks, dim=0),
            torch.cat(scale_chunks, dim=0),
            expert_amax.cpu(),
            denom_t,
            rel_rmse,
        )

    t_conv = time.time()
    src_index = json.loads((p / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_files = sorted(set(src_index["weight_map"].values()))
    new_weight_map: dict[str, str] = {}
    n_nvfp4 = 0
    n_mxfp8 = 0
    nvfp4_rmses: list[float] = []

    for sf in shard_files:
        sd = load_file(str(p / sf), device="cpu")
        out_sd: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k in nvfp4_targets and v.dtype == torch.bfloat16:
                w_p, w_s, w_amax, w_den, rmse = quantize_nvfp4_gpu(v)
                out_sd[k] = w_p
                out_sd[f"{k}_scale"] = w_s
                out_sd[f"{k}_amax"] = w_amax
                out_sd[f"{k}_outer_scale_denominator"] = w_den
                new_weight_map[k] = sf
                new_weight_map[f"{k}_scale"] = sf
                new_weight_map[f"{k}_amax"] = sf
                new_weight_map[f"{k}_outer_scale_denominator"] = sf
                n_nvfp4 += 1
                nvfp4_rmses.append(rmse)
            elif k in mxfp8_targets and v.dtype == torch.bfloat16:
                w_fp8, w_scale = quantize_mxfp8_gpu(v)
                out_sd[k] = w_fp8
                out_sd[f"{k}_scale"] = w_scale
                new_weight_map[k] = sf
                new_weight_map[f"{k}_scale"] = sf
                n_mxfp8 += 1
            elif k in fp32_names and v.dtype != torch.float32:
                out_sd[k] = v.to(torch.float32)
                new_weight_map[k] = sf
            else:
                out_sd[k] = v
                new_weight_map[k] = sf
        save_file(out_sd, str(tmp_dir / sf))
    torch.cuda.empty_cache()

    (tmp_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": src_index.get("metadata", {}), "weight_map": new_weight_map}, indent=2),
        encoding="utf-8",
    )
    mean_rmse = statistics.mean(nvfp4_rmses) if nvfp4_rmses else 0.0
    print(
        f"[Turbo vLLM] Quantized {n_nvfp4} NVFP4 (mean rel RMSE={mean_rmse:.4f}) + "
        f"{n_mxfp8} MXFP8 expert tensors in {time.time() - t_conv:.1f}s -> persisting to {serve_dir}",
        flush=True,
    )

    if not persist_to_vol:
        print(f"[Turbo vLLM] Serving freshly quantized {quant_mode} from local NVMe: {tmp_dir}", flush=True)
        return str(tmp_dir), base_snap

    serve_dir.parent.mkdir(parents=True, exist_ok=True)
    if serve_dir.exists():
        shutil.rmtree(serve_dir)
    shutil.copytree(tmp_dir, serve_dir, symlinks=True)
    ready_marker.write_text(f"quant_mode={quant_mode}\nmean_nvfp4_rmse={mean_rmse:.6f}\n", encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    halo_vol.commit()
    return str(serve_dir), base_snap


@app.function(
    image=vllm_image,
    gpu="B200:1",
    cpu=16.0,
    memory=65536,
    volumes={"/mnt/halo": halo_vol},
    timeout=180 * 60,
    retries=0,
)
def run_vllm_eval_batch(
    ckpt_path: str,
    requests_list: list[dict[str, Any]],
    concurrency: int = 64,
    max_model_len: int = 71680,
    cache_tag: str = "",
    quant_mode: str = "nvfp4",
    use_dspark: bool = True,
    kv_cache_dtype: str = "auto",
    abort_loops: bool = True,
) -> list[dict[str, Any]]:
    import asyncio
    import glob
    import subprocess
    import httpx

    halo_vol.reload()
    Path("/mnt/halo/vllm_cache").mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/inductor_cache").mkdir(parents=True, exist_ok=True)

    # Safety BF16->FP32 upcast on any residual non-expert FP32 param in vLLM's Inkling2 loader
    for mp in glob.glob("/usr/local/lib/python*/dist-packages/vllm/models/inkling2/nvidia/model.py"):
        txt = Path(mp).read_text(encoding="utf-8")
        if "checkpoint dtype {weight.dtype} != {param.dtype}" in txt:
            patched = re.sub(
                r'raise ValueError\(\s*f"\{name\}: checkpoint dtype \{weight\.dtype\} != \{param\.dtype\}"\s*\)',
                "weight = weight.to(param.dtype)",
                txt,
            )
            Path(mp).write_text(patched, encoding="utf-8")

    # Only worker 0 (or single-worker runs) writes the shared volume cache to avoid multi-worker races!
    persist_vol = (not cache_tag) or cache_tag.endswith("_w0") or ("_w" not in cache_tag)
    serve_path, _ = _prepare_served_checkpoint(ckpt_path, quant_mode=quant_mode, persist_to_vol=persist_vol)

    cmd = [
        "vllm",
        "serve",
        serve_path,
        "--served-model-name",
        ckpt_path,
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--reasoning-parser",
        "inkling",
        "--kv-cache-dtype",
        kv_cache_dtype,
        "--enable-prefix-caching",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max(concurrency + 16, 96)),
        "--gpu-memory-utilization",
        "0.95",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
    if use_dspark:
        cmd.extend(
            [
                "--speculative-config",
                json.dumps(
                    {
                        "method": "dspark",
                        "num_speculative_tokens": 7,
                        "draft_sample_method": "probabilistic",
                    }
                ),
            ]
        )

    print(f"[Turbo vLLM] Launching: {' '.join(cmd)}", flush=True)
    log_f = open("/tmp/vllm_eval.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)

    t0 = time.time()
    ready = False
    while time.time() - t0 < 900:
        if proc.poll() is not None:
            log_f.flush()
            tail = Path("/tmp/vllm_eval.log").read_text(errors="ignore")[-8000:]
            raise RuntimeError(f"vLLM exited early (rc={proc.returncode}):\n{tail}")
        try:
            r = httpx.get("http://127.0.0.1:8000/health", timeout=5.0)
            if r.status_code == 200:
                ready = True
                print(
                    f"[Turbo vLLM] Ready in {time.time() - t0:.1f}s! "
                    f"Dispatching {len(requests_list)} requests (conc={concurrency}, kv={kv_cache_dtype}, dspark={use_dspark}, loop_abort={abort_loops})...",
                    flush=True,
                )
                break
        except Exception:
            pass
        time.sleep(2.0)
    if not ready:
        proc.terminate()
        raise RuntimeError("vLLM startup timed out after 600s")

    # Persist any freshly populated vllm/inductor compile cache right after server boot!
    try:
        halo_vol.commit()
    except Exception:
        pass

    async def _run_all() -> list[dict[str, Any]]:
        cache_path = Path(f"/mnt/halo/eval_cache/{cache_tag}.jsonl") if cache_tag else None
        cached_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if cache_path.exists():
                for line in cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        if obj.get("error") is None:
                            cached_by_key[(obj["suite"], obj["item_id"], int(obj.get("seed", 42)))] = obj
                    except Exception:
                        pass
                if cached_by_key:
                    print(
                        f"[Turbo vLLM] Resuming from {cache_path}: {len(cached_by_key)}/{len(requests_list)} cached!",
                        flush=True,
                    )

        sem = asyncio.Semaphore(concurrency)
        out: list[dict[str, Any] | None] = [None] * len(requests_list)
        pending: list[tuple[int, dict[str, Any]]] = []
        for i, r in enumerate(requests_list):
            key = (r["suite"], r["item_id"], int(r.get("seed", 42)))
            if key in cached_by_key:
                obj = dict(cached_by_key[key])
                obj["idx"] = i
                out[i] = obj
            else:
                pending.append((i, r))

        done_cnt = len(requests_list) - len(pending)
        new_done_cnt = 0
        tok_total = 0
        aborted_loops = 0
        t_gen = time.time()
        cache_fh = open(cache_path, "a", encoding="utf-8") if cache_path is not None else None
        commit_lock = asyncio.Lock()

        limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(1200.0, connect=30.0), limits=limits) as client:

                async def _one(idx: int, req: dict[str, Any]) -> None:
                    nonlocal done_cnt, new_done_cnt, tok_total, aborted_loops
                    seed_val = int(req.get("seed", 42))
                    payload = {
                        "model": ckpt_path,
                        "messages": req["messages"],
                        "max_tokens": int(req["max_tokens"]),
                        "temperature": float(req.get("temperature", 1.0)),
                        "top_p": float(req.get("top_p", 0.95)),
                        "seed": seed_val,
                        "chat_template_kwargs": {"reasoning_effort": 0.9},
                        "stream": bool(abort_loops),
                    }
                    if abort_loops:
                        payload["stream_options"] = {"include_usage": True}

                    last_err = None
                    res_obj = None
                    async with sem:
                        for attempt in range(3):
                            ts = time.time()
                            try:
                                if not abort_loops:
                                    resp = await client.post("http://127.0.0.1:8000/v1/chat/completions", json=payload)
                                    resp.raise_for_status()
                                    data = resp.json()
                                    c0 = data["choices"][0]
                                    msg = c0["message"]
                                    usage = data.get("usage") or {}
                                    res_obj = {
                                        "idx": idx,
                                        "suite": req["suite"],
                                        "item_id": req["item_id"],
                                        "seed": seed_val,
                                        "content": msg.get("content") or "",
                                        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                                        "finish_reason": c0.get("finish_reason"),
                                        "prompt_tokens": usage.get("prompt_tokens", 0),
                                        "completion_tokens": usage.get("completion_tokens", 0),
                                        "latency_s": round(time.time() - ts, 2),
                                        "error": None,
                                    }
                                    break
                                else:
                                    content_parts: list[str] = []
                                    reason_parts: list[str] = []
                                    finish_reason = None
                                    p_toks = 0
                                    c_toks = 0
                                    chars_since_check = 0
                                    recent_buf = ""
                                    loop_tripped = False
                                    async with client.stream(
                                        "POST",
                                        "http://127.0.0.1:8000/v1/chat/completions",
                                        json=payload,
                                    ) as resp:
                                        resp.raise_for_status()
                                        async for raw_line in resp.aiter_lines():
                                            if not raw_line or not raw_line.startswith("data:"):
                                                continue
                                            body = raw_line[5:].strip()
                                            if body == "[DONE]":
                                                break
                                            chunk = json.loads(body)
                                            if chunk.get("usage"):
                                                p_toks = chunk["usage"].get("prompt_tokens", p_toks)
                                                c_toks = chunk["usage"].get("completion_tokens", c_toks)
                                            choices = chunk.get("choices") or []
                                            if not choices:
                                                continue
                                            c0 = choices[0]
                                            if c0.get("finish_reason"):
                                                finish_reason = c0["finish_reason"]
                                            delta = c0.get("delta") or {}
                                            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                                            cc = delta.get("content") or ""
                                            if rc:
                                                reason_parts.append(rc)
                                                recent_buf = (recent_buf + rc)[-3000:]
                                                chars_since_check += len(rc)
                                                c_toks = max(c_toks, 1)
                                            if cc:
                                                content_parts.append(cc)
                                                recent_buf = (recent_buf + cc)[-3000:]
                                                chars_since_check += len(cc)
                                            # Check loop every ~600 chars after initial warmup
                                            if chars_since_check >= 600:
                                                chars_since_check = 0
                                                if _detect_live_loop(recent_buf):
                                                    loop_tripped = True
                                                    finish_reason = "loop_aborted"
                                                    break
                                    content_str = "".join(content_parts)
                                    reason_str = "".join(reason_parts)
                                    if loop_tripped and c_toks <= 1:
                                        c_toks = max(1, (len(reason_str) + len(content_str)) // 3)
                                    res_obj = {
                                        "idx": idx,
                                        "suite": req["suite"],
                                        "item_id": req["item_id"],
                                        "seed": seed_val,
                                        "content": content_str,
                                        "reasoning": reason_str,
                                        "finish_reason": finish_reason or "stop",
                                        "prompt_tokens": p_toks,
                                        "completion_tokens": c_toks,
                                        "latency_s": round(time.time() - ts, 2),
                                        "error": None,
                                    }
                                    if loop_tripped:
                                        aborted_loops += 1
                                    break
                            except Exception as e:
                                last_err = f"{type(e).__name__}: {e}"
                                await asyncio.sleep(2.0 * (attempt + 1))

                    if res_obj is None:
                        res_obj = {
                            "idx": idx,
                            "suite": req["suite"],
                            "item_id": req["item_id"],
                            "seed": seed_val,
                            "content": "",
                            "reasoning": "",
                            "finish_reason": "error",
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "latency_s": 0.0,
                            "error": last_err,
                        }
                    out[idx] = res_obj
                    done_cnt += 1
                    new_done_cnt += 1
                    tok_total += int(res_obj["completion_tokens"])
                    if cache_fh is not None and res_obj.get("error") is None:
                        cache_fh.write(json.dumps(res_obj, ensure_ascii=False) + "\n")
                        cache_fh.flush()
                    if done_cnt % 15 == 0 or done_cnt == len(requests_list):
                        if cache_fh is not None:
                            async with commit_lock:
                                try:
                                    await halo_vol.commit.aio()
                                except Exception:
                                    pass
                        dt = max(time.time() - t_gen, 1e-3)
                        print(
                            f"[Turbo vLLM] {done_cnt}/{len(requests_list)} done in {dt:.1f}s "
                            f"({tok_total/dt:.0f} gen tok/s, avg_tok={tok_total/max(new_done_cnt, 1):.0f}, "
                            f"loop_aborts={aborted_loops})",
                            flush=True,
                        )

                await asyncio.gather(*(_one(i, r) for i, r in pending))
        finally:
            if cache_fh is not None:
                cache_fh.close()
                try:
                    await halo_vol.commit.aio()
                except Exception:
                    pass
        return [x for x in out if x is not None]

    try:
        results = asyncio.run(_run_all())
    finally:
        # Print DSpark acceptance stats from vLLM log before terminating!
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()
        try:
            log_txt = Path("/tmp/vllm_eval.log").read_text(errors="ignore")
            spec_lines = [l for l in log_txt.splitlines() if "SpecDecoding" in l or "acceptance" in l.lower() or "Avg generation throughput" in l]
            if spec_lines:
                print("[Turbo vLLM] Engine stats tail:", flush=True)
                for l in spec_lines[-6:]:
                    print("  ", l, flush=True)
        except Exception:
            pass
    return results


def _load_env_key(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    env_p = ROOT / ".env"
    if env_p.exists():
        for line in env_p.read_text().splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def grade_proof_gemini(row: dict[str, str], pred_proof: str, api_key: str) -> dict[str, Any]:
    """Grade one IMO-ProofBench v2 response 0-7 using FREE Gemini 2.5 Pro (NO maxOutputTokens cap!)."""
    import requests

    if not pred_proof.strip():
        return {"points": 0, "reward": "Incorrect", "reason": "Empty proof output"}

    prompt = (
        "You are an official International Mathematical Olympiad (IMO) coordinator grading a candidate proof.\n"
        "Grade strictly according to the reference solution and official grading guidelines on a 0-7 scale.\n"
        "Award 0 points if the core argument is fatally flawed, circular, unjustified, or incomplete.\n"
        "Official map: 0 -> Incorrect, 1-3 -> Partial, 4-6 -> Almost, 7 -> Correct.\n\n"
        f"## Problem\n{row['Problem']}\n\n"
        f"## Reference Solution\n{row['Solution']}\n\n"
        f"## Official Grading Guidelines\n{row['Grading guidelines']}\n\n"
        f"## Candidate Proof\n{pred_proof}\n\n"
        'Return ONLY a JSON object inside ```json ... ``` with keys: "points" (int 0..7), '
        '"reward" ("Incorrect"|"Partial"|"Almost"|"Correct"), "brief_reason" (1-2 sentences).'
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key={api_key}"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "thinkingConfig": {"thinkingBudget": 4096}},
    }
    for attempt in range(4):
        try:
            r = requests.post(url, json=payload, timeout=180)
            if r.status_code in (429, 500, 503):
                time.sleep(5.0 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            parts = data["candidates"][0]["content"]["parts"]
            txt = "\n".join(p.get("text", "") for p in parts if not p.get("thought"))
            from evals.imobench.run_imobench import parse_grading_json
            pts, rew = parse_grading_json(txt)
            if pts is not None:
                return {"points": pts, "reward": rew, "raw_judge": txt[:800]}
        except Exception as e:
            if attempt == 3:
                return {"points": None, "reward": None, "error": str(e)}
            time.sleep(5.0 * (attempt + 1))
    return {"points": None, "reward": None, "error": "parse_failed"}


@app.local_entrypoint()
def main(
    ckpt: str = "/mnt/halo/checkpoints/inkling2-mini-sft-64k-6kernels/checkpoint-136",
    tag: str = "sft_ep2_ckpt136_turbo",
    concurrency: int = 64,
    proof_n: int = 20,
    seeds: str = "42",
    suites: str = "proof,lean50,answer,grading",
    quant_mode: str = "nvfp4",
    use_dspark: bool = True,
    kv_cache_dtype: str = "auto",
    abort_loops: bool = True,
    num_workers: int = 1,
    smoke_n: int = 0,
    skip_proof_judge: bool = False,
    lean_tasks_path: str = "benchmarks/lean50/lean50.jsonl",
    bench_scope: str = "subset",
    proof_csv: str = "benchmarks/imobench/proofbench_v2.csv",
    answer_csv: str = "",
) -> None:
    from evals.imobench.run_imobench import (
        ANSWER_SYSTEM_PROMPT,
        PROOF_SYSTEM_PROMPT,
        answers_match,
        detect_repetition_loop,
        extract_boxed,
        load_csv,
        parse_grading_json,
        pearson_corr,
        stratified_sample,
    )
    from evals.lean.run_lean_eval import (
        LEAN_SYSTEM_PROMPT,
        extract_lean_code,
    )
    from training.pack_sft_dataset import GRADING_SYSTEM_PROMPT

    seed_list = [int(s.strip()) for s in str(seeds).split(",") if s.strip()]
    suite_set = {s.strip() for s in str(suites).split(",") if s.strip()}
    out_dir = ROOT / "results" / f"eval_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load exact Phase-1 stratified items
    ans_csv = {r["Problem ID"]: r for r in load_csv(ROOT / "benchmarks/imobench/answerbench_v2.csv")}
    base_ans_ids = [
        json.loads(l)["item_id"]
        for l in open(ROOT / "results/baseline_inkling2_mini_answer_n80/answer.jsonl", encoding="utf-8")
        if l.strip()
    ]
    ans_rows = [ans_csv[pid] for pid in base_ans_ids if pid in ans_csv]

    grad_csv = {r["Grading ID"]: r for r in load_csv(ROOT / "benchmarks/imobench/gradingbench.csv")}
    base_grad_ids = [
        json.loads(l)["item_id"]
        for l in open(ROOT / "results/baseline_inkling2_mini_grading_n120/grading.jsonl", encoding="utf-8")
        if l.strip()
    ]
    grad_rows = [grad_csv[gid] for gid in base_grad_ids if gid in grad_csv]

    lean_path = Path(lean_tasks_path)
    if not lean_path.is_absolute():
        lean_path = ROOT / lean_path
    lean_tasks = [
        json.loads(l) for l in open(lean_path, encoding="utf-8") if l.strip()
    ]

    proof_all = load_csv(ROOT / proof_csv)  # proofbench_v2 by default; any CSV with the same columns works
    proof_rows = stratified_sample("proof", proof_all, proof_n, sample_seed=42)

    # bench_scope: "subset" = the fixed stratified items (default), "full" = every benchmark row,
    # "rest" = every row NOT in the stratified subset (to complete a full run without re-paying for it).
    if bench_scope not in {"subset", "full", "rest"}:
        raise SystemExit(f"bench_scope must be subset|full|rest, got {bench_scope!r}")
    if bench_scope != "subset":
        sub_ans = {r["Problem ID"] for r in ans_rows}
        sub_grad = {r["Grading ID"] for r in grad_rows}
        sub_proof = {r["Problem ID"] for r in proof_rows}
        keep_sub = bench_scope == "full"
        ans_rows = [r for r in ans_csv.values() if keep_sub or r["Problem ID"] not in sub_ans]
        grad_rows = [r for r in grad_csv.values() if keep_sub or r["Grading ID"] not in sub_grad]
        proof_rows = [r for r in proof_all if keep_sub or r["Problem ID"] not in sub_proof]
        print(
            f"bench_scope={bench_scope}: answer={len(ans_rows)} grading={len(grad_rows)} proof={len(proof_rows)}",
            flush=True,
        )

    if answer_csv:
        # Any CSV with AnswerBench columns (Problem ID, Problem, Short Answer, Category); every row is used.
        ans_rows = load_csv(ROOT / answer_csv)
        print(f"answer_csv={answer_csv}: answer={len(ans_rows)}", flush=True)

    if smoke_n > 0:
        # Balanced smoke test across Answer + Lean + Grading (fast, tests all code paths!)
        n_a = max(4, smoke_n // 2)
        n_l = max(2, smoke_n // 4)
        n_g = max(2, smoke_n - n_a - n_l)
        ans_rows = ans_rows[:n_a]
        lean_tasks = lean_tasks[:n_l]
        grad_rows = grad_rows[:n_g]
        proof_rows = []
        suite_set.discard("proof")

    # Build LPT-ordered prompt groups (Proof -> Lean-50 -> Answer -> Grading)
    # Within each prompt group, all seeds stay contiguous to maximize --enable-prefix-caching hits!
    prompt_groups: list[list[dict[str, Any]]] = []
    meta_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    if "proof" in suite_set:
        for r in proof_rows:
            item_id = r["Problem ID"]
            meta_by_key[("proof", item_id)] = r
            prompt_groups.append(
                [
                    {
                        "suite": "proof",
                        "item_id": item_id,
                        "max_tokens": 65536,
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "seed": sd,
                        "messages": [
                            {"role": "system", "content": PROOF_SYSTEM_PROMPT},
                            {"role": "user", "content": r["Problem"]},
                        ],
                    }
                    for sd in seed_list
                ]
            )

    if "lean50" in suite_set:
        for t in lean_tasks:
            item_id = t["id"]
            meta_by_key[("lean50", item_id)] = t
            user_msg = (
                f"Prove the following Lean 4 theorem (toolchain `{t['toolchain']}`):\n\n"
                f"```lean4\n{t['formal_statement']}\n```"
            )
            prompt_groups.append(
                [
                    {
                        "suite": "lean50",
                        "item_id": item_id,
                        "max_tokens": 65536,
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "seed": sd,
                        "messages": [
                            {"role": "system", "content": LEAN_SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                        ],
                    }
                    for sd in seed_list
                ]
            )

    if "answer" in suite_set:
        for r in ans_rows:
            item_id = r["Problem ID"]
            meta_by_key[("answer", item_id)] = r
            prompt_groups.append(
                [
                    {
                        "suite": "answer",
                        "item_id": item_id,
                        "max_tokens": 65536,
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "seed": sd,
                        "messages": [
                            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                            {"role": "user", "content": r["Problem"]},
                        ],
                    }
                    for sd in seed_list
                ]
            )

    if "grading" in suite_set:
        for r in grad_rows:
            item_id = r["Grading ID"]
            meta_by_key[("grading", item_id)] = r
            user_msg = (
                f"## Problem\n{r['Problem']}\n\n"
                f"## Reference Solution\n{r['Solution']}\n\n"
                f"## Official Grading Guidelines\n{r['Grading guidelines']}\n\n"
                f"## Candidate Proof to Grade\n{r['Response']}\n\n"
                "Grade the candidate proof strictly according to the guidelines and return the JSON block."
            )
            est_prompt_tok = max(len(user_msg) // 3 + 1500, 2000)
            grad_max_tok = min(65536, max(16384, 71680 - est_prompt_tok))
            prompt_groups.append(
                [
                    {
                        "suite": "grading",
                        "item_id": item_id,
                        "max_tokens": grad_max_tok,
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "seed": sd,
                        "messages": [
                            {"role": "system", "content": GRADING_SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                        ],
                    }
                    for sd in seed_list
                ]
            )

    # Randomize prompt-group order (keeping all K seeds of each prompt contiguous for prefix caching)
    # so KV-cache occupancy & GPU utilization stay steady across Proof / Lean / Answer / Grading!
    random.Random(42).shuffle(prompt_groups)

    total_reqs = sum(len(g) for g in prompt_groups)
    print(
        f"Prepared Turbo Eval for {tag} ({ckpt}): {len(prompt_groups)} prompts x {len(seed_list)} seeds = "
        f"{total_reqs} requests | workers={num_workers} | quant={quant_mode} | dspark={use_dspark} | kv={kv_cache_dtype} | conc={concurrency}",
        flush=True,
    )

    t0 = time.time()
    if num_workers <= 1:
        reqs = [r for g in prompt_groups for r in g]
        raw_results = run_vllm_eval_batch.remote(
            ckpt,
            reqs,
            concurrency=concurrency,
            max_model_len=71680,
            cache_tag=tag,
            quant_mode=quant_mode,
            use_dspark=use_dspark,
            kv_cache_dtype=kv_cache_dtype,
            abort_loops=abort_loops,
        )
    else:
        # Round-robin interleave prompt groups across workers so every worker gets identical suite balance + full prefix reuse!
        shards: list[list[dict[str, Any]]] = [[] for _ in range(num_workers)]
        for idx_g, g in enumerate(prompt_groups):
            shards[idx_g % num_workers].extend(g)
        worker_args = [
            (
                ckpt,
                sh,
                concurrency,
                71680,
                f"{tag}_w{wi}",
                quant_mode,
                use_dspark,
                kv_cache_dtype,
                abort_loops,
            )
            for wi, sh in enumerate(shards)
            if sh
        ]
        raw_results = []
        for part in run_vllm_eval_batch.starmap(worker_args):
            raw_results.extend(part)

    gen_s = time.time() - t0
    tot_gen_tok = sum(int(x.get("completion_tokens", 0)) for x in raw_results)
    gpu_hours = (gen_s / 3600.0) * max(1, num_workers)
    est_cost = gpu_hours * 6.25
    print(
        f"\n[Turbo Modal {num_workers}x(1x B200)] Finished {len(raw_results)} gens ({tot_gen_tok:,} tok) "
        f"in {gen_s:.1f}s ({tot_gen_tok/max(gen_s,1):.0f} agg tok/s, ~${est_cost:.2f})!",
        flush=True,
    )

    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for res in raw_results:
        by_suite[res["suite"]].append(res)

    summary: dict[str, Any] = {
        "tag": tag,
        "ckpt": ckpt,
        "seeds": seed_list,
        "quant_mode": quant_mode,
        "use_dspark": use_dspark,
        "kv_cache_dtype": kv_cache_dtype,
        "abort_loops": abort_loops,
        "num_workers": num_workers,
        "gen_wall_s": round(gen_s, 1),
        "total_gen_tokens": tot_gen_tok,
        "agg_gen_tok_s": round(tot_gen_tok / max(gen_s, 1.0), 1),
        "est_gpu_cost_usd": round(est_cost, 2),
    }

    # --- GRADE SUITE 1: IMO-AnswerBench v2 (4-stage deterministic + cached Gemini 3 Flash fallback) ---
    if by_suite["answer"]:
        from evals.imobench.run_imobench import grade_decision_tree
        from evals.imobench.llm_judge import judge_routed_items

        ans_out = []
        ans_by_cat = defaultdict(lambda: [0, 0])
        routed_items = []
        for idx_a, res in enumerate(by_suite["answer"]):
            row = meta_by_key[("answer", res["item_id"])]
            full_out = (res["reasoning"] + "\n" + res["content"]).strip()
            pred = extract_boxed(res["content"]) or extract_boxed(res["reasoning"])
            verdict, reason = grade_decision_tree(pred, row["Short Answer"])
            cat = row.get("Category", "Unknown")
            rec = {
                **res,
                "category": cat,
                "gold_answer": row["Short Answer"],
                "pred_answer": pred,
                "correct": (verdict == "DEFINITELY_RIGHT"),
                "grade_verdict": verdict,
                "grade_reason": reason,
                "loop_detected": (res["finish_reason"] == "loop_aborted") or detect_repetition_loop(full_out),
            }
            ans_out.append(rec)
            if verdict == "ROUTE_TO_LLM_JUDGE":
                routed_items.append({"id": str(idx_a), "problem": row.get("Problem", ""), "gold": row["Short Answer"], "pred": pred})
        if routed_items:
            print(f"[AnswerBench] Judging {len(routed_items)} routed items via Gemini 3 Flash...", flush=True)
            j_res = judge_routed_items(routed_items, concurrency=8)
            for rid, jr in j_res.items():
                ans_out[int(rid)]["correct"] = bool(jr["equivalent"])
                ans_out[int(rid)]["grade_verdict"] = "GEMINI_RIGHT" if jr["equivalent"] else "GEMINI_WRONG"
                ans_out[int(rid)]["grade_reason"] = jr.get("reason", "")
        for rec in ans_out:
            ans_by_cat[rec["category"]][0] += int(rec["correct"])
            ans_by_cat[rec["category"]][1] += 1
        (out_dir / "answer.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ans_out) + "\n")
        ans_ok = sum(x["correct"] for x in ans_out)
        ans_trunc = sum(x["finish_reason"] in ("length", "loop_aborted") for x in ans_out)
        ans_aborted = sum(x["finish_reason"] == "loop_aborted" for x in ans_out)
        ans_toks = [x["completion_tokens"] for x in ans_out if x["completion_tokens"] > 0]
        summary["answer"] = {
            "n_samples": len(ans_out),
            "correct": ans_ok,
            "pass1_pct": round(100.0 * ans_ok / max(len(ans_out), 1), 2),
            "truncated_or_aborted": ans_trunc,
            "loop_aborted": ans_aborted,
            "mean_tokens": round(statistics.mean(ans_toks), 0) if ans_toks else 0,
            "by_cat": {k: f"{v[0]}/{v[1]} ({100*v[0]/v[1]:.1f}%)" for k, v in sorted(ans_by_cat.items())},
        }

    # --- GRADE SUITE 2: IMO-GradingBench ---
    if by_suite["grading"]:
        grad_out = []
        g_pts_gold, g_pts_pred = [], []
        rew_cls_ok = defaultdict(lambda: [0, 0])
        for res in by_suite["grading"]:
            row = meta_by_key[("grading", res["item_id"])]
            full_out = (res["reasoning"] + "\n" + res["content"]).strip()
            p_pts, p_rew = parse_grading_json(res["content"])
            if p_pts is None and res["finish_reason"] not in ("length", "loop_aborted"):
                p_pts, p_rew = parse_grading_json(full_out)
            g_pts = int(row["Points"])
            g_rew = row["Reward"]
            exact_rew = p_rew == g_rew
            rew_cls_ok[g_rew][1] += 1
            if exact_rew:
                rew_cls_ok[g_rew][0] += 1
            if p_pts is not None:
                g_pts_gold.append(g_pts)
                g_pts_pred.append(p_pts)
            grad_out.append(
                {
                    **res,
                    "gold_points": g_pts,
                    "gold_reward": g_rew,
                    "pred_points": p_pts,
                    "pred_reward": p_rew,
                    "exact_reward_match": exact_rew,
                    "abs_err": abs(p_pts - g_pts) if p_pts is not None else None,
                }
            )
        (out_dir / "grading.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in grad_out) + "\n")
        g_parsed = len(g_pts_pred)
        g_exact = sum(x["exact_reward_match"] for x in grad_out)
        g_mae = statistics.mean(abs(a - b) for a, b in zip(g_pts_gold, g_pts_pred)) if g_parsed else float("nan")
        g_r = pearson_corr(g_pts_gold, g_pts_pred) if g_parsed >= 2 else float("nan")
        summary["grading"] = {
            "n_samples": len(grad_out),
            "parsed": g_parsed,
            "acc_all_pct": round(100.0 * g_exact / max(len(grad_out), 1), 2),
            "acc_parsed_pct": round(100.0 * g_exact / max(g_parsed, 1), 2),
            "mae": round(g_mae, 3),
            "pearson_r": round(g_r, 3),
            "loop_aborted": sum(x["finish_reason"] == "loop_aborted" for x in grad_out),
            "by_class": {k: f"{v[0]}/{v[1]} ({100*v[0]/v[1]:.1f}%)" for k, v in sorted(rew_cls_ok.items())},
        }

    # --- VERIFY SUITE 3: Lean-50 via Modal cloud 16-vCPU Lean 4.27 kernel (0% laptop CPU) ---
    if by_suite["lean50"]:
        lean_gen = by_suite["lean50"]
        print(f"\n[Lean-50] Verifying {len(lean_gen)} proofs on Modal cloud Lean 4.27 kernel (0% laptop CPU)...", flush=True)
        (out_dir / "lean50_gen.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lean_gen) + "\n")

        pairs = [(res, meta_by_key[("lean50", res["item_id"])]) for res in lean_gen]
        n_v = 2 if len(pairs) > 100 else 1
        if n_v == 1:
            lean_ver = verify_lean50_modal.remote(pairs)
        else:
            shards = [pairs[i::n_v] for i in range(n_v)]
            lean_ver = []
            for part in verify_lean50_modal.map(shards):
                lean_ver.extend(part)
        (out_dir / "lean50_verified.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in lean_ver) + "\n"
        )

        lean_ok = sum(bool(x["verified"]) for x in lean_ver)
        lean_by_bench = defaultdict(lambda: [0, 0])
        lean_tax = Counter()
        for x in lean_ver:
            b = x.get("benchmark", "unknown")
            lean_by_bench[b][0] += int(bool(x["verified"]))
            lean_by_bench[b][1] += 1
            lean_tax[x.get("status", "unknown")] += 1
        summary["lean50"] = {
            "n_samples": len(lean_ver),
            "verified": lean_ok,
            "pass1_pct": round(100.0 * lean_ok / max(len(lean_ver), 1), 2),
            "truncated_or_aborted": sum(x["finish_reason"] in ("length", "loop_aborted") for x in lean_ver),
            "loop_aborted": sum(x["finish_reason"] == "loop_aborted" for x in lean_ver),
            "by_bench": {k: f"{v[0]}/{v[1]} ({100*v[0]/v[1]:.1f}%)" for k, v in sorted(lean_by_bench.items())},
            "taxonomy": dict(lean_tax.most_common(10)),
        }

    # --- SUITE 4: IMO-ProofBench v2 ---
    if by_suite["proof"]:
        proof_gen = by_suite["proof"]
        gem_key = "" if skip_proof_judge else _load_env_key("GEMINI_API_KEY")
        if gem_key:
            print(f"\n[ProofBench n={len(proof_gen)}] Grading with FREE Gemini 2.5 Pro...", flush=True)

            def _grade_p(res: dict[str, Any]) -> dict[str, Any]:
                row = meta_by_key[("proof", res["item_id"])]
                g = grade_proof_gemini(row, res["content"], gem_key)
                return {**res, "level": row.get("Level", ""), "category": row.get("Category", ""), **g}

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                proof_ver = list(ex.map(_grade_p, proof_gen))
        else:
            proof_ver = [
                {
                    **res,
                    "level": meta_by_key[("proof", res["item_id"])].get("Level", ""),
                    "category": meta_by_key[("proof", res["item_id"])].get("Category", ""),
                    "points": 0 if not res["content"].strip() else None,
                    "reward": "Incorrect" if not res["content"].strip() else None,
                }
                for res in proof_gen
            ]
        (out_dir / "proof_graded.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in proof_ver) + "\n"
        )
        p_pts = [x["points"] for x in proof_ver if x.get("points") is not None]
        summary["proof"] = {
            "n_samples": len(proof_ver),
            "graded": len(p_pts),
            "finished_non_empty": sum(bool(x["content"].strip()) for x in proof_ver),
            "truncated_or_aborted": sum(x["finish_reason"] in ("length", "loop_aborted") for x in proof_ver),
            "loop_aborted": sum(x["finish_reason"] == "loop_aborted" for x in proof_ver),
            "perfect_7of7": sum(x == 7 for x in p_pts),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n================ TURBO EVAL SUMMARY ================")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    pass
