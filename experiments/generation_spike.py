"""Generation feasibility spike for Qwen/Qwen2.5-1.5B-Instruct.

EXPERIMENTAL. Throwaway measurement code, not production architecture.

Measures load time, memory and generation speed; validates that per-step scores
can be recovered; and investigates probability mass on model-vocabulary IDs that
have no tokenizer entry (the "vocabulary tail"). The tail analysis computes
entropy two ways for comparison only. It does NOT choose an entropy policy.

All decoding and sampling settings are PROVISIONAL, chosen only for this spike.
Runs fully offline against the already-downloaded model revision.

Run from the repository root:
    .venv\\Scripts\\python.exe experiments\\generation_spike.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Must be set before transformers / huggingface_hub are imported.
os.environ["USE_HUB_KERNELS"] = "NO"  # never download/execute third-party hub kernels
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "hf_cache"))  # git-ignored

import json  # noqa: E402
import logging  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import psutil  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
REQUIRED_FILES = (
    "config.json", "generation_config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
)
DEVICE = "cuda:0"
DTYPE = torch.bfloat16
QUESTION = (
    "In two sentences, explain why Earth has seasons and why distance from the Sun "
    "is not the main cause."
)
SYSTEM_PROMPT = None  # provisional: rely on the chat template's default system prompt
MAX_NEW_TOKENS = 48  # provisional
MEASURED_GREEDY_RUNS = 3
NUM_SAMPLES = 5
SAMPLE_SEED = 1234  # provisional
TOP_K_ALTERNATIVES = 10
OUT_DIR = REPO_ROOT / "artifacts" / "feasibility"
MiB = 1024**2


# --------------------------------------------------------------------------- helpers
def ram() -> dict:
    vm = psutil.virtual_memory()
    return {
        "process_rss_mib": round(psutil.Process().memory_info().rss / MiB, 1),
        "system_available_mib": round(vm.available / MiB, 1),
        "system_total_mib": round(vm.total / MiB, 1),
    }


def vram() -> dict:
    return {
        "allocated_mib": round(torch.cuda.memory_allocated(DEVICE) / MiB, 1),
        "reserved_mib": round(torch.cuda.memory_reserved(DEVICE) / MiB, 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(DEVICE) / MiB, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(DEVICE) / MiB, 1),
    }


def timed(fn):
    torch.cuda.synchronize(DEVICE)
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize(DEVICE)
    return out, time.perf_counter() - t0


def count_generated(ids: list[int], eos_ids: set[int]) -> tuple[int, bool]:
    """Tokens generated up to and including the first EOS; and whether EOS was reached."""
    for i, t in enumerate(ids):
        if t in eos_ids:
            return i + 1, True
    return len(ids), False


class WarningCapture(logging.Handler):
    """Collects transformers log warnings and Python warnings emitted during a block."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(f"[log] {record.getMessage()}")

    def __enter__(self):
        logging.getLogger("transformers").addHandler(self)
        self._wctx = warnings.catch_warnings(record=True)
        self._wlist = self._wctx.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        self._wctx.__exit__(*exc)
        logging.getLogger("transformers").removeHandler(self)
        self.messages += [f"[warn] {w.category.__name__}: {w.message}" for w in self._wlist]


def entropy_nats(logp: torch.Tensor) -> float:
    return float(-(logp.exp() * logp).sum())


# --------------------------------------------------------------------------- main
def main() -> int:
    if not torch.cuda.is_available():
        print("FAIL: CUDA is not available to torch; these probes require an NVIDIA GPU.")
        return 1

    # ---- confirm required files are cached for the pinned revision --------------
    snap = REPO_ROOT / "hf_cache" / "hub" / "models--Qwen--Qwen2.5-1.5B-Instruct" / "snapshots" / REVISION
    missing = [f for f in REQUIRED_FILES if not (snap / f).is_file()]
    if missing:
        print(f"FAIL: {MODEL_ID} revision {REVISION} is not fully cached in hf_cache/ "
              f"(missing: {missing}). Download it first; see experiments/README.md.")
        return 1

    result: dict = {
        "experimental": True,
        "note": "Feasibility spike. Decoding/sampling settings provisional. "
                "Entropy computed two ways for comparison only; no entropy policy chosen.",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(DEVICE),
            "env": {k: os.environ.get(k) for k in (
                "USE_HUB_KERNELS", "HF_HUB_DISABLE_XET", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")},
        },
        "model_id": MODEL_ID,
        "revision": REVISION,
        "required_files_present": list(REQUIRED_FILES),
        "dtype": str(DTYPE),
        "question": QUESTION,
        "system_prompt": SYSTEM_PROMPT,
        "max_new_tokens": MAX_NEW_TOKENS,
    }

    # ---- cold load (offline, pinned revision, no remote code, no hub kernels) ---
    result["ram_before_load"] = ram()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    load_kwargs = dict(revision=REVISION, local_files_only=True, trust_remote_code=False)

    def load():
        tok = AutoTokenizer.from_pretrained(MODEL_ID, **load_kwargs)
        mdl = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=DTYPE, device_map=DEVICE, use_kernels=False, **load_kwargs)
        mdl.eval()
        return tok, mdl

    with WarningCapture() as load_warn:
        (tokenizer, model), t_load = timed(load)
    result["load"] = {
        "seconds": round(t_load, 2),
        "kwargs": {**load_kwargs, "use_kernels": False, "device_map": DEVICE},
        "warnings": load_warn.messages,
    }
    result["ram_after_load"] = ram()
    result["vram_after_load"] = vram()

    vocab_model = model.config.vocab_size
    vocab_tok = len(tokenizer)
    result["model_info"] = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "param_device": str(next(model.parameters()).device),
        "param_dtype": str(next(model.parameters()).dtype),
        "hub_kernels_enabled": bool(getattr(model, "use_kernels", False)),
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "config_vocab_size": vocab_model,
        "tokenizer_len": vocab_tok,
        "tail_ids": [vocab_tok, vocab_model - 1],
        "tail_size": vocab_model - vocab_tok,
        "original_default_generation_config": model.generation_config.to_dict(),
    }
    print(f"Loaded offline rev {REVISION[:12]} in {t_load:.2f}s on "
          f"{result['model_info']['param_device']} ({result['model_info']['param_dtype']}); "
          f"hub kernels: {result['model_info']['hub_kernels_enabled']}")

    # ---- clean generation defaults: keep only special-token ids -----------------
    orig = model.generation_config
    eos = orig.eos_token_id
    eos_ids = sorted(set(eos if isinstance(eos, list) else [eos]))
    pad_id = orig.pad_token_id if orig.pad_token_id is not None else tokenizer.pad_token_id
    sampling_defaults = {k: getattr(orig, k) for k in ("temperature", "top_p", "top_k", "repetition_penalty")}
    model.generation_config = GenerationConfig(
        bos_token_id=orig.bos_token_id, eos_token_id=eos_ids, pad_token_id=pad_id)

    # ---- prompt ---------------------------------------------------------------
    messages = ([{"role": "system", "content": SYSTEM_PROMPT}] if SYSTEM_PROMPT else []) + [
        {"role": "user", "content": QUESTION}]
    prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(DEVICE)
    prompt_len = inputs["input_ids"].shape[1]
    result["prompt"] = {"rendered": prompt_text, "token_count": prompt_len}

    # ---- greedy: explicit clean config ----------------------------------------
    greedy_cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        repetition_penalty=1.0,
        eos_token_id=eos_ids,
        pad_token_id=pad_id,
        return_dict_in_generate=True,
        output_scores=True,
        output_logits=True,
    )
    result["greedy_generation_config"] = {
        k: v for k, v in greedy_cfg.to_diff_dict().items() if not k.startswith("transformers_version")}

    def greedy():
        with torch.inference_mode():
            return model.generate(**inputs, generation_config=greedy_cfg)

    with WarningCapture() as warm_warn:
        _ , t_warm = timed(greedy)  # unmeasured warm-up
    print(f"Warm-up done ({t_warm:.2f}s, not counted)")

    torch.cuda.reset_peak_memory_stats(DEVICE)
    runs = []
    with WarningCapture() as greedy_warn:
        for i in range(MEASURED_GREEDY_RUNS):
            out, t = timed(greedy)
            ids = out.sequences[0, prompt_len:].tolist()
            n, hit_eos = count_generated(ids, set(eos_ids))
            runs.append({"run": i + 1, "latency_s": t, "tokens": n, "eos_reached": hit_eos,
                         "ids": ids[:n], "out": out if i == 0 else None})
            print(f"Greedy run {i + 1}: {n} tokens in {t:.3f}s ({n / t:.1f} tok/s), EOS reached: {hit_eos}")
    greedy_vram = vram()

    lat = [r["latency_s"] for r in runs]
    toks = [r["tokens"] for r in runs]
    result["greedy_benchmark"] = {
        "warmup_latency_s_unmeasured": round(t_warm, 4),
        "runs": [{k: (round(v, 4) if k == "latency_s" else v) for k, v in r.items() if k not in ("ids", "out")}
                 for r in runs],
        "median_latency_s": round(statistics.median(lat), 4),
        "generated_tokens_per_run": toks,
        "tokens_per_s_per_run": [round(n / t, 2) for n, t in zip(toks, lat)],
        "sustained_tokens_per_s": round(sum(toks) / sum(lat), 2),
        "all_runs_identical_token_ids": all(r["ids"] == runs[0]["ids"] for r in runs),
        "vram_after_runs": greedy_vram,
        "warnings_warmup": warm_warn.messages,
        "warnings_measured": greedy_warn.messages,
    }

    # ---- score validation + vocabulary-tail analysis (run 1) -------------------
    out = runs[0]["out"]
    sel = out.sequences[0, prompt_len:]
    scores, logits = out.scores, out.logits
    n_steps = len(scores)
    steps = []
    for i in range(n_steps):
        raw = logits[i][0].float()
        logp_full = torch.log_softmax(raw, dim=-1)
        tail_mass = float(logp_full[vocab_tok:].exp().sum())
        logp_valid = torch.log_softmax(raw[:vocab_tok], dim=-1)  # exclude tail, renormalize
        top_p, top_i = logp_full.exp().topk(TOP_K_ALTERNATIVES)
        top = [{"token_id": int(t), "token": tokenizer.convert_ids_to_tokens(int(t)) if int(t) < vocab_tok else None,
                "text": tokenizer.decode([int(t)]) if int(t) < vocab_tok else None,
                "prob": float(p), "in_tail": int(t) >= vocab_tok}
               for p, t in zip(top_p.tolist(), top_i.tolist())]
        tail_max_id = vocab_tok + int(raw[vocab_tok:].argmax())
        steps.append({
            "step": i,
            "selected_id": int(sel[i]),
            "selected_text": tokenizer.decode([int(sel[i])]),
            "tail_mass": tail_mass,
            "max_single_tail_prob": float(logp_full[vocab_tok:].exp().max()),
            "max_tail_id": tail_max_id,
            "entropy_full_vocab_nats": entropy_nats(logp_full),
            "entropy_valid_renorm_nats": entropy_nats(logp_valid),
            "top_alternatives": top,
        })

    tail_masses = [s["tail_mass"] for s in steps]
    ent_diff = [s["entropy_full_vocab_nats"] - s["entropy_valid_renorm_nats"] for s in steps]
    result["score_validation"] = {
        "num_score_tensors": n_steps,
        "num_logit_tensors": len(logits),
        "generated_positions": int(sel.shape[0]),
        "one_score_per_generated_token": n_steps == int(sel.shape[0]),
        "vocab_dim": int(scores[0].shape[-1]),
        "vocab_dim_matches_config_vocab_size": int(scores[0].shape[-1]) == vocab_model,
        "greedy_argmax_matches_selected_ids": all(int(scores[i][0].argmax()) == int(sel[i]) for i in range(n_steps)),
        "processed_scores_vs_raw_logits_max_abs_diff": max(
            float((scores[i][0].float() - logits[i][0].float()).abs().max()) for i in range(n_steps)),
        "selected_ids_all_below_tokenizer_len": all(int(t) < vocab_tok for t in sel),
        "full_tensors_stored": False,
    }
    result["vocab_tail_analysis"] = {
        "basis": "raw logits (output_logits), softmax at temperature 1 over the full model vocabulary",
        "tail_ids": f"[{vocab_tok}, {vocab_model - 1}] ({vocab_model - vocab_tok} ids)",
        "steps_analysed": n_steps,
        "tail_mass_max": max(tail_masses),
        "tail_mass_mean": statistics.fmean(tail_masses),
        "max_single_tail_prob": max(s["max_single_tail_prob"] for s in steps),
        "tail_id_in_top_alternatives_any_step": any(a["in_tail"] for s in steps for a in s["top_alternatives"]),
        "entropy_full_minus_valid_nats_max_abs": max(abs(d) for d in ent_diff),
        "entropy_full_minus_valid_nats_mean": statistics.fmean(ent_diff),
        "entropy_full_vocab_nats_mean": statistics.fmean(s["entropy_full_vocab_nats"] for s in steps),
        "entropy_valid_renorm_nats_mean": statistics.fmean(s["entropy_valid_renorm_nats"] for s in steps),
        "top_k_alternatives": TOP_K_ALTERNATIVES,
    }
    greedy_ids = runs[0]["ids"]
    result["primary"] = {
        "answer": tokenizer.decode(greedy_ids, skip_special_tokens=True),
        "generated_tokens": runs[0]["tokens"],
        "eos_reached": runs[0]["eos_reached"],
        "steps": steps,
    }
    del runs, out, scores, logits
    torch.cuda.empty_cache()

    # ---- five samples, one batched call ---------------------------------------
    sample_cfg = GenerationConfig(
        do_sample=True,
        temperature=sampling_defaults["temperature"],
        top_p=sampling_defaults["top_p"],
        top_k=sampling_defaults["top_k"],
        repetition_penalty=sampling_defaults["repetition_penalty"],
        num_return_sequences=NUM_SAMPLES,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=eos_ids,
        pad_token_id=pad_id,
        return_dict_in_generate=True,
    )
    result["sample_generation_config"] = {
        "source": "values copied from the model's original default generation_config (provisional)",
        **sampling_defaults, "num_return_sequences": NUM_SAMPLES, "seed": SAMPLE_SEED, "batched": True,
    }
    torch.manual_seed(SAMPLE_SEED)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    with WarningCapture() as sample_warn, torch.inference_mode():
        sout, ts = timed(lambda: model.generate(**inputs, generation_config=sample_cfg))
    samples, total = [], 0
    for row in sout.sequences[:, prompt_len:].tolist():
        n, hit_eos = count_generated(row, set(eos_ids))
        total += n
        samples.append({"answer": tokenizer.decode(row[:n], skip_special_tokens=True),
                        "generated_tokens": n, "eos_reached": hit_eos})
    result["samples"] = {
        "answers": samples,
        "wall_latency_s": round(ts, 4),
        "generated_tokens_per_sample": [s["generated_tokens"] for s in samples],
        "total_generated_tokens": total,
        "aggregate_tokens_per_s": round(total / ts, 2),
        "vram_after": vram(),
        "warnings": sample_warn.messages,
    }
    result["ram_end"] = ram()

    # ---- save (atomic) --------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"generation_spike_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)

    # ---- print ----------------------------------------------------------------
    print("\n=== OUTPUTS ===")
    print(f"Q: {QUESTION}")
    print(f"Greedy ({result['primary']['generated_tokens']} tok, EOS={result['primary']['eos_reached']}):\n  "
          f"{result['primary']['answer']!r}")
    for i, s in enumerate(samples):
        print(f"Sample {i + 1} ({s['generated_tokens']} tok, EOS={s['eos_reached']}):\n  {s['answer']!r}")
    show = lambda d: print(json.dumps(d, indent=2, ensure_ascii=False))  # noqa: E731
    print("\n=== LOAD / MEMORY ===")
    show({k: result[k] for k in ("load", "ram_before_load", "ram_after_load", "vram_after_load", "ram_end")})
    print("\n=== GREEDY BENCHMARK ===")
    show(result["greedy_benchmark"])
    print("\n=== SAMPLES ===")
    show({k: v for k, v in result["samples"].items() if k != "answers"})
    print("\n=== SCORE VALIDATION ===")
    show(result["score_validation"])
    print("\n=== VOCAB TAIL ===")
    show(result["vocab_tail_analysis"])
    print(f"\nSaved: {path.relative_to(REPO_ROOT)} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    sys.exit(main())
