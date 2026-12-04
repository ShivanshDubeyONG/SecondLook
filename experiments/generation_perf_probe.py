"""Generation speed probe for Qwen/Qwen2.5-1.5B-Instruct.

EXPERIMENTAL. Throwaway measurement code.

Compares single-sequence greedy generation speed with and without returned
scores/logits, plus one plain batched five-sequence run. Each measured run is
forced to exactly 64 new tokens (min_new_tokens == max_new_tokens), so the
active EOS-suppression processor is identical across modes. No softmax, entropy,
top-k or JSON work happens inside timed sections.

Reuses the pinned revision and hardened offline settings from generation_spike.py
(importing it sets USE_HUB_KERNELS=NO, HF_HUB_OFFLINE=1, etc. before transformers loads).

Run from the repository root:
    .venv\\Scripts\\python.exe experiments\\generation_perf_probe.py
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generation_spike as gs  # noqa: E402  (sets offline / no-kernel env first)

import psutil  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig  # noqa: E402

N_TOKENS = 64
ROUNDS = 3
BATCH = 5
MiB = 1024**2
DEV = gs.DEVICE

MODES = {
    "A_plain": dict(output_scores=False, output_logits=False),
    "B_scores": dict(output_scores=True, output_logits=False),
    "C_logits": dict(output_scores=False, output_logits=True),
    "D_both": dict(output_scores=True, output_logits=True),
}


def ram():
    vm = psutil.virtual_memory()
    return {"process_rss_mib": round(psutil.Process().memory_info().rss / MiB, 1),
            "system_available_mib": round(vm.available / MiB, 1)}


def main() -> int:
    snap = gs.REPO_ROOT / "hf_cache" / "hub" / "models--Qwen--Qwen2.5-1.5B-Instruct" / "snapshots" / gs.REVISION
    missing = [f for f in gs.REQUIRED_FILES if not (snap / f).is_file()]
    if not torch.cuda.is_available():
        print("FAIL: CUDA is not available to torch; these probes require an NVIDIA GPU.")
        return 1
    if missing:
        print(f"FAIL: {gs.MODEL_ID} revision {gs.REVISION} is not fully cached in hf_cache/ "
              f"(missing: {missing}). Download it first; see experiments/README.md.")
        return 1

    ram_before = ram()
    kw = dict(revision=gs.REVISION, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(gs.MODEL_ID, **kw)
    model = AutoModelForCausalLM.from_pretrained(
        gs.MODEL_ID, dtype=gs.DTYPE, device_map=DEV, use_kernels=False, **kw)
    model.eval()
    ram_loaded = ram()

    orig = model.generation_config
    eos = orig.eos_token_id
    eos_ids = sorted(set(eos if isinstance(eos, list) else [eos]))
    pad_id = orig.pad_token_id if orig.pad_token_id is not None else tok.pad_token_id
    samp = {k: getattr(orig, k) for k in ("temperature", "top_p", "top_k", "repetition_penalty")}
    model.generation_config = GenerationConfig(bos_token_id=orig.bos_token_id, eos_token_id=eos_ids, pad_token_id=pad_id)

    print(f"revision={gs.REVISION}  attn_implementation={model.config._attn_implementation}  "
          f"config.use_cache={model.config.use_cache}  hub_kernels={bool(getattr(model, 'use_kernels', False))}  "
          f"device={next(model.parameters()).device}  dtype={next(model.parameters()).dtype}")

    # Tokenize once, before any timing.
    prompt = tok.apply_chat_template([{"role": "user", "content": gs.QUESTION}],
                                     add_generation_prompt=True, tokenize=False)
    inputs = tok(prompt, return_tensors="pt").to(DEV)
    plen = inputs["input_ids"].shape[1]
    print(f"prompt tokens={plen}  forced new tokens={N_TOKENS}")

    def cfg(**extra):
        base = dict(do_sample=False, repetition_penalty=1.0, max_new_tokens=N_TOKENS, min_new_tokens=N_TOKENS,
                    use_cache=True, eos_token_id=eos_ids, pad_token_id=pad_id, return_dict_in_generate=True)
        base.update(extra)
        return GenerationConfig(**base)

    cfgs = {m: cfg(**o) for m, o in MODES.items()}
    assert all(c.use_cache is True for c in cfgs.values())
    batch_cfg = cfg(do_sample=True, num_return_sequences=BATCH, **samp,
                    output_scores=False, output_logits=False)

    def run(c):
        torch.cuda.synchronize(DEV)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inputs, generation_config=c)
        torch.cuda.synchronize(DEV)
        return time.perf_counter() - t0, out

    # Warm-up (unmeasured): one run of the heaviest mode, one batched run.
    run(cfgs["D_both"])
    run(batch_cfg)

    lat = {m: [] for m in MODES}
    peak = {m: 0.0 for m in MODES}
    order_log = []
    names = list(MODES)
    for r in range(ROUNDS):
        order = names[r % len(names):] + names[:r % len(names)]  # rotate start each round
        order_log.append(order)
        for m in order:
            torch.cuda.reset_peak_memory_stats(DEV)
            t, out = run(cfgs[m])
            new = out.sequences.shape[1] - plen
            assert new == N_TOKENS, (m, new)
            if m != "A_plain":
                assert (out.scores is not None) == MODES[m]["output_scores"]
                assert (out.logits is not None) == MODES[m]["output_logits"]
            lat[m].append(t)
            peak[m] = max(peak[m], torch.cuda.max_memory_allocated(DEV) / MiB)
            del out

    blat, bpeak = [], 0.0
    for _ in range(ROUNDS):
        torch.cuda.reset_peak_memory_stats(DEV)
        t, out = run(batch_cfg)
        assert out.sequences.shape == (BATCH, plen + N_TOKENS), out.sequences.shape
        blat.append(t)
        bpeak = max(bpeak, torch.cuda.max_memory_allocated(DEV) / MiB)
        del out

    print(f"\ninterleaved order per round: {order_log}\n")
    print(f"{'mode':<10} {'runs (s)':<26} {'median s':>9} {'tok/s':>7} {'ms/tok':>7} {'peak VRAM MiB':>14}")
    base = statistics.median(lat["A_plain"])
    for m in MODES:
        med = statistics.median(lat[m])
        print(f"{m:<10} {', '.join(f'{x:.3f}' for x in lat[m]):<26} {med:>9.3f} {N_TOKENS / med:>7.2f} "
              f"{1000 * med / N_TOKENS:>7.1f} {peak[m]:>14.1f}   ({(med / base - 1) * 100:+.1f}% vs A)")
    bmed = statistics.median(blat)
    print(f"{'batch5':<10} {', '.join(f'{x:.3f}' for x in blat):<26} {bmed:>9.3f} {BATCH * N_TOKENS / bmed:>7.2f} "
          f"{1000 * bmed / N_TOKENS:>7.1f} {bpeak:>14.1f}   (aggregate tok/s; ms per decoding step)")
    print(f"\nRAM before load: {ram_before}\nRAM after load:  {ram_loaded}\nRAM end:         {ram()}")
    print(f"VRAM end: allocated={torch.cuda.memory_allocated(DEV) / MiB:.1f} MiB, "
          f"reserved={torch.cuda.memory_reserved(DEV) / MiB:.1f} MiB")
    return 0


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    sys.exit(main())
