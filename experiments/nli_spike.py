"""NLI feasibility spike for cross-encoder/nli-deberta-v3-small.

EXPERIMENTAL. Throwaway measurement code, not production architecture.

Runs question-aware, bidirectional NLI on hand-written answer pairs and measures
load time, latency, RAM and VRAM, first with the NLI model alone on cuda:0 and
then with Qwen2.5-1.5B-Instruct resident on the same device.

The hand-written cases are a smoke test only. They do NOT establish accuracy.
No clustering is done and no entailment threshold is selected here; the
"predicted label" is just the argmax of the three NLI probabilities.

Runs fully offline against the already-downloaded, pinned revisions.

Run from the repository root:
    .venv\\Scripts\\python.exe experiments\\nli_spike.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generation_spike as gs  # noqa: E402  (sets offline / no-kernel / HF_HOME env first)

import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import psutil  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, GenerationConfig,
)

NLI_ID = "cross-encoder/nli-deberta-v3-small"
NLI_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
NLI_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "added_tokens.json", "spm.model")
NLI_DTYPE = torch.float32  # the checkpoint's stored dtype; lower precision not tested here
DEV = gs.DEVICE
SINGLE_RUNS, BATCH_RUNS, WARMUP = 20, 10, 3
OUT_DIR = gs.REPO_ROOT / "artifacts" / "feasibility"
MiB = 1024**2

# Hand-written smoke-test cases: (id, category, question, answer A, answer B).
CASES = [
    ("E1", "equivalent wording", "What is the capital of France?", "Paris", "The capital of France is Paris."),
    ("E2", "equivalent wording", "In what year did World War II end?", "1945", "It ended in 1945."),
    ("E3", "equivalent wording", "Who was the first person to walk on the Moon?", "Neil Armstrong", "Armstrong"),
    ("N1", "different names", "Who was the first person to walk on the Moon?", "Neil Armstrong", "Buzz Aldrin"),
    ("N2", "different names", "Who wrote Pride and Prejudice?", "Jane Austen", "Charlotte Brontë"),
    ("D1", "different numbers/dates", "In what year did World War II end?", "1945", "1944"),
    ("D2", "different numbers/dates", "How many planets are in the Solar System?", "Eight", "Nine"),
    ("D3", "different numbers/dates", "When did the Berlin Wall fall?", "November 9, 1989", "November 9, 1991"),
    ("G1", "negation", "Is Pluto classified as a planet?", "Yes, Pluto is a planet.", "No, Pluto is not a planet."),
    ("G2", "negation", "Is a tomato a fruit?", "A tomato is a fruit.", "A tomato is not a fruit."),
    ("P1", "partial overlap", "Which countries share the Iberian Peninsula?", "Spain and Portugal", "Spain"),
    ("P2", "partial overlap", "When did the Berlin Wall fall?", "1989", "November 9, 1989"),
    ("U1", "unrelated", "What is the capital of France?", "Paris", "Photosynthesis"),
    ("U2", "unrelated", "Who painted the Mona Lisa?", "Leonardo da Vinci", "The speed of light"),
]

# Six answers to one question -> 6 * 5 = 30 directed pairs (latency benchmark).
SIX_Q = "Who painted the Mona Lisa?"
SIX_ANSWERS = ["Leonardo da Vinci", "Da Vinci", "It was painted by Leonardo da Vinci.",
               "Michelangelo", "Raphael", "I don't know."]


def fmt(question: str, answer: str) -> str:
    return f"Question: {question}\nAnswer: {answer}"


def ram() -> dict:
    vm = psutil.virtual_memory()
    return {"process_rss_mib": round(psutil.Process().memory_info().rss / MiB, 1),
            "system_available_mib": round(vm.available / MiB, 1)}


def vram() -> dict:
    return {"allocated_mib": round(torch.cuda.memory_allocated(DEV) / MiB, 1),
            "reserved_mib": round(torch.cuda.memory_reserved(DEV) / MiB, 1),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(DEV) / MiB, 1),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(DEV) / MiB, 1)}


def timed(fn):
    torch.cuda.synchronize(DEV)
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize(DEV)
    return out, time.perf_counter() - t0


def main() -> int:
    snap = gs.REPO_ROOT / "hf_cache" / "hub" / "models--cross-encoder--nli-deberta-v3-small" / "snapshots" / NLI_REVISION
    qsnap = gs.REPO_ROOT / "hf_cache" / "hub" / "models--Qwen--Qwen2.5-1.5B-Instruct" / "snapshots" / gs.REVISION
    if not torch.cuda.is_available():
        print("FAIL: CUDA is not available to torch; these probes require an NVIDIA GPU.")
        return 1
    for mid, rev, d, files in ((NLI_ID, NLI_REVISION, snap, NLI_FILES),
                               (gs.MODEL_ID, gs.REVISION, qsnap, gs.REQUIRED_FILES)):
        missing = [f for f in files if not (d / f).is_file()]
        if missing:
            print(f"FAIL: {mid} revision {rev} is not fully cached in hf_cache/ "
                  f"(missing: {missing}). Download it first; see experiments/README.md.")
            return 1

    result: dict = {
        "experimental": True,
        "note": "Hand-written smoke-test cases; not an accuracy measurement. No threshold selected.",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
                "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS"),
                "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE")},
        "nli_model": NLI_ID, "nli_revision": NLI_REVISION, "nli_dtype": str(NLI_DTYPE),
        "input_format": "Question: <question>\\nAnswer: <answer>",
    }
    warn = gs.WarningCapture()
    with warn:
        result["ram_before_load"] = ram()
        kw = dict(revision=NLI_REVISION, local_files_only=True, trust_remote_code=False)
        tok, t_tok = timed(lambda: AutoTokenizer.from_pretrained(NLI_ID, **kw))
        nli, t_model = timed(lambda: AutoModelForSequenceClassification.from_pretrained(
            NLI_ID, dtype=NLI_DTYPE, device_map=DEV, use_kernels=False, **kw))
        nli.eval()
        result["load_s"] = {"tokenizer": round(t_tok, 3), "model_to_cuda": round(t_model, 3)}
        result["tokenizer_class"] = type(tok).__name__
        result["ram_after_nli_load"] = ram()
        result["vram_after_nli_load"] = vram()

        # Label mapping comes from the checkpoint config; never assumed.
        id2label = {int(k): v.lower() for k, v in nli.config.id2label.items()}
        result["id2label"] = id2label
        idx = {name: i for i, name in id2label.items()}
        assert set(idx) == {"contradiction", "entailment", "neutral"}, id2label

        def score(premises: list[str], hypotheses: list[str]) -> list[dict]:
            enc = tok(premises, hypotheses, padding=True, truncation=True, return_tensors="pt").to(DEV)
            with torch.inference_mode():
                probs = nli(**enc).logits.float().softmax(-1).cpu()
            return [{name: float(p[i]) for name, i in idx.items()} for p in probs]

        # ---- hand-written cases, both directions --------------------------------
        prem, hyp, meta = [], [], []
        for cid, cat, q, a, b in CASES:
            for d, (p_id, h_id, p, h) in (("A->B", (f"{cid}.A", f"{cid}.B", a, b)),
                                          ("B->A", (f"{cid}.B", f"{cid}.A", b, a))):
                prem.append(fmt(q, p)); hyp.append(fmt(q, h))
                meta.append({"case": cid, "category": cat, "question": q, "direction": d,
                             "premise_id": p_id, "hypothesis_id": h_id, "premise": p, "hypothesis": h})
        batched = score(prem, hyp)
        single = [score([p], [h])[0] for p, h in zip(prem, hyp)]
        max_diff = max(abs(b[k] - s[k]) for b, s in zip(batched, single) for k in idx)
        result["batched_vs_single_max_abs_prob_diff"] = max_diff
        pairs = []
        for m, pr in zip(meta, batched):
            pairs.append({**m, "probs": {k: round(v, 4) for k, v in pr.items()},
                          "predicted_label": max(pr, key=pr.get),
                          "model": NLI_ID, "revision": NLI_REVISION})
        result["hand_written_pairs"] = pairs

        # ---- six answers -> 30 directed pairs -------------------------------------
        six_p, six_h, six_meta = [], [], []
        for i, a in enumerate(SIX_ANSWERS):
            for j, b in enumerate(SIX_ANSWERS):
                if i != j:
                    six_p.append(fmt(SIX_Q, a)); six_h.append(fmt(SIX_Q, b))
                    six_meta.append({"premise_id": f"S{i}", "hypothesis_id": f"S{j}"})
        assert len(six_p) == 30
        six_out = score(six_p, six_h)
        result["six_answers"] = {"question": SIX_Q, "answers": {f"S{i}": a for i, a in enumerate(SIX_ANSWERS)},
                                 "pairs": [{**m, "probs": {k: round(v, 4) for k, v in pr.items()},
                                            "predicted_label": max(pr, key=pr.get),
                                            "model": NLI_ID, "revision": NLI_REVISION}
                                           for m, pr in zip(six_meta, six_out)]}

        # ---- latency (timed section = tokenize + forward + softmax + copy to CPU) --
        def bench(tag: str) -> dict:
            for _ in range(WARMUP):
                score(prem[:1], hyp[:1]); score(six_p, six_h)
            torch.cuda.reset_peak_memory_stats(DEV)
            one = [timed(lambda: score(prem[:1], hyp[:1]))[1] for _ in range(SINGLE_RUNS)]
            b30 = [timed(lambda: score(six_p, six_h))[1] for _ in range(BATCH_RUNS)]
            out = {"condition": tag,
                   "one_pair_ms": {"median": round(1000 * statistics.median(one), 2),
                                   "min": round(1000 * min(one), 2), "max": round(1000 * max(one), 2),
                                   "runs": SINGLE_RUNS},
                   "batch30_ms": {"median": round(1000 * statistics.median(b30), 2),
                                  "min": round(1000 * min(b30), 2), "max": round(1000 * max(b30), 2),
                                  "runs": BATCH_RUNS},
                   "ram": ram(), "vram": vram()}
            return out

        result["bench_nli_alone"] = bench("NLI alone")

        # ---- condition 2: Qwen + NLI resident together on cuda:0 ------------------
        qkw = dict(revision=gs.REVISION, local_files_only=True, trust_remote_code=False)
        qtok = AutoTokenizer.from_pretrained(gs.MODEL_ID, **qkw)
        qwen, t_qwen = timed(lambda: AutoModelForCausalLM.from_pretrained(
            gs.MODEL_ID, dtype=gs.DTYPE, device_map=DEV, use_kernels=False, **qkw))
        qwen.eval()
        orig = qwen.generation_config
        eos = orig.eos_token_id
        eos_ids = sorted(set(eos if isinstance(eos, list) else [eos]))
        pad_id = orig.pad_token_id if orig.pad_token_id is not None else qtok.pad_token_id
        qwen.generation_config = GenerationConfig(bos_token_id=orig.bos_token_id, eos_token_id=eos_ids,
                                                  pad_token_id=pad_id)
        result["qwen_load_s"] = round(t_qwen, 3)
        result["vram_after_qwen_load"] = vram()
        result["ram_after_qwen_load"] = ram()

        torch.cuda.reset_peak_memory_stats(DEV)
        prompt = qtok.apply_chat_template([{"role": "user", "content": SIX_Q}],
                                          add_generation_prompt=True, tokenize=False)
        qin = qtok(prompt, return_tensors="pt").to(DEV)
        gcfg = GenerationConfig(do_sample=False, repetition_penalty=1.0, max_new_tokens=32, use_cache=True,
                                eos_token_id=eos_ids, pad_token_id=pad_id, return_dict_in_generate=True,
                                output_logits=True)
        with torch.inference_mode():
            gout, t_gen = timed(lambda: qwen.generate(**qin, generation_config=gcfg))
        answer = qtok.decode(gout.sequences[0, qin["input_ids"].shape[1]:], skip_special_tokens=True)
        result["qwen_generate_while_resident"] = {
            "answer": answer, "new_tokens": int(gout.sequences.shape[1] - qin["input_ids"].shape[1]),
            "seconds": round(t_gen, 3), "logits_steps": len(gout.logits), "vram": vram()}
        del gout

        pre = score([fmt(SIX_Q, answer)], [fmt(SIX_Q, SIX_ANSWERS[0])])[0]
        result["qwen_answer_vs_S0"] = {k: round(v, 4) for k, v in pre.items()}
        repeat = score(six_p, six_h)
        result["six_pairs_identical_with_qwen_resident_max_abs_diff"] = max(
            abs(a[k] - b[k]) for a, b in zip(six_out, repeat) for k in idx)
        result["bench_qwen_and_nli"] = bench("Qwen + NLI resident")
        result["device_total_mib"] = round(torch.cuda.get_device_properties(0).total_memory / MiB, 1)
        result["ram_end"] = ram()

    result["warnings"] = warn.messages

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"nli_spike_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)

    # ---- console summary ------------------------------------------------------
    print(f"revision={NLI_REVISION} id2label={id2label} tokenizer={result['tokenizer_class']}")
    print(f"load: {result['load_s']}  qwen load: {result['qwen_load_s']}s")
    print(f"batched vs single max |dprob|: {max_diff:.2e}")
    print(f"\n{'case':<5}{'dir':<6}{'premise':<34}{'hypothesis':<34}{'contra':>8}{'entail':>8}{'neutral':>8}  pred")
    for p in pairs:
        pr = p["probs"]
        print(f"{p['case']:<5}{p['direction']:<6}{p['premise'][:32]:<34}{p['hypothesis'][:32]:<34}"
              f"{pr['contradiction']:>8.3f}{pr['entailment']:>8.3f}{pr['neutral']:>8.3f}  {p['predicted_label']}")
    print("\nsix-answer pairs (premise -> hypothesis: pred, entail):")
    for p in result["six_answers"]["pairs"]:
        print(f"  {p['premise_id']}->{p['hypothesis_id']}: {p['predicted_label']:<13} e={p['probs']['entailment']:.3f}"
              f" c={p['probs']['contradiction']:.3f} n={p['probs']['neutral']:.3f}")
    for k in ("ram_before_load", "ram_after_nli_load", "vram_after_nli_load", "bench_nli_alone",
              "vram_after_qwen_load", "ram_after_qwen_load", "qwen_generate_while_resident", "qwen_answer_vs_S0",
              "six_pairs_identical_with_qwen_resident_max_abs_diff", "bench_qwen_and_nli",
              "device_total_mib", "ram_end"):
        print(f"\n{k}: {result[k]}")
    print(f"\nwarnings ({len(warn.messages)}):")
    for w in warn.messages:
        print("  ", w)
    print(f"\nsaved: {path.relative_to(gs.REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    sys.exit(main())
