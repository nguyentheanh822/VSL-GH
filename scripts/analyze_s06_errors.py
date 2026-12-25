"""Reproduce the 5-seed S06 normalised exact sentence match and 173-error breakdown (Section 4.5, Table 9)."""
import argparse
import json
from pathlib import Path
import numpy as np


def clean_words(text: str) -> str:
    return " ".join(t for t in text.strip().split() if t not in {".", "?", "!", ","})


def sent_type(text: str) -> str:
    if "?" in text:
        return "Q"
    if "!" in text:
        return "E"
    return "D"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results", help="Parent directory containing <prefix>seed42..46/eval_test.json")
    p.add_argument("--prefix", default="t6_tcn_", help="Run directory prefix (e.g. 't6_tcn_' or 'tcn_')")
    p.add_argument("--dataset_json", default="data/dataset.json", help="Dataset JSON for full 300-sentence inventory")
    p.add_argument("--corpus_json", default="docs/data/corpus_300.json", help="Optional corpus JSON mapping SENT001..SENT300 -> phase_id (1..5)")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    ds_all = json.loads(Path(args.dataset_json).read_text(encoding="utf-8"))
    phase_map = {}
    corpus_path = Path(args.corpus_json)
    if args.corpus_json and corpus_path.exists():
        c_data = json.loads(corpus_path.read_text(encoding="utf-8"))
        if isinstance(c_data, list):
            phase_map = {x["sentence_id"]: x["phase_id"] for x in c_data}
        elif isinstance(c_data, dict):
            phase_map = c_data

    inv_words = {}
    for x in ds_all:
        sid = x.get("sentence_id") or x["id"].split("_")[0]
        w = " ".join(t for t in x["translation"].lower().replace(".", " ").replace("?", " ").replace("!", " ").replace(",", " ").split())
        inv_words[w] = sid

    per_seed_exact = []
    tot = exact = err = punct_only = inv_sub = partial = same_phase = diff_phase = intent_flip = 0
    same_phase_flip = diff_phase_flip = 0
    for seed in args.seeds:
        d = json.loads((results_dir / f"{args.prefix}seed{seed}/eval_test.json").read_text(encoding="utf-8"))
        for pred in d["predictions"]:
            inv_words.setdefault(clean_words(pred["reference"]), pred["video_id"].split("_")[0])

    for seed in args.seeds:
        d = json.loads((results_dir / f"{args.prefix}seed{seed}/eval_test.json").read_text(encoding="utf-8"))
        s_exact = 0
        for pred in d["predictions"]:
            tot += 1
            ref, hyp = pred["reference"].strip(), pred["hypothesis"].strip()
            sid = pred["video_id"].split("_")[0]
            if ref == hyp:
                exact += 1
                s_exact += 1
                continue
            err += 1
            rw, hw = clean_words(ref), clean_words(hyp)
            if rw == hw:
                punct_only += 1
                continue
            if hw in inv_words:
                inv_sub += 1
                h_sid = inv_words[hw]
                is_same_phase = bool(phase_map and phase_map.get(sid) == phase_map.get(h_sid))
                if phase_map:
                    if is_same_phase:
                        same_phase += 1
                    else:
                        diff_phase += 1
                if sent_type(ref) != sent_type(hyp):
                    intent_flip += 1
                    if phase_map:
                        if is_same_phase:
                            same_phase_flip += 1
                        else:
                            diff_phase_flip += 1
            else:
                partial += 1
        per_seed_exact.append(100.0 * s_exact / len(d["predictions"]))

    print(f"Normalised exact match: {exact}/{tot} ({np.mean(per_seed_exact):.2f}% ± {np.std(per_seed_exact, ddof=1):.2f}%)")
    print(f"Total errors: {err}/{tot} ({100.0 * err / tot:.2f}%)")
    print(f"  Whole-sentence inventory substitution: {inv_sub}/{err} ({100.0 * inv_sub / err:.1f}%)")
    if phase_map:
        print(f"    - Same examination phase:            {same_phase}/{err} ({100.0 * same_phase / err:.1f}%)")
        print(f"    - Cross examination phase:           {diff_phase}/{err} ({100.0 * diff_phase / err:.1f}%)")
    flip_note = f" ({same_phase_flip} same-phase, {diff_phase_flip} cross-phase)" if phase_map else ""
    print(f"    - Sentence-type flip (of subs):      {intent_flip}/{inv_sub} ({100.0 * intent_flip / max(inv_sub, 1):.1f}%){flip_note}")
    print(f"  Punctuation-only mismatch:             {punct_only}/{err} ({100.0 * punct_only / err:.1f}%)")
    print(f"  Partial / hybrid non-inventory output: {partial}/{err} ({100.0 * partial / err:.1f}%)")


if __name__ == "__main__":
    main()
