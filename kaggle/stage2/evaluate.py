"""Offline evaluation. No evaluator supplies text, ranks candidates, or tunes the generator."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_PPL = "openai-community/gpt2"
DEFAULT_EMB = "sentence-transformers/all-MiniLM-L6-v2"


def clean(text):
    # Standardise case and WordPiece apostrophes across all arms, including references.
    text = re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()
    return re.sub(r"(?<=\w)\s*'\s*(?=\w)", "'", text)


def grams(words, n):
    return list(zip(*(words[i:] for i in range(n))))


def structure(prompt, text):
    def tokenize(t):
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", clean(t))

    words = tokenize(text)
    bigrams = grams(words, 2)
    fives = grams(words, 5)
    prompt_grams = set(grams(tokenize(prompt), 5))
    punct = re.findall(r"[.!?]+(?=\s|$)", text)
    end = bool(re.search(r"[.!?]+$", text.strip()))
    return dict(words=len(words), empty=not words, terminal=end,
                three_ends=end and len(punct) == 3, adjacent=any(a == b for a,b in bigrams),
                repeated_bigram=len(set(bigrams)) < len(bigrams),
                prompt_5gram=bool(prompt_grams.intersection(fives)),
                copy_fraction=sum(g in prompt_grams for g in fives)/max(1, len(fives)))


def load_candidates(paths):
    prompts, refs, columns = None, None, {}
    for label, path, key in paths:
        data = json.loads(Path(path).read_text())
        ps = [r["prompt"] for r in data]
        rs = [r.get("reference") for r in data]
        if prompts is None:
            prompts, refs = ps, rs
        if ps != prompts or (any(rs) and any(refs) and refs != rs):
            raise ValueError(f"Prompt/reference order mismatch for {label}")
        if label in columns or not label or len(set(p.lower() for p in ps)) != len(ps):
            raise ValueError(f"Duplicate label or duplicated prompts for {label}")
        columns[label] = [r[key] for r in data]
    return prompts, columns


@torch.inference_mode()
def embeddings(model, tok, items, device, batch):
    values = []
    for i in range(0, len(items), batch):
        x = tok(items[i:i+batch], padding=True, truncation=True, max_length=128,
                return_tensors="pt").to(device)
        h = model(**x).last_hidden_state.float()
        mask = x.attention_mask.unsqueeze(2)
        values.append(F.normalize((h*mask).sum(1)/mask.sum(1), dim=-1).cpu())
    return torch.cat(values)


@torch.inference_mode()
def causal_nll(model, tok, prompts, endings, device, batch):
    # Score generated suffix tokens only, conditioned on the actual prompt. No EOS added.
    aligned = [(tok.encode(p), tok.encode(" " + e) if e else []) for p, e in zip(prompts, endings)]
    records = []
    for i in range(0, len(aligned), batch):
        pairs = aligned[i:i+batch]
        ids = [torch.tensor(p+e, dtype=torch.long) for p, e in pairs]
        inputs = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True,
                                                padding_value=tok.eos_token_id).to(device)
        # Right padding is invisible to every scored position via GPT-2's causal attention.
        prefix = torch.tensor([len(p)-1 for p, e in pairs], device=device)[:, None]
        size = torch.tensor([len(e) for p, e in pairs], device=device)[:, None]
        pos = torch.arange(inputs.shape[1]-1, device=device)
        mask = (pos >= prefix) & (pos < prefix+size)
        h = model.transformer(input_ids=inputs, use_cache=False).last_hidden_state
        selected = model.lm_head(h[:, :-1, :][mask])
        losses = F.cross_entropy(selected.float(), inputs[:, 1:][mask], reduction="none")
        totals = torch.zeros_like(mask, dtype=torch.float32)
        totals[mask] = losses
        for nll, n in zip(totals.sum(1).tolist(), size.flatten().tolist()):
            records.append(dict(nll=nll, tokens=n, mean_nll=nll/n if n else None))
    return records


def summarize(records, texts):
    result = {k: float(np.mean([float(row[k]) for row in records]))
              for k in records[0] if k not in ("nll", "tokens", "mean_nll", "prompt", "text")}
    if "nll" in records[0]:
        total = sum(r["tokens"] for r in records)
        result["suffix_tokens"] = total
        result["gpt2_ppl"] = math.exp(sum(r["nll"] for r in records)/total) if total else None
        result["nonempty_nll"] = float(np.mean([r["mean_nll"] for r in records if r["tokens"]])) if total else None
    grams2 = [gram for t in texts for gram in grams(clean(t).split(), 2)]
    result["distinct2"] = len(set(grams2))/max(1, len(grams2))
    result["unique"] = len(set(clean(t) for t in texts))/len(texts)
    return result


def bootstrap(rows1, rows2, rounds=5000):
    """Paired row resampling. The CIs quantify prompt uncertainty for one checkpoint and seed."""
    rng = np.random.default_rng(932)
    ix = rng.integers(0, len(rows1), size=(rounds, len(rows1)))
    comparison = {}
    for key in ("terminal", "three_ends", "words", "adjacent", "repeated_bigram", "prompt_5gram",
                "alignment", "semantic_margin", "semantic_win", "mean_nll"):
        if key not in rows1[0]:
            continue
        d = np.array([b[key]-a[key] if a[key] is not None and b[key] is not None else np.nan
                      for a,b in zip(rows1,rows2)])
        if not np.isfinite(d).any():
            continue
        samples = np.nanmean(d[ix], axis=1)
        comparison[key] = [float(np.nanmean(d)), *np.nanpercentile(samples,[2.5,97.5]).tolist(),
                           int(np.isfinite(d).sum())]
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=3, action="append", required=True, metavar=("LABEL","FILE","KEY"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--embedding", default=DEFAULT_EMB)
    parser.add_argument("--lm", default=DEFAULT_PPL)
    parser.add_argument("--contrast", choices=("all","first","none"), default="all")
    parser.add_argument("--skip-lm", action="store_true")
    parser.add_argument("--skip-embedding", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    raw_prompts, columns = load_candidates(args.arm)
    prompts = [clean(x) for x in raw_prompts]
    labels = list(columns)
    n = len(prompts)
    assert n > 1
    rows = {k:[structure(p, clean(t)) for p,t in zip(prompts, texts)] for k,texts in columns.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
    revisions = {}
    if not args.skip_embedding:
        tok = AutoTokenizer.from_pretrained(args.embedding, local_files_only=True)
        model = AutoModel.from_pretrained(args.embedding, local_files_only=True).eval().to(args.device)
        revisions["embedding"] = getattr(model.config, "_commit_hash", None) or Path(args.embedding).name
        p = embeddings(model, tok, prompts, args.device, args.batch)
        for k, texts in columns.items():
            z = embeddings(model, tok, [clean(t) for t in texts], args.device, args.batch)
            sim = z @ p.T
            for i, row in enumerate(rows[k]):
                own = float(sim[i, i])
                other = sim[i, torch.arange(n) != i]
                row.update(alignment=own, semantic_margin=own-float(other.mean()),
                           semantic_win=float((own>other).float().mean()))
        del model
    if not args.skip_lm:
        tok = AutoTokenizer.from_pretrained(args.lm, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.lm, local_files_only=True).eval().to(args.device)
        revisions["language_model"] = getattr(model.config, "_commit_hash", None) or Path(args.lm).name
        for k,texts in columns.items():
            scores = causal_nll(model, tok, prompts, [clean(x) for x in texts], args.device, args.batch)
            for row, score in zip(rows[k], scores):
                row.update(score)
            print("scored", k, flush=True)
        del model
    summary, contrasts = {}, {}
    for k, texts in columns.items():
        summary[k] = summarize(rows[k], texts)
        print(k, {col:round(val,4) if val is not None else None for col,val in summary[k].items()},
              flush=True)
        for first in labels[:labels.index(k)][:{"none":0,"first":1,"all":len(labels)}[args.contrast]]:
            contrasts[f"{k} minus {first}"] = bootstrap(rows[first], rows[k])
    meta = dict(n=n, prompt_hash=hashlib.sha256(json.dumps(raw_prompts).encode()).hexdigest(),
                models=revisions, summary=summary, paired_difference_ci95_n=contrasts)
    (args.out/"scores.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    for k in columns:
        for i, record in enumerate(rows[k]):
            record.update(prompt=raw_prompts[i], text=columns[k][i])
    (args.out/"per_prompt.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
