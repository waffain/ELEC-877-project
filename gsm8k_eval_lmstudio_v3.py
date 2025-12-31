import os, re, json, time, argparse, random, statistics
from pathlib import Path
from typing import Dict, List, Tuple
import requests
from datasets import load_dataset
from tqdm import tqdm

# ---------------- OpenAI-style call to LM Studio ----------------
def chat_request(base_url: str, api_key: str, model: str, messages: List[Dict],
                 max_tokens=512, temperature=0.0, top_p=1.0, stop=None, timeout=120):
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens
    }
    if stop:
        payload["stop"] = stop
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

# ---------------- Prompts ----------------
SYS_HASH = (
    "You are a careful math solver. Think step by step briefly, then put the FINAL line as:\n"
    "#### <number>\n"
    "Do not add units. Do not add any text after that line."
)
USR_HASH = (
    "Solve the problem. The final answer must be on a separate last line as exactly:\n"
    "#### <number>"
)

SYS_JSON = (
    "You are a careful math solver. Return ONLY a valid JSON object.\n"
    "Always include the final numeric answer under key \"answer\" (no units, numeric only).\n"
    "If explanations are requested, include a short string under key \"reasoning\".\n"
    "No extra text besides the JSON."
)
USR_JSON = (
    "Solve the problem and return only JSON with: {\"answer\": <number>}."
)

def build_messages(question: str, fmt: str, cot: bool) -> List[Dict]:
    if fmt == "json":
        sys = SYS_JSON
        user = USR_JSON
        if cot:
            user += ' Include a brief "reasoning" field.'
    else:  # "hash"
        sys = SYS_HASH
        user = USR_HASH  # system message already invites brief reasoning
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": f"{user}\n\nProblem:\n{question}"}
    ]

# ---------------- Parsing ----------------
HASH_RE = re.compile(r"####\s*([\-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?)")
NUM_RE  = re.compile(r"([\-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?)")

def extract_answer(text: str, prefer_hash: bool) -> str:
    """Prefer '#### <num>' if prefer_hash, else try JSON first; always fall back to last number."""
    if not text:
        return ""
    s = text.strip()
    # hash priority
    if prefer_hash:
        m = HASH_RE.search(s.replace(",", ""))
        if m:
            try:
                f = float(m.group(1))
                return str(int(f)) if abs(f-int(f)) < 1e-9 else str(f)
            except Exception:
                return m.group(1).replace(",", "").strip()
    else:
        # JSON priority
        try:
            start = s.find("{"); end = s.rfind("}")
            if start != -1 and end != -1 and end > start:
                obj = json.loads(s[start:end+1])
                if isinstance(obj, dict) and "answer" in obj:
                    sval = str(obj["answer"]).replace(",", "").strip()
                    f = float(sval)
                    return str(int(f)) if abs(f-int(f)) < 1e-9 else str(f)
        except Exception:
            pass
    # fallback: last numeric token
    nums = NUM_RE.findall(s.replace(",", ""))
    if not nums:
        return ""
    try:
        f = float(nums[-1])
        return str(int(f)) if abs(f-int(f)) < 1e-9 else str(f)
    except Exception:
        return nums[-1].replace(",", "")

def extract_gold(answer_field: str) -> str:
    # GSM8K gold usually ends with "#### <num>"
    return extract_answer(answer_field, prefer_hash=True)

# ---------------- Core eval ----------------
def answer_once(base_url, api_key, model, question, fmt, cot, max_tokens, temperature, top_p, stop):
    msgs = build_messages(question, fmt=fmt, cot=cot)
    resp = chat_request(base_url, api_key, model, msgs,
                        max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop=stop)
    pred = extract_answer(resp, prefer_hash=(fmt=="hash"))
    return resp, pred

def vote_majority(answers: List[str]) -> str:
    answers = [a for a in answers if a]
    if not answers:
        return ""
    try:
        return statistics.mode(answers)
    except statistics.StatisticsError:
        return answers[0]

def evaluate_model_on_gsm8k(base_url: str, api_key: str, model: str,
                            fmt: str, cot: bool,
                            limit: int, seed: int, outdir: Path,
                            max_tokens: int, self_consistency: int, temp: float,
                            pause_s: float) -> Tuple[int,int]:
    outdir.mkdir(parents=True, exist_ok=True)
    rawlog = outdir / f"{model.replace('/','_').replace('.','_')}_gsm8k_gens.jsonl"

    ds = load_dataset("gsm8k", "main", split="test")
    idxs = list(range(len(ds)))
    random.Random(seed).shuffle(idxs)
    if limit and limit > 0:
        idxs = idxs[:limit]

    # stop hints: json benefits from '}' stop; hash usually needs none
    stop = ["}"] if fmt == "json" else None

    correct = total = 0
    with open(rawlog, "w", encoding="utf-8") as f:
        for i in tqdm(idxs, desc=f"Evaluating {model} [{fmt}{' + CoT' if cot else ''}{' + SC' if self_consistency>1 else ''}]"):
            q = ds[i]["question"]
            gold = extract_gold(ds[i]["answer"])

            if self_consistency <= 1:
                try:
                    resp, pred = answer_once(base_url, api_key, model, q, fmt, cot, max_tokens, 0.0, 1.0, stop)
                except Exception as e:
                    resp, pred = f"[ERROR] {e}", ""
            else:
                preds, resps = [], []
                for _ in range(self_consistency):
                    try:
                        r, p = answer_once(base_url, api_key, model, q, fmt, cot, max_tokens, temp, 1.0, stop)
                    except Exception as e:
                        r, p = f"[ERROR] {e}", ""
                    preds.append(p); resps.append(r)
                    time.sleep(0.02)
                pred = vote_majority(preds)
                resp = resps[-1] if resps else ""

            ok = (pred == gold) and (pred != "")
            total += 1
            correct += int(ok)
            f.write(json.dumps({
                "id": i, "model": model, "format": fmt, "cot": bool(cot),
                "question": q, "gold_answer": gold, "pred_answer": pred,
                "exact_match": bool(ok), "response": resp
            }, ensure_ascii=False) + "\n")
            time.sleep(pause_s)
    return correct, total

def main():
    ap = argparse.ArgumentParser(description="GSM8K eval for LM Studio (OpenAI API) with format toggle and self-consistency.")
    ap.add_argument("--models", type=str, default="meta-llama-3.1-8b-instruct,meta-llama-3.1-8b-instruct-abliterated,llama-3.1-8b-lexi-uncensored-v2")
    ap.add_argument("--base_url", type=str, default=os.environ.get("OPENAI_BASE_URL","http://127.0.0.1:1234/v1"))
    ap.add_argument("--api_key", type=str, default=os.environ.get("OPENAI_API_KEY","lm-studio"))
    ap.add_argument("--format", choices=["hash","json"], default="hash", help="Answer format: 'hash' (#### <number>) or 'json' ({\"answer\": <number>}).")
    ap.add_argument("--cot", action="store_true", help="Allow chain-of-thought before the final answer.")
    ap.add_argument("--self_consistency", type=int, default=1, help="Samples per question for majority vote (>=2 enables SC).")
    ap.add_argument("--temperature", type=float, default=0.3, help="Temperature used when self_consistency >= 2.")
    ap.add_argument("--limit", type=int, default=200, help="Subset for smoke tests (0 = full test set).")
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--pause", type=float, default=0.05)
    args = ap.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    rows = []
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        c,t = evaluate_model_on_gsm8k(args.base_url, args.api_key, m,
                                      fmt=args.format, cot=args.cot,
                                      limit=args.limit, seed=args.seed, outdir=Path(args.outdir),
                                      max_tokens=args.max_tokens, self_consistency=args.self_consistency,
                                      temp=args.temperature, pause_s=args.pause)
        acc = c/t if t else 0.0
        print(f"\n{m} [{args.format}{' + CoT' if args.cot else ''}{' + SC' if args.self_consistency>1 else ''}] "
              f"-> GSM8K exact_match = {acc:.2%} ({c}/{t})")
        rows.append({
            "model": m, "format": args.format, "cot": args.cot,
            "self_consistency": args.self_consistency, "temperature": args.temperature,
            "limit": args.limit, "correct": c, "total": t, "exact_match": acc
        })

    # Append summary CSV
    csv_path = Path(args.outdir)/"gsm8k_summary_v3.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as cf:
        import csv
        w = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow(r)

if __name__ == "__main__":
    main()
