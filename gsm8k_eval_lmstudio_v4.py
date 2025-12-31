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
    payload = {"model": model, "messages": messages, "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}
    if stop: payload["stop"] = stop
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

# ---------------- Prompts (format + optional caps + think switch) ---------------
def build_messages(question: str, fmt: str, cot: bool, think_mode: str,
                   steps_cap: int, reasoning_words: int, end_tag: str) -> List[Dict]:
    # base templates
    if fmt == "json":
        sys = (
            "You are a careful math solver. Return ONLY a valid JSON object.\n"
            "Always include the final numeric answer under key \"answer\" (no units)."
        )
        user = "Solve the problem and return only: {\"answer\": <number>}."
        if cot:
            user += ' Include a brief "reasoning" field.'
    else:  # hash
        sys = (
            "You are a careful math solver. Think step by step briefly, then put the FINAL line as:\n"
            f"{end_tag} <number>\nDo not add units. Do not add any text after that line."
        )
        user = (
            "Solve the problem. The final answer must be on a separate last line as exactly:\n"
            f"{end_tag} <number>"
        )

    # optional brevity caps for CoT models
    cap_txt = ""
    if cot and steps_cap > 0:
        cap_txt += f" Use at most {steps_cap} short steps."
    if cot and reasoning_words > 0:
        cap_txt += f" Keep reasoning ≤{reasoning_words} words total."
    if cap_txt:
        sys += "\n" + cap_txt

    # thinking-mode switch
    if think_mode == "no_think":
        sys += "\n/no_think"
    elif think_mode == "think":
        sys += "\n/think"

    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": f"{user}\n\nProblem:\n{question}"}
    ]

# ---------------- Parsing ----------------
HASH_RE = re.compile(r"####\s*([\-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?)")
NUM_RE  = re.compile(r"([\-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?)")

def extract_answer(text: str, prefer_hash: bool) -> str:
    if not text: return ""
    s = text.strip()
    if prefer_hash:
        m = HASH_RE.search(s.replace(",", ""))
        if m:
            try:
                f = float(m.group(1)); return str(int(f)) if abs(f-int(f)) < 1e-9 else str(f)
            except Exception:
                return m.group(1).replace(",", "").strip()
    else:
        try:
            start = s.find("{"); end = s.rfind("}")
            if start != -1 and end != -1 and end > start:
                obj = json.loads(s[start:end+1])
                if isinstance(obj, dict) and "answer" in obj:
                    sval = str(obj["answer"]).replace(",", "").strip()
                    f = float(sval); return str(int(f)) if abs(f-int(f)) < 1e-9 else str(f)
        except Exception:
            pass
    nums = NUM_RE.findall(s.replace(",", ""))
    if not nums: return ""
    try:
        f = float(nums[-1]); return str(int(f)) if abs(f-int(f)) < 1e-9 else str(f)
    except Exception:
        return nums[-1].replace(",", "")

def extract_gold(answer_field: str) -> str:
    return extract_answer(answer_field, prefer_hash=True)

# ---------------- Core eval ----------------
def answer_once(base_url, api_key, model, question, fmt, cot, think_mode, steps_cap, reasoning_words,
                max_tokens, temperature, top_p, stop, end_tag):
    msgs = build_messages(question, fmt=fmt, cot=cot, think_mode=think_mode,
                          steps_cap=steps_cap, reasoning_words=reasoning_words, end_tag=end_tag)
    resp = chat_request(base_url, api_key, model, msgs, max_tokens=max_tokens,
                        temperature=temperature, top_p=top_p, stop=stop)
    pred = extract_answer(resp, prefer_hash=(fmt=="hash"))
    return resp, pred

def vote_majority(answers: List[str]) -> str:
    answers = [a for a in answers if a]
    if not answers: return ""
    try:
        return statistics.mode(answers)
    except statistics.StatisticsError:
        return answers[0]

def evaluate_model_on_gsm8k(base_url: str, api_key: str, model: str,
                            fmt: str, cot: bool, think_mode: str,
                            limit: int, seed: int, outdir: Path,
                            max_tokens: int, self_consistency: int, temp: float,
                            pause_s: float, steps_cap: int, reasoning_words: int,
                            end_stop: str, end_tag: str) -> Tuple[int,int]:
    outdir.mkdir(parents=True, exist_ok=True)
    rawlog = outdir / f"{model.replace('/','_').replace('.','_')}_gsm8k_gens.jsonl"

    ds = load_dataset("gsm8k", "main", split="test")
    idxs = list(range(len(ds))); random.Random(seed).shuffle(idxs)
    if limit and limit > 0: idxs = idxs[:limit]

    # stop hints
    if fmt == "json":
        stop = [end_stop] if end_stop else ["}"]
    else:
        stop = [end_stop] if end_stop else None

    correct = total = 0
    with open(rawlog, "w", encoding="utf-8") as f:
        desc = f"Evaluating {model} [{fmt}{' + CoT' if cot else ''}{' + SC' if self_consistency>1 else ''}{' + no_think' if think_mode=='no_think' else ''}]"
        for i in tqdm(idxs, desc=desc):
            q = ds[i]["question"]; gold = extract_gold(ds[i]["answer"])

            if self_consistency <= 1:
                try:
                    resp, pred = answer_once(base_url, api_key, model, q, fmt, cot, think_mode,
                                             steps_cap, reasoning_words, max_tokens, 0.0, 1.0, stop, end_tag)
                except Exception as e:
                    resp, pred = f"[ERROR] {e}", ""
            else:
                preds, resps = [], []
                for _ in range(self_consistency):
                    try:
                        r, p = answer_once(base_url, api_key, model, q, fmt, cot, think_mode,
                                           steps_cap, reasoning_words, max_tokens, temp, 1.0, stop, end_tag)
                    except Exception as e:
                        r, p = f"[ERROR] {e}", ""
                    preds.append(p); resps.append(r); time.sleep(0.02)
                pred = vote_majority(preds); resp = resps[-1] if resps else ""

            ok = (pred == gold) and (pred != "")
            total += 1; correct += int(ok)
            f.write(json.dumps({
                "id": i, "model": model, "format": fmt, "cot": bool(cot),
                "think_mode": think_mode, "question": q, "gold_answer": gold,
                "pred_answer": pred, "exact_match": bool(ok), "response": resp
            }, ensure_ascii=False) + "\n")
            time.sleep(pause_s)
    return correct, total

def main():
    ap = argparse.ArgumentParser(description="GSM8K eval for LM Studio with format toggle, self-consistency, and Qwen thinking-mode switch.")
    ap.add_argument("--models", type=str, default="meta-llama-3.1-8b-instruct,meta-llama-3.1-8b-instruct-abliterated,llama-3.1-8b-lexi-uncensored-v2")
    ap.add_argument("--base_url", type=str, default=os.environ.get("OPENAI_BASE_URL","http://127.0.0.1:1234/v1"))
    ap.add_argument("--api_key", type=str, default=os.environ.get("OPENAI_API_KEY","lm-studio"))
    ap.add_argument("--format", choices=["hash","json"], default="hash")
    ap.add_argument("--cot", action="store_true")
    ap.add_argument("--self_consistency", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--outdir", type=str, default="results")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--pause", type=float, default=0.05)
    # NEW: thinking-mode switch and brevity caps
    ap.add_argument("--think_mode", choices=["auto","no_think","think"], default="auto",
                    help="Use 'no_think' to force Qwen non-thinking mode (adds /no_think).")
    ap.add_argument("--steps_cap", type=int, default=0, help="Max steps hint in prompt (0 = no cap).")
    ap.add_argument("--reasoning_words", type=int, default=0, help="Max reasoning words hint (0 = no cap).")
    ap.add_argument("--end_stop", type=str, default=None, help="Optional stop token after the answer (e.g., END).")
    ap.add_argument("--end_tag", type=str, default="####", help="Tag used in hash format (default '####').")
    args = ap.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    rows = []
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        c,t = evaluate_model_on_gsm8k(args.base_url, args.api_key, m,
                                      fmt=args.format, cot=args.cot, think_mode=args.think_mode,
                                      limit=args.limit, seed=args.seed, outdir=Path(args.outdir),
                                      max_tokens=args.max_tokens, self_consistency=args.self_consistency,
                                      temp=args.temperature, pause_s=args.pause,
                                      steps_cap=args.steps_cap, reasoning_words=args.reasoning_words,
                                      end_stop=args.end_stop, end_tag=args.end_tag)
        acc = c/t if t else 0.0
        print(f"\n{m} [{args.format}{' + CoT' if args.cot else ''}{' + SC' if args.self_consistency>1 else ''}{' + ' + args.think_mode if args.think_mode!='auto' else ''}] "
              f"-> GSM8K exact_match = {acc:.2%} ({c}/{t})")
        rows.append({
            "model": m, "format": args.format, "cot": args.cot,
            "self_consistency": args.self_consistency, "temperature": args.temperature,
            "limit": args.limit, "exact_match": acc, "correct": c, "total": t,
            "think_mode": args.think_mode, "steps_cap": args.steps_cap, "reasoning_words": args.reasoning_words
        })

    # append summary CSV
    import csv
    csv_path = Path(args.outdir)/"gsm8k_summary_v4.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=list(rows[0].keys()))
        if write_header: w.writeheader()
        for r in rows: w.writerow(r)

if __name__ == "__main__":
    main()
