#!/usr/bin/env python3
"""Single-stream decode speed against the running server (standard library only).

Usage: python3 scripts/bench.py [--port 8000] [--label dflash15] [--effort low]
Every request (prompt, full response, token count, timing) is saved to results/bench_<label>.jsonl.
Run it once with the drafter and once with SPECULATIVE=0 to see the speed-up on your box.
"""
import argparse, json, os, time, urllib.request

PROMPTS = [
    "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H5M' into seconds, with tests.",
    "Explain how a B-tree insert with node split works, step by step.",
    "Write a bash script that finds the 10 largest files under a directory, skipping .git folders.",
    "Summarize the trade-offs between optimistic and pessimistic locking in databases.",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default="8000")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b")
    ap.add_argument("--label", default="run")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    url = f"http://{a.host}:{a.port}/v1/chat/completions"
    os.makedirs("results", exist_ok=True)
    out_path = f"results/bench_{a.label}.jsonl"
    total_tok = total_sec = 0.0
    with open(out_path, "w") as out:
        for p in PROMPTS:
            body = {"model": a.model, "messages": [{"role": "user", "content": p}],
                    "max_tokens": a.max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 64,
                    "chat_template_kwargs": {"reasoning_effort": a.effort}}
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            t = time.time()
            r = json.load(urllib.request.urlopen(req, timeout=1800))
            dt = time.time() - t
            n = r["usage"]["completion_tokens"]
            total_tok += n; total_sec += dt
            out.write(json.dumps({"label": a.label, "prompt": p, "response": r["choices"][0]["message"],
                                  "completion_tokens": n, "seconds": round(dt, 3), "tok_s": round(n / dt, 2)}) + "\n")
            print(f"{n:5d} tok  {dt:6.1f}s  {n / dt:6.1f} tok/s")
    print(f"[{a.label}] overall {total_tok / total_sec:.1f} tok/s over {int(total_tok)} tokens -> {out_path}")

if __name__ == "__main__":
    main()
