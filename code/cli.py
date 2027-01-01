#!/usr/bin/env python3
"""Ready-to-test CLI for the v5b2 inner-block latent recurrence checkpoint.

Examples:
  python code/cli.py --prompt "Maya is a blorpus. ... Is Maya a zumpus or a grompus?" --k 10
  python code/cli.py --data data/valid.json --n 20 --compare        # full vs noloop vs zero
  python code/cli.py --data data/valid.json --n 20 --sweep          # k=0,2,4,6,8,10 answer NLL
  python code/cli.py --interactive                                  # REPL: type any ProsQA question
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import load_engine, generate, evaluate, nll_sweep  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None, help="Single ProsQA question to answer")
    ap.add_argument("--data", default=None, help="JSON list of ProsQA examples (e.g. data/valid.json)")
    ap.add_argument("--n", type=int, default=20, help="Number of examples for eval")
    ap.add_argument("--k", type=int, default=10, help="Loop iterations (default 10 = canonical)")
    ap.add_argument("--mode", default="full", choices=["full", "noloop", "zero"])
    ap.add_argument("--compare", action="store_true", help="Run full / noloop / zero on --data")
    ap.add_argument("--sweep", action="store_true", help="Run answer-NLL depth sweep")
    ap.add_argument("--interactive", action="store_true", help="Interactive question REPL")
    ap.add_argument("--device", default=None)
    ap.add_argument("--local_ckpt", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    eng, tok = load_engine(device=args.device, local_ckpt=args.local_ckpt)
    out = {}

    if args.prompt:
        txt = generate(eng, tok, args.prompt, k=args.k, ablate=args.mode)
        out["prompt"] = args.prompt
        out["mode"] = args.mode
        out["k"] = args.k
        out["output"] = txt
        print("\nMODEL OUTPUT:", txt, flush=True)

    if args.data:
        with open(args.data, encoding="utf-8") as f:
            examples = json.load(f)
        if args.compare:
            out["compare"] = {}
            for mode in ("full", "noloop", "zero"):
                r = evaluate(eng, tok, examples, n=args.n, k=args.k, ablate=mode)
                out["compare"][mode] = {k: v for k, v in r.items() if k != "details"}
                print(f"[{mode}] acc={r['acc']} orig={r['acc_orig']} swap={r['acc_swap']} "
                      f"avg_tok={r['avg_tokens']} sec={r['sec']}", flush=True)
        else:
            r = evaluate(eng, tok, examples, n=args.n, k=args.k, ablate=args.mode)
            out["eval"] = {k: v for k, v in r.items() if k != "details"}
            print(f"[{args.mode}] acc={r['acc']} orig={r['acc_orig']} swap={r['acc_swap']} "
                  f"avg_tok={r['avg_tokens']} sec={r['sec']}", flush=True)
        if args.sweep:
            out["nll_by_k"] = nll_sweep(eng, tok, examples, n=args.n)
            print("answer NLL by k:", out["nll_by_k"], flush=True)

    if args.interactive:
        print("\nInteractive mode. Paste a ProsQA question (blank line to exit).")
        print("Tip: try `k=2` or `k=10` to compare latent loop depth.")
        out["interactive"] = []
        while True:
            q = input("\nquestion> ").strip()
            if not q:
                break
            k = args.k
            if q.lower().startswith("k="):
                k = int(q.split("=", 1)[1].strip().split()[0])
                q = input("question> ").strip()
                if not q:
                    break
            txt = generate(eng, tok, q, k=k, ablate=args.mode)
            print(f"k={k} | {args.mode} | {txt}", flush=True)
            out["interactive"].append({"k": k, "question": q, "output": txt})

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("saved", args.json_out)


if __name__ == "__main__":
    main()
