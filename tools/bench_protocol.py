#!/usr/bin/env python3
"""Qwen4-35B-A3B benchmark following docs/BENCHMARK_PROTOCOL.md measurement rules.

The official protocol (strata bench run) is pinned to the Flash-Next profile and
its frozen fixtures, so it cannot measure this fork's Qwen4 NVFP4 deployment.
This script keeps the protocol's measurement definitions -- engine timings only
(`timings.prompt_ms` / `predicted_ms`), fresh tokens only, streaming with usage --
and reports the README ladder: prefill at 2K/4K/8K/16K/32K/65K/131K and decode
scenarios short/prose/code/json. It is NOT a standard-protocol result; do not
label its output with the protocol ID.

Usage:
  python3 tools/bench_protocol.py --url http://127.0.0.1:18200 --model qwen4-35b-a3b-nvfp4-v100
  python3 tools/bench_protocol.py --quick          # 2K..32K + short only
"""
import argparse
import json
import sys
import time
import urllib.request

RECORD = "record{:06d}: alpha beta gamma delta epsilon zeta eta theta.\n"


def records_prompt(target_tokens):
    # ~19 tokens/record for this text under Qwen tokenizers; the engine's own
    # prompt_n is authoritative, the label is only the nominal ladder rung.
    n = max(1, target_tokens // 19)
    return "".join(RECORD.format(i) for i in range(1, n + 1)) + \
        "\nSummarize the structure of these records and explain how to look up a record by its ID."


def chat_stream(url, model, messages, max_tokens, seed=1):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    usage, timings = None, None
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
    wall = time.monotonic() - t0
    return usage or {}, timings or {}, wall


def prefill_rate(url, model, nominal):
    usage, timings, wall = chat_stream(url, model,
                                       [{"role": "user", "content": records_prompt(nominal)}], 8)
    prompt_n = timings.get("prompt_n")
    prompt_ms = timings.get("prompt_ms") or 0.0
    if not prompt_n or prompt_ms <= 0:
        return nominal, prompt_n, None, wall
    return nominal, prompt_n, prompt_n / (prompt_ms / 1000.0), wall


DECODE_CASES = {
    "short": "Explain how a hash table finds a value, including collisions and one small example.",
    "prose": "Write a two-paragraph explanation of how a binary search tree stays balanced, with one concrete example.",
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a short docstring.",
    "json": "Return only a JSON object describing a library book: keys title, author, year, tags (array of strings). No other text.",
}


def decode_rate(url, model, name, prompt):
    usage, timings, wall = chat_stream(url, model, [{"role": "user", "content": prompt}], 256)
    pred_n = timings.get("predicted_n") or usage.get("completion_tokens") or 0
    pred_ms = timings.get("predicted_ms") or 0.0
    rate = pred_n / (pred_ms / 1000.0) if pred_ms > 0 else None
    return name, pred_n, rate, wall


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:18200")
    ap.add_argument("--model", default="qwen4-35b-a3b-nvfp4-v100")
    ap.add_argument("--quick", action="store_true", help="2K..32K prefill + short decode only")
    a = ap.parse_args()

    ladder = [2048, 4096, 8192, 16384, 32768] if a.quick else [2048, 4096, 8192, 16384, 32768, 65536, 131072]
    cases = ["short"] if a.quick else list(DECODE_CASES)

    print("| Prefill Length | Speed | Wall |")
    print("|---:|---:|---:|")
    for nominal in ladder:
        label = f"{nominal // 1024}K" if nominal >= 1024 else str(nominal)
        _, n, rate, wall = prefill_rate(a.url, a.model, nominal)
        print(f"| {label} | **{rate:,.1f} tok/s** | {wall:.1f} s |" if rate
              else f"| {label} | n/a (engine prompt_n={n}) | {wall:.1f} s |", flush=True)

    print("\n| Decode Scenario | Speed |")
    print("|---|---:|")
    for name in cases:
        _, n, rate, _ = decode_rate(a.url, a.model, name, DECODE_CASES[name])
        print(f"| `{name}` | **{rate:.2f} tok/s** |" if rate else f"| `{name}` | n/a (n={n}) |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
