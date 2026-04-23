from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import List, Optional

from dotenv import load_dotenv

from .analyzer import analyze_texts


def _read_texts_from_path(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    # Primary: strict JSON array of strings
    try:
        data = json.loads(raw)
        if isinstance(data, list) and all(isinstance(x, str) for x in data):
            return data
    except json.JSONDecodeError:
        pass

    # Fallback: plain text, one review per blank-line block.
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
    texts: List[str] = []
    for b in blocks:
        t = b.strip()
        # common “smart quotes” around a whole paragraph
        if (t.startswith("«") and t.endswith("»")) or (t.startswith("“") and t.endswith("”")):
            t = t[1:-1].strip()
        if t:
            texts.append(t)
    if texts:
        return texts

    raise ValueError("Input must be JSON array of strings, or plain text with reviews separated by blank lines.")


def _read_texts_from_stdin() -> List[str]:
    raw = sys.stdin.read()
    if not raw.strip():
        return []
    data = json.loads(raw)
    if isinstance(data, list) and all(isinstance(x, str) for x in data):
        return data
    raise ValueError("Stdin JSON must be an array of strings.")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Summarize + sentiment stats + NER (brands/cities) for list of texts.")
    p.add_argument("--input", help="Path to JSON file with an array of strings. If omitted, reads from stdin.")
    p.add_argument("--env", default=".env", help="Path to .env file (default: .env).")
    p.add_argument(
        "--no-proxy",
        action="store_true",
        help="Disable HTTP(S) proxy env vars for this run (useful if your proxy returns 403).",
    )
    p.add_argument("--debug", action="store_true", help="Print full traceback on errors.")
    p.add_argument(
        "--include-raw-entities",
        action="store_true",
        help="Include entities.raw (debug output from NER).",
    )
    p.add_argument("--sum-model", default="facebook/bart-large-cnn")
    p.add_argument("--emo-model", default="cardiffnlp/twitter-xlm-roberta-base-emotion")
    p.add_argument("--ner-model", default="Davlan/xlm-roberta-base-ner-hrl")
    p.add_argument("--device", type=int, default=-1, help="-1 for CPU, 0..N for CUDA device id")
    args = p.parse_args(argv)

    try:
        # Load env early so Hugging Face libraries can see HF_TOKEN.
        load_dotenv(dotenv_path=args.env, override=False)
        # If user set only one of these, mirror it to the other for compatibility.
        if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGINGFACEHUB_API_TOKEN"):
            os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.environ["HF_TOKEN"]
        if os.environ.get("HUGGINGFACEHUB_API_TOKEN") and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = os.environ["HUGGINGFACEHUB_API_TOKEN"]

        if args.no_proxy:
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                os.environ.pop(k, None)
            os.environ.setdefault("NO_PROXY", "*")
        elif args.debug:
            # Show proxy-related env that may affect networking, even if user didn't set it manually.
            proxy_keys = [
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "ALL_PROXY",
                "http_proxy",
                "https_proxy",
                "all_proxy",
                "NO_PROXY",
                "no_proxy",
            ]
            present = {k: os.environ.get(k) for k in proxy_keys if os.environ.get(k)}
            if present:
                sys.stderr.write("DEBUG: proxy env detected:\n")
                for k, v in present.items():
                    sys.stderr.write(f"  {k}={v}\n")

        texts = _read_texts_from_path(args.input) if args.input else _read_texts_from_stdin()
        result = analyze_texts(
            texts,
            summarization_model=args.sum_model,
            emotion_model=args.emo_model,
            ner_model=args.ner_model,
            device=args.device,
        )
        if not args.include_raw_entities:
            if isinstance(result.get("entities"), dict):
                result["entities"].pop("raw", None)
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0
    except Exception as e:
        if getattr(args, "debug", False):
            traceback.print_exc()
        msg = str(e).strip()
        sys.stderr.write(f"ERROR: {msg or repr(e)}\n")
        et = type(e).__name__
        # Give a useful hint for the most common failure we saw: proxy 403.
        if et in {"ProxyError"} or "proxy" in msg.lower():
            sys.stderr.write(
                "Hint: looks like an HTTP proxy error. Try rerunning with --no-proxy, or unset "
                "HTTP_PROXY/HTTPS_PROXY/ALL_PROXY in your shell.\n"
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

