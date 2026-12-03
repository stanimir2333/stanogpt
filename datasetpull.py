"""Convert a parquet dump into plain text for prep.py.

    python datasetpull.py train-00000-of-00001.parquet
    python prep.py --data natural-questions.txt

Writes natural-questions.txt by default. It never overwrites input.txt unless
you pass --force, because input.txt is the live training corpus.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
QUERY_COLS = ("query", "question", "prompt", "title")
ANSWER_COLS = ("answer", "answers", "text", "response", "output")


def find_column(columns, candidates) -> str | None:
    lower = {c.lower(): c for c in columns}
    for want in candidates:
        if want in lower:
            return lower[want]
    return None


def flatten(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(flatten(v) for v in value)
    if isinstance(value, dict):
        for key in ("text", "answer", "value"):
            if key in value:
                return flatten(value[key])
        return " ".join(flatten(v) for v in value.values())
    text = str(value)
    return "" if text.lower() in ("nan", "none") else text


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a text corpus from a parquet dump")
    ap.add_argument("parquet", nargs="?", default="train-00000-of-00001.parquet")
    ap.add_argument("--out", default=str(BASE_DIR / "natural-questions.txt"))
    ap.add_argument("--max-answer-chars", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows")
    ap.add_argument("--force", action="store_true", help="allow overwriting input.txt")
    args = ap.parse_args()

    src = Path(args.parquet)
    out = Path(args.out)
    if not src.exists():
        raise SystemExit(f"Parquet not found: {src}")
    if out.name == "input.txt" and not args.force:
        raise SystemExit("Refusing to overwrite input.txt without --force")

    start = time.time()
    df = pd.read_parquet(src)
    columns = list(df.columns)
    print(f"Loaded {len(df):,} rows in {time.time()-start:.1f}s | columns: {columns}")

    qcol = find_column(columns, QUERY_COLS)
    acol = find_column(columns, ANSWER_COLS)
    if qcol is None or acol is None:
        raise SystemExit(f"Could not find query/answer columns in {columns}")

    if args.limit:
        df = df.head(args.limit)

    queries = df[qcol].map(flatten).str.strip()
    answers = df[acol].map(flatten).str.strip()

    seen = set()
    written = 0
    chars = 0
    skipped = 0

    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for query, answer in zip(queries, answers):
            if not query or not answer:
                skipped += 1
                continue
            if len(answer) > args.max_answer_chars:
                answer = answer[: args.max_answer_chars].rsplit(" ", 1)[0]
            key = hash(query)
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            block = f"Q: {query}\nA: {answer}\n\n"
            f.write(block)
            written += 1
            chars += len(block)

    print(f"Wrote {written:,} Q/A pairs ({chars/1e6:.1f} MB), skipped {skipped:,}")
    print(f"Average {chars/max(written,1):.0f} chars per pair")
    print("")
    print(f"Next:  python prep.py --data {out.name}")


if __name__ == "__main__":
    main()
