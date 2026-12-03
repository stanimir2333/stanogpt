"""Gather free, English-only training text into input.txt.

Sources (all free to train on, nothing paywalled or scraped from a ToS-hostile site):
  * Simple English Wikipedia dump - CC BY-SA 4.0 (dumps.wikimedia.org, no rate limits)
  * TinyStories                   - CDLA-Sharing-1.0, clean simple English
  * Project Gutenberg             - public domain; off by default while gutenberg.org
                                    is down for maintenance (use --books N when it returns)

    python corpus.py                          # wikipedia dump + tinystories
    python corpus.py --wiki-mb 40 --tinystories-mb 30
    python corpus.py --books 30               # add Gutenberg books when site is up
    python corpus.py --replace                # rebuild input.txt from scratch

Original input.txt is backed up to input.original.txt on first run.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
UA = "stanogpt-corpus-builder/1.0 (educational language-model training)"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SIMPLEWIKI_DUMP = (
    "https://dumps.wikimedia.org/simplewiki/latest/"
    "simplewiki-latest-pages-articles.xml.bz2"
)
TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
)
PG_MIRROR = "https://gutenberg.pglaf.org"

STOPWORDS = re.compile(r"\b(the|and|of|to|that|is|in|it|for)\b", re.I)
START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
LICENSE_NOISE = re.compile(
    r"(produced by|transcriber|proofread|project gutenberg|gutenberg\.org|"
    r"this ebook is for the use of anyone anywhere|copyright laws|"
    r"electronic works|donation|wikimedia foundation|creative commons attribution)",
    re.I,
)


# --------------------------------------------------------------------- utils
def fetch(url: str, headers: dict | None = None, timeout: int = 60, retries: int = 3) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            time.sleep(1 + 2 * attempt)
    raise RuntimeError(f"fetch failed: {url} ({last})")


def english_score(text: str) -> float:
    words = max(len(text.split()), 1)
    return len(STOPWORDS.findall(text)) * 100.0 / words


JUNK_RE = re.compile(r"(\{\{|\}\}|\[\[|\]\]|<ref|</ref>|\$\$|###|\|\||~~|\bthumb\b|<math|\\frac|\\times|&nbsp;)")


def clean_block(text: str, min_len: int = 25, max_non_ascii: float = 0.02,
                min_words: int = 6) -> str:
    """Unwrap hard-wrapped prose, drop junk lines, keep English only."""
    out = []
    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        if not lines:
            continue
        joined = re.sub(r"[ \t]+", " ", " ".join(lines))
        if len(joined) < min_len or len(joined.split()) < min_words:
            continue
        if JUNK_RE.search(joined) or joined.lstrip().startswith(("=", "#", "*", "|", "{", "$")):
            continue
        if not re.search(r"[.!?\"']", joined):
            continue
        if sum(1 for ch in joined if ord(ch) > 127) / len(joined) > max_non_ascii:
            continue
        if sum(1 for ch in joined if ch.isprintable()) / len(joined) < 0.98:
            continue
        if LICENSE_NOISE.search(joined):
            continue
        if english_score(joined) < 1.0:
            continue
        if re.fullmatch(r"[\W\d_]+", joined):
            continue
        out.append(joined)
    return "\n\n".join(out)


def dedupe(blocks: list[str], seen: set) -> list[str]:
    kept = []
    for block in blocks:
        digest = hashlib.blake2b(block.encode(), digest_size=16).digest()
        if digest in seen:
            continue
        seen.add(digest)
        kept.append(block)
    return kept


# ------------------------------------------------------------------ wikipedia
def strip_wikitext(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<ref.*?</ref>", "", text, flags=re.S)
    for _ in range(3):
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://[^\]]*\]", "", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"^=+.*?=+$", "", text, flags=re.M)
    text = re.sub(r"^[ *#:;|].*$", "", text, flags=re.M)
    text = re.sub(r"\{\|.*?\|\}", "", text, flags=re.S)
    return text


PAGE_RE = re.compile(r"<page>(.*?)</page>", re.S)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S)
TEXT_RE = re.compile(r"<text[^>]*>(.*?)</text>", re.S)


def pull_wikipedia_dump(target_chars: int, seen: set) -> tuple[str, str]:
    """Stream the Simple English Wikipedia dump, stop once enough text is kept."""
    print(f"  streaming {SIMPLEWIKI_DUMP.rsplit('/', 1)[-1]}")
    req = urllib.request.Request(SIMPLEWIKI_DUMP, headers={"User-Agent": UA})
    kept: list[str] = []
    kept_chars = 0
    articles = 0
    downloaded = 0
    start = time.time()

    with urllib.request.urlopen(req, timeout=120) as resp:
        decomp = bz2.BZ2Decompressor()
        buffer = ""
        while kept_chars < target_chars:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            downloaded += len(chunk)
            try:
                buffer += decomp.decompress(chunk).decode("utf-8", errors="ignore")
            except (OSError, EOFError):
                break

            while True:
                match = PAGE_RE.search(buffer)
                if not match:
                    break
                page, buffer = match.group(1), buffer[match.end():]

                if "#REDIRECT" in page[:200].upper():
                    continue
                title = TITLE_RE.search(page)
                body = TEXT_RE.search(page)
                if not body:
                    continue
                body = body.group(1)
                if title and title.group(1).startswith(("Wikipedia:", "Template:", "Category:", "Portal:")):
                    continue

                clean = clean_block(strip_wikitext(body), min_len=120)
                if len(clean) < 400:
                    continue
                block = f"{title.group(1)}.\n\n{clean}" if title else clean
                for piece in dedupe(block.split("\n\n"), seen):
                    kept.append(piece)
                    kept_chars += len(piece) + 2
                articles += 1

                if kept_chars >= target_chars:
                    break

            if int(time.time() - start) % 15 == 0:
                print(f"    {downloaded/1e6:6.0f} MB read | {articles:5d} articles | "
                      f"{kept_chars/1e6:.1f}M chars kept", end="\r")

    text = "\n\n".join(kept)
    print("")
    return text, f"ok wikipedia: {articles} articles, {len(text)/1e6:.1f}M chars ({downloaded/1e6:.0f} MB read)"


# -------------------------------------------------------------------- sources
def pull_tinystories(megabytes: float, seen: set) -> tuple[str, str]:
    limit = int(megabytes * 1_000_000)
    try:
        raw = fetch(TINYSTORIES_URL, headers={"Range": f"bytes=0-{limit}"}).decode("utf-8", errors="ignore")
    except RuntimeError as exc:
        return "", f"skip tinystories: {exc}"

    blocks = dedupe(clean_block(raw.replace("<|endoftext|>", "\n\n"), min_len=60).split("\n\n"), seen)
    text = "\n\n".join(blocks)
    return text, f"ok tinystories: {len(text)/1e6:.1f}M chars"


def gutenberg_paths(book_id: int) -> list[str]:
    digits = "/".join(str(book_id))
    return [
        f"{PG_MIRROR}/{digits}/{book_id}/{book_id}-0.txt",
        f"{PG_MIRROR}/{digits}/{book_id}/{book_id}-8.txt",
        f"{PG_MIRROR}/{digits}/{book_id}/pg{book_id}.txt",
    ]


def pull_gutenberg(book_id: int, seen: set) -> tuple[str, str]:
    raw = None
    for url in gutenberg_paths(book_id):
        try:
            raw = fetch(url, timeout=40, retries=1).decode("utf-8", errors="ignore")
            break
        except RuntimeError:
            continue
    if not raw:
        return "", f"skip {book_id}: unavailable"

    body = raw
    m = START_RE.search(body)
    if m:
        body = body[m.end():]
    m = END_RE.search(body)
    if m:
        body = body[: m.start()]

    cleaned = clean_block(body)
    if len(cleaned) < 20_000:
        return "", f"skip {book_id}: too little usable text"

    title = ""
    tm = re.search(r"Title:\s*(.+)", raw[:2000])
    if tm:
        title = tm.group(1).strip()

    blocks = dedupe(cleaned.split("\n\n"), seen)
    text = "\n\n".join(blocks)
    return text, f"ok {book_id}: {len(text)/1e3:.0f}k chars — {title[:50] or 'untitled'}"


GUTENBERG_IDS = [
    1342, 2701, 84, 1661, 11, 98, 1400, 1952, 1260, 345, 5200, 174, 76, 74,
    244, 1232, 1228, 5001, 1497, 3207, 4300, 2814, 159, 113, 120, 121, 768,
    219, 996, 16328, 25344, 158, 205, 3600, 30254, 45, 46, 47, 2600, 1399,
    2554, 28054, 3825, 514, 829, 932, 160, 164, 1727, 1998,
]


# ----------------------------------------------------------------------- main
def write_sources_report(path: Path, rows: list[tuple[str, str, str]]) -> None:
    lines = [
        "# Corpus sources",
        "",
        "All training text below is free to use: public domain or freely licensed.",
        "",
        "| Source | License | Notes |",
        "|---|---|---|",
    ]
    for name, license_, note in rows:
        lines.append(f"| {name} | {license_} | {note} |")
    lines += [
        "",
        "Project Gutenberg texts are public domain in the United States. The",
        "Project Gutenberg header, footer and licence pages are stripped and never",
        "enter the corpus.",
        "TinyStories is released under CDLA-Sharing-1.0.",
        "Simple English Wikipedia text is CC BY-SA 4.0; keep that attribution if you",
        "redistribute the dataset itself.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_seen(existing: str) -> set:
    seen = set()
    for chunk in existing.split("\n\n"):
        for piece in (chunk, *chunk.split("\n")):
            piece = piece.strip()
            if piece:
                seen.add(hashlib.blake2b(piece.encode(), digest_size=16).digest())
    return seen


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a free English corpus into input.txt")
    ap.add_argument("--wiki-mb", type=float, default=25.0, help="MB of Wikipedia text to keep (0 to skip)")
    ap.add_argument("--tinystories-mb", type=float, default=20.0, help="0 to skip")
    ap.add_argument("--books", type=int, default=0, help="Gutenberg books (0 = skip; site is down)")
    ap.add_argument("--replace", action="store_true", help="rebuild input.txt instead of appending")
    ap.add_argument("--repair", action="store_true",
                    help="re-clean and deduplicate the existing input.txt in place, no downloads")
    ap.add_argument("--max-new-mb", type=float, default=80.0, help="hard cap on new text")
    args = ap.parse_args()

    input_path = BASE_DIR / "input.txt"
    backup_path = BASE_DIR / "input.original.txt"

    if input_path.exists() and not backup_path.exists():
        backup_path.write_bytes(input_path.read_bytes())
        print(f"Backed up original corpus -> {backup_path.name}")

    if args.repair:
        raw = input_path.read_text(encoding="utf-8")
        cleaned = clean_block(raw)
        seen: set = set()
        blocks = dedupe(cleaned.split("\n\n"), seen)
        text = "\n\n".join(blocks)
        input_path.write_text(text, encoding="utf-8")
        print(f"Repair: {len(raw)/1e6:.1f}M -> {len(text)/1e6:.1f}M chars, "
              f"{len(blocks):,} paragraphs kept, "
              f"{(len(raw)-len(text))/max(len(raw),1)*100:.1f}% removed")
        print("Next:  python prep.py")
        return

    existing = "" if args.replace else (input_path.read_text(encoding="utf-8") if input_path.exists() else "")
    seen = build_seen(existing)
    print(f"Base corpus: {len(existing)/1e6:.1f}M chars ({'replacing' if args.replace else 'appending'})")

    cap = args.max_new_mb * 1_000_000
    parts: list[str] = []
    total = 0
    sources: list[tuple[str, str, str]] = []

    if args.wiki_mb > 0:
        print("\nSimple English Wikipedia dump")
        started = time.time()
        text, msg = pull_wikipedia_dump(min(args.wiki_mb, (cap - total) / 1e6) * 1_000_000, seen)
        print(f"  {msg} ({time.time()-started:.0f}s)")
        if text:
            parts.append(text)
            total += len(text)
        sources.append(("Simple English Wikipedia", "CC BY-SA 4.0",
                        f"{args.wiki_mb:.0f} MB target, dump stream"))

    if args.tinystories_mb > 0 and total < cap:
        print("\nTinyStories")
        text, msg = pull_tinystories(min(args.tinystories_mb, (cap - total) / 1e6), seen)
        print(f"  {msg}")
        if text:
            parts.append(text)
            total += len(text)
        sources.append(("TinyStories", "CDLA-Sharing-1.0", f"{args.tinystories_mb:.0f} MB slice"))

    if args.books > 0 and total < cap:
        print(f"\nProject Gutenberg ({args.books} books)")
        ok = 0
        for n, book_id in enumerate(GUTENBERG_IDS[: args.books], 1):
            text, msg = pull_gutenberg(book_id, seen)
            print(f"  [{n}/{args.books}] {msg}")
            if text:
                parts.append(text)
                total += len(text)
                ok += 1
            if total >= cap:
                break
        sources.append(("Project Gutenberg", "public domain (US)", f"{ok} books"))

    new_text = "\n\n".join(p for p in parts if p)
    if not new_text:
        raise SystemExit("Nothing downloaded — check network")

    combined = new_text if args.replace else (existing + "\n\n" + new_text if existing else new_text)
    input_path.write_text(combined, encoding="utf-8")
    write_sources_report(BASE_DIR / "data_sources.md", sources)

    print("")
    print(f"New text   : {len(new_text)/1e6:.1f}M chars ({len(new_text.split())/1e6:.2f}M words)")
    print(f"input.txt  : {len(combined)/1e6:.1f}M chars, {combined.count(chr(10))+1:,} lines")
    print(f"Backup     : {backup_path.name}")
    print("Licences   : data_sources.md")
    print("")
    print("Next:  python prep.py    (re-tokenize, then python train.py)")


if __name__ == "__main__":
    main()
