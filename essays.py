"""Append free essay prose to input.txt (no stories, no fiction).

Essay collections only, all public domain and pulled from the Project Gutenberg
mirror: Montaigne, Bacon, Emerson, Thoreau, Mill, Arnold, Ruskin, Pater,
James, Russell, Chesterton, Swift, and the Federalist Papers.

Each book is stripped of the Gutenberg header/footer, licence pages, tables of
contents, page numbers, illustration captions and running heads, then split into
paragraphs, deduplicated against everything already in input.txt, and appended.

    python essays.py               # append up to 20 MB of essays to input.txt
    python essays.py --max-mb 10   # smaller slice
    python essays.py --per-book-mb 1.5
    python essays.py --dry-run     # report only, writes nothing

Licences are recorded in data_sources.md once text is appended.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from corpus import END_RE, START_RE, build_seen, clean_block, dedupe, fetch

BASE_DIR = Path(__file__).resolve().parent
PG_MIRROR = "https://gutenberg.pglaf.org"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# (gutenberg id, author, title) — essays and essay-like prose only.
ESSAY_BOOKS: list[tuple[int, str, str]] = [
    (3600, "Michel de Montaigne", "Essays"),
    (575, "Francis Bacon", "The Essays or Counsels, Civil and Moral"),
    (2944, "Ralph Waldo Emerson", "Essays, First Series"),
    (16643, "Ralph Waldo Emerson", "Essays, Second Series"),
    (1022, "Henry David Thoreau", "Walking"),
    (1080, "Jonathan Swift", "A Modest Proposal"),
    (1404, "Alexander Hamilton, James Madison, John Jay", "The Federalist Papers"),
    (34901, "John Stuart Mill", "On Liberty"),
    (11224, "John Stuart Mill", "Utilitarianism"),
    (4212, "Matthew Arnold", "Culture and Anarchy"),
    (12628, "Matthew Arnold", "Selections from the Prose Works"),
    (1293, "John Ruskin", "Sesame and Lilies"),
    (2398, "Walter Pater", "The Renaissance: Studies in Art and Poetry"),
    (2040, "Thomas De Quincey", "Confessions of an English Opium-Eater"),
    (621, "William James", "The Varieties of Religious Experience"),
    (26659, "William James", "The Will to Believe, and Other Essays"),
    (5827, "Bertrand Russell", "The Problems of Philosophy"),
    (470, "G. K. Chesterton", "Heretics"),
    (1717, "G. K. Chesterton", "What's Wrong with the World"),
    (16769, "G. K. Chesterton", "Orthodoxy"),
    (11505, "G. K. Chesterton", "All Things Considered"),
    (8092, "G. K. Chesterton", "Tremendous Trifles"),
]

DOT_LEADER = re.compile(r"\.{5,}|_{5,}")
PAGE_NUMBER = re.compile(r"^\s*(?:[\[(]?\d{1,4}[\])]?|[ivxlc]{1,6})\s*$", re.I)
RUNNING_HEAD = re.compile(
    r"^\s*(?:[A-Z][A-Z\s'’.,:;\-—&]{6,}|(?:chapter|essay|book|part|section|letter)\b.{0,40})\s*$",
    re.I,
)
BRACKET_NOISE = re.compile(r"^\s*[\[\{].{0,120}[\]\}]\s*$")
FOOTNOTE_MARK = re.compile(r"\[(?:\d{1,4}|[a-z]|note \d+)\]|\(\d{1,3}\)")
FOOTNOTE_SECTION = re.compile(r"^\s*(?:footnotes?|notes|endnotes|appendix|index|contents)\s*:?\s*$", re.I)
DIGIT_HEAVY = re.compile(r"\d")
SENTENCE = re.compile(r"[.!?](?:\s|$)")
ENGLISH_STOP = re.compile(
    r"\b(the|and|of|to|that|is|in|it|for|a|as|with|this|be|are|was|not|but|his|her|which|by)\b",
    re.I,
)


def decode_text(raw: bytes) -> str:
    """Gutenberg ships UTF-8, but older files are cp1252 with curly quotes."""
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def is_paragraph(text: str) -> bool:
    """Keep real prose paragraphs, drop headings, TOC lines and page furniture."""
    if len(text) < 120 or len(text.split()) < 25:
        return False
    if "\ufffd" in text:
        return False
    words = text.split()
    if len(ENGLISH_STOP.findall(text)) * 100.0 / len(words) < 3.0:
        return False  # Latin quotations, tables, index entries
    sentences = len(SENTENCE.findall(text))
    if sentences >= 8 and len(words) / sentences < 14:
        return False  # run-together note lists
    if len(words) / max(sentences, 1) > 120:
        return False  # index/maxim blobs: thousands of fragments, almost no periods
    if DOT_LEADER.search(text) or PAGE_NUMBER.match(text):
        return False
    if RUNNING_HEAD.match(text) or BRACKET_NOISE.match(text):
        return False
    if FOOTNOTE_SECTION.match(text):
        return False
    if len(DIGIT_HEAVY.findall(text)) > len(text) * 0.12:
        return False
    if sum(ch.isupper() for ch in text) > len(text) * 0.35:
        return False
    if text.count("  ") > len(text) * 0.05:
        return False
    return True


def essay_clean(raw: str) -> str:
    body = raw
    match = START_RE.search(body)
    if match:
        body = body[match.end():]
    match = END_RE.search(body)
    if match:
        body = body[: match.start()]

    cleaned = clean_block(body.replace("\r\n", "\n"), min_len=120, min_words=25)
    paragraphs = []
    for para in cleaned.split("\n\n"):
        para = FOOTNOTE_MARK.sub("", para).strip()
        if is_paragraph(para):
            paragraphs.append(para)
    return "\n\n".join(paragraphs)


def book_candidates(book_id: int) -> list[str]:
    digits = "/".join(str(book_id))
    return [
        f"{PG_MIRROR}/cache/epub/{book_id}/pg{book_id}.txt",
        f"{PG_MIRROR}/{digits}/{book_id}/{book_id}-0.txt",
        f"{PG_MIRROR}/{digits}/{book_id}/{book_id}-8.txt",
        f"{PG_MIRROR}/{digits}/{book_id}/{book_id}.txt",
    ]


def pull_book(book_id: int, per_book_chars: int, seen: set) -> tuple[str, str]:
    raw = None
    for url in book_candidates(book_id):
        try:
            raw = decode_text(fetch(url, timeout=90, retries=1))
            break
        except RuntimeError:
            continue
    if not raw:
        return "", f"skip {book_id}: unavailable"

    cleaned = essay_clean(raw)
    if len(cleaned) < 20_000:
        return "", f"skip {book_id}: too little usable prose ({len(cleaned)/1e3:.0f}k chars)"

    kept: list[str] = []
    chars = 0
    for para in dedupe(cleaned.split("\n\n"), seen):
        kept.append(para)
        chars += len(para) + 2
        if chars >= per_book_chars:
            break

    return "\n\n".join(kept), f"ok {book_id}: {chars/1e6:.2f}M chars kept"


def write_sources_report(path: Path, books: list[tuple[int, str, str, int]]) -> None:
    rows = "\n".join(
        f"| {author} — *{title}* | public domain (US) | Gutenberg #{book_id}, "
        f"{chars/1e6:.2f}M chars" for book_id, author, title, chars in books
    )
    path.write_text(
        "\n".join(
            [
                "# Corpus sources",
                "",
                "All training text below is free to use: public domain or freely licensed.",
                "",
                "## Narrative (earlier runs)",
                "",
                "| Source | License | Notes |",
                "|---|---|---|",
                "| Simple English Wikipedia | CC BY-SA 4.0 | 25 MB target, dump stream |",
                "| TinyStories | CDLA-Sharing-1.0 | 20 MB slice of simple stories |",
                "",
                "## Essays (`python essays.py`)",
                "",
                "Prose essays only — no stories, no fiction. Gutenberg headers, footers,",
                "licence pages, tables of contents and page numbers are stripped and never",
                "enter the corpus.",
                "",
                "| Source | License | Notes |",
                "|---|---|---|",
                rows,
                "",
                "Project Gutenberg texts are public domain in the United States.",
                "Simple English Wikipedia text is CC BY-SA 4.0; keep that attribution if",
                "you redistribute the dataset itself. TinyStories is released under",
                "CDLA-Sharing-1.0.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Append free essays to input.txt")
    ap.add_argument("--out", default=str(BASE_DIR / "input.txt"))
    ap.add_argument("--max-mb", type=float, default=20.0, help="cap on new essay text")
    ap.add_argument("--per-book-mb", type=float, default=3.0, help="cap per book")
    ap.add_argument("--books", type=int, default=len(ESSAY_BOOKS), help="how many books to use")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    out_path = Path(args.out)
    existing = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
    seen = build_seen(existing)
    print(f"Base corpus: {len(existing)/1e6:.1f}M chars, {len(seen):,} hashed blocks")

    cap = int(args.max_mb * 1_000_000)
    per_book = int(args.per_book_mb * 1_000_000)
    parts: list[str] = []
    used: list[tuple[int, str, str, int]] = []
    total = 0
    started = time.time()

    for n, (book_id, author, title) in enumerate(ESSAY_BOOKS[: args.books], 1):
        text, msg = pull_book(book_id, min(per_book, cap - total), seen)
        print(f"  [{n:2d}/{args.books}] {author}, {title}")
        print(f"         {msg}")
        if not text:
            continue
        parts.append(text)
        used.append((book_id, author, title, len(text)))
        total += len(text) + 2
        if total >= cap:
            print(f"  cap reached at {total/1e6:.1f}M chars")
            break

    new_text = "\n\n".join(p for p in parts if p)
    if not new_text:
        raise SystemExit("No essay text collected — check network")

    print("")
    print(f"Essays kept : {len(new_text)/1e6:.1f}M chars ({len(new_text.split())/1e6:.2f}M words) "
          f"from {len(used)} books in {time.time()-started:.0f}s")
    print(f"Per book    : average {len(new_text)/max(len(used),1)/1e6:.2f}M chars")

    if args.dry_run:
        print("Dry run — input.txt untouched")
        return

    combined = (existing + "\n\n" + new_text) if existing else new_text
    out_path.write_text(combined, encoding="utf-8")
    write_sources_report(BASE_DIR / "data_sources.md", used)

    print(f"input.txt   : {len(combined)/1e6:.1f}M chars")
    print(f"Sources     : data_sources.md")
    print("")
    print("Next:  python prep.py    (re-tokenize, then python train.py)")


if __name__ == "__main__":
    main()
