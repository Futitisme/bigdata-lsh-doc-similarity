"""Dataset collection & format conversion. Owned by Person 1.

Builds the document collection the system runs on:

1. Downloads a real text corpus (20 Newsgroups via scikit-learn — no scraping,
   fully reproducible).
2. Injects a controlled fraction of *near-duplicates* (a copy with a small
   number of random word edits) so the detector has known positives to find.
   The known near-duplicate pairs are written to ``data/ground_truth.json`` for
   Person 2's accuracy evaluation.
3. Writes the collection in two formats:
      * newline-delimited JSON (sharded)  -> data/json/
      * XML <documents> files (sharded)   -> data/xml/

Run from the project root:  python scripts/01_build_dataset.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

# Characters that are illegal in XML 1.0 even when escaped (control chars).
# Newsgroup posts contain raw control bytes, so we strip them before writing XML.
_ILLEGAL_XML = re.compile(
    "["
    "^"
    "\u0009\u000a\u000d"
    "\u0020-\ud7ff"
    "\ue000-\ufffd"
    "\U00010000-\U0010ffff"
    "]"
)


def xml_safe(text: str) -> str:
    """Remove characters that are not valid in XML 1.0."""
    return _ILLEGAL_XML.sub("", text)

# Make ``src`` importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config  # noqa: E402

NUM_SHARDS = 4


def fetch_corpus(categories: list[str], limit: int) -> list[str]:
    """Fetch clean newsgroup bodies (headers/footers/quotes stripped)."""
    from sklearn.datasets import fetch_20newsgroups

    data = fetch_20newsgroups(
        subset="all",
        categories=categories or None,
        remove=("headers", "footers", "quotes"),
        shuffle=True,
        random_state=42,
    )
    docs = []
    for text in data.data:
        text = text.strip()
        # Keep documents with enough content to form meaningful shingles.
        if len(text.split()) >= 20:
            docs.append(text)
        if len(docs) >= limit:
            break
    return docs


def make_near_duplicate(text: str, edit_rate: float, rng: random.Random) -> str:
    """Return a near-duplicate of ``text`` via a few random word edits."""
    words = text.split()
    n_edits = max(1, int(len(words) * edit_rate))
    for _ in range(n_edits):
        if len(words) < 4:
            break
        op = rng.choice(("delete", "duplicate", "swap"))
        i = rng.randrange(len(words))
        if op == "delete":
            words.pop(i)
        elif op == "duplicate":
            words.insert(i, words[i])
        else:  # swap with neighbour
            j = min(i + 1, len(words) - 1)
            words[i], words[j] = words[j], words[i]
    return " ".join(words)


def build_documents(cfg: Config) -> tuple[list[dict], list[dict]]:
    """Build the document records and the ground-truth near-duplicate pairs."""
    ds = cfg.dataset
    rng = random.Random(ds.random_seed)
    corpus = fetch_corpus(ds.categories, ds.num_documents)

    documents: list[dict] = []
    for idx, text in enumerate(corpus):
        documents.append(
            {
                "doc_id": f"doc_{idx:05d}",
                "source": "20newsgroups",
                "title": f"document {idx}",
                "text": text,
            }
        )

    # Inject controlled near-duplicates.
    ground_truth: list[dict] = []
    n_dups = int(len(documents) * ds.near_duplicate_fraction)
    originals = rng.sample(range(len(documents)), k=min(n_dups, len(documents)))
    for n, origin_idx in enumerate(originals):
        origin = documents[origin_idx]
        dup_id = f"dup_{n:05d}_of_{origin['doc_id']}"
        dup_text = make_near_duplicate(origin["text"], ds.near_duplicate_edit_rate, rng)
        documents.append(
            {
                "doc_id": dup_id,
                "source": "20newsgroups-neardup",
                "title": f"near-duplicate of {origin['doc_id']}",
                "text": dup_text,
            }
        )
        a, b = sorted((origin["doc_id"], dup_id))
        ground_truth.append({"doc_a": a, "doc_b": b})

    rng.shuffle(documents)
    return documents, ground_truth


def write_jsonl(documents: list[dict], json_dir: Path) -> None:
    json_dir.mkdir(parents=True, exist_ok=True)
    for f in json_dir.glob("*.jsonl"):
        f.unlink()
    shards = [documents[i::NUM_SHARDS] for i in range(NUM_SHARDS)]
    for s, shard in enumerate(shards):
        lines = [json.dumps(doc, ensure_ascii=False) for doc in shard]
        (json_dir / f"part_{s:02d}.jsonl").write_text("\n".join(lines), encoding="utf-8")


def write_xml(documents: list[dict], xml_dir: Path) -> None:
    xml_dir.mkdir(parents=True, exist_ok=True)
    for f in xml_dir.glob("*.xml"):
        f.unlink()
    shards = [documents[i::NUM_SHARDS] for i in range(NUM_SHARDS)]
    for s, shard in enumerate(shards):
        parts = ["<documents>"]
        for doc in shard:
            parts.append("  <document>")
            for key in ("doc_id", "source", "title", "text"):
                parts.append(f"    <{key}>{escape(xml_safe(doc[key]))}</{key}>")
            parts.append("  </document>")
        parts.append("</documents>")
        (xml_dir / f"part_{s:02d}.xml").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    cfg = Config.load()
    paths = cfg.paths.resolve()
    documents, ground_truth = build_documents(cfg)

    write_jsonl(documents, Path(paths.json_dir))
    write_xml(documents, Path(paths.xml_dir))

    gt_path = Path(paths.raw_dir) / "ground_truth.json"
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.write_text(json.dumps(ground_truth, indent=2))

    print(f"Documents written : {len(documents)}")
    print(f"  originals        : {len(documents) - len(ground_truth)}")
    print(f"  near-duplicates  : {len(ground_truth)}")
    print(f"JSON dir           : {paths.json_dir}")
    print(f"XML dir            : {paths.xml_dir}")
    print(f"Ground truth pairs : {len(ground_truth)} -> {gt_path}")


if __name__ == "__main__":
    main()
