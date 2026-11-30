"""Prepare linked English–Khmer Tatoeba sentences with their original credits."""

import argparse
import bz2
import hashlib
import json
from pathlib import Path
import re
import unicodedata


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).replace("\u200b", "").split())


def sentences(path, ids):
    result = {}
    with bz2.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            sid, _, text, speaker, *_ = line.rstrip("\n").split("\t")
            if sid in ids and speaker not in ("", r"\N"):
                result[sid] = (clean(text), speaker)
    return result


def prepare(directory):
    path = directory / "khm-eng_links.tsv.bz2"
    with bz2.open(path, "rt", encoding="utf-8") as lines:
        links = {tuple(line.split()) for line in lines if line.strip()}
    km_ids, en_ids = map(set, zip(*links))
    km = sentences(directory / "khm_sentences_detailed.tsv.bz2", km_ids)
    en = sentences(directory / "eng_sentences_detailed.tsv.bz2", en_ids)
    seen = {"km": set(), "en": set()}
    order = lambda link: hashlib.sha256(":".join(link).encode()).hexdigest()
    for km_id, en_id in sorted(links, key=order):
        if km_id not in km or en_id not in en:
            continue
        khmer, km_author = km[km_id]
        english, en_author = en[en_id]
        if not (2 <= len(khmer) <= 140 and 2 <= len(english) <= 140):
            continue
        if not re.search(r"[\u1780-\u17a2]", khmer) or not re.search(r"[A-Za-z]", english):
            continue
        keys = {
            lang: "".join(c for c in text.casefold() if unicodedata.category(c)[0] in "LMN")
            for lang, text in (("km", khmer), ("en", english))
        }
        if any(key in seen[lang] for lang, key in keys.items()):
            continue
        for lang, key in keys.items():
            seen[lang].add(key)
        bucket = int(order((km_id, en_id))[:8], 16) % 20
        yield {
            "km": khmer, "en": english,
            "split": "test" if bucket == 0 else "validation" if bucket == 1 else "train",
            "credits": {"km": [km_id, km_author], "en": [en_id, en_author]},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("w", encoding="utf-8") as file:
        for row in prepare(args.downloads):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
