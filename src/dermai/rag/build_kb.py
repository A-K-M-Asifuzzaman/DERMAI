"""Fetch and chunk the MedlinePlus knowledge base.

Retrieval quality is bounded by corpus quality, so the corpus is built from a
single authoritative, public-domain source with real URLs rather than scraped
prose of unknown provenance. Every chunk keeps its title and URL so the assistant
can cite it and a reader can check it.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from xml.etree import ElementTree

from dermai.rag.sources import CLASS_QUERIES, WIKI_GAPS

API = "https://wsearch.nlm.nih.gov/ws/query"
UA = "dermai-thesis-research/0.1 (educational project)"


WIKI_API = "https://en.wikipedia.org/api/rest_v1/page/summary/"
WIKI_EXTRACT = "https://en.wikipedia.org/w/api.php"


@dataclass
class Chunk:
    text: str
    title: str
    url: str
    topic: str
    classes: list[str]
    tier: str = "medlineplus"  # provenance tier; surfaced in citations


def fetch_wikipedia(title: str) -> dict | None:
    """Plain-text lead + sections for one article, via the MediaWiki API."""
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "exsectionformat": "plain",
            "format": "json",
            "titles": title,
            "redirects": "1",
        }
    )
    req = urllib.request.Request(f"{WIKI_EXTRACT}?{params}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    pages = data.get("query", {}).get("pages", {})
    for pid, page in pages.items():
        if pid == "-1" or "extract" not in page:
            continue
        text = page["extract"]
        # Drop the tail sections: they are bibliography, not clinical content.
        for marker in ("\n\nReferences", "\n\nExternal links", "\n\nFurther reading", "\n\nSee also"):
            text = text.split(marker)[0]
        return {
            "title": page["title"],
            "FullSummary": text.strip(),
            "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(page['title'].replace(' ', '_'))}",
        }
    return None


def _strip_html(raw: str) -> str:
    """MedlinePlus wraps matched terms in <span class="qt0"> and uses <p> blocks."""
    text = re.sub(r"<p>", "\n\n", raw)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    return re.sub(r"[ \t]+", " ", text).strip()


def fetch_topic(term: str, retmax: int = 6) -> list[dict]:
    """Fetch topics for `term`, keeping only those the term actually names.

    MedlinePlus search is fuzzy and generous: "lupus" also returns Joint Disorders
    and Raynaud Phenomenon, "sun exposure" returns Vitamin D, "drug reactions"
    returns Drug Use and Addiction. Taking the top-k unfiltered built a corpus that
    was ~40% off-topic -- including Telehealth and Coping with Disasters -- and a
    noisy corpus is worse than a small one, because retrieval will confidently serve
    the noise. (Searching "molluscum contagiosum" returned Pubic Lice.)

    So a topic is kept only when the query term appears in its title, one of its
    alternative titles, or its MeSH headings -- i.e. the topic is *about* the term,
    not merely adjacent to it. This keeps Lupus (title match) while dropping Joint
    Disorders, and it does so without a hand-maintained URL allowlist.
    """
    params = urllib.parse.urlencode({"db": "healthTopics", "term": term, "retmax": retmax})
    req = urllib.request.Request(f"{API}?{params}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        root = ElementTree.fromstring(resp.read())

    needle = term.lower().strip()
    out = []
    for doc in root.findall(".//document"):
        rec: dict = {"url": doc.get("url", ""), "alt": [], "mesh": [], "groups": []}
        for content in doc.findall("content"):
            name = content.get("name", "")
            value = _strip_html("".join(content.itertext()))
            if name in {"title", "FullSummary"}:
                rec[name] = value
            elif name == "altTitle":
                rec["alt"].append(value)
            elif name == "mesh":
                rec["mesh"].append(value)
            elif name == "groupName":
                rec["groups"].append(value)

        if not (rec.get("title") and rec.get("FullSummary")):
            continue

        haystack = " | ".join([rec["title"], *rec["alt"], *rec["mesh"]]).lower()
        # Match the whole phrase, or every word of it (so "tinea infections" matches
        # the "Tinea Infections" topic, and "skin cancer" does not match "Eye Cancer").
        if needle in haystack or all(w in haystack for w in needle.split()):
            out.append(rec)
    return out


def chunk_text(text: str, target: int = 900, overlap: int = 150) -> list[str]:
    """Split on paragraph boundaries, packing up to ~`target` characters.

    Paragraph-aligned chunks keep a claim and its qualifier together. Splitting on a
    fixed character count would happily cut "see a doctor if" away from "it bleeds",
    which in this domain is the difference between safe and dangerous advice.
    """
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paras:
        if buf and len(buf) + len(para) + 2 > target:
            chunks.append(buf)
            buf = (buf[-overlap:] + "\n\n" + para) if overlap else para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        chunks.append(buf)
    return chunks


def build(out_path) -> list[Chunk]:
    # One topic can serve several classes (skin cancer -> Melanoma and BCC), so
    # dedupe by URL and record every class that pointed at it.
    by_url: dict[str, dict] = {}
    coverage: dict[str, set] = {label: set() for label in CLASS_QUERIES}
    for label, terms in CLASS_QUERIES.items():
        for term in terms:
            try:
                docs = fetch_topic(term)
            except Exception as exc:  # noqa: BLE001
                print(f"  !! {label} / {term}: {exc}")
                continue
            for d in docs:
                rec = by_url.setdefault(
                    d["url"], {"title": d["title"], "summary": d["FullSummary"], "classes": set()}
                )
                rec["classes"].add(label)
                coverage[label].add(d["title"])
            print(f"  {label:<26} {term:<24} -> {len(docs)} kept")
            time.sleep(0.34)  # be a good citizen of a public API

    # Fill the classes MedlinePlus does not cover at our granularity.
    print("\n--- filling gaps from Wikipedia (tier 2) ---")
    wiki: dict[str, dict] = {}
    for label, titles in WIKI_GAPS.items():
        for title in titles:
            try:
                doc = fetch_wikipedia(title)
            except Exception as exc:  # noqa: BLE001
                print(f"  !! {label} / {title}: {exc}")
                continue
            if not doc:
                print(f"  !! {label} / {title}: no article")
                continue
            rec = wiki.setdefault(
                doc["url"], {"title": doc["title"], "summary": doc["FullSummary"], "classes": set()}
            )
            rec["classes"].add(label)
            coverage[label].add(f"{doc['title']} [wiki]")
            print(f"  {label:<26} {title:<26} -> {len(doc['FullSummary'])} chars")
            time.sleep(0.2)

    # A class with no retrievable source is a silent hole: the assistant would be
    # asked about it and would have nothing grounded to say. Surface it loudly.
    print("\n--- knowledge-base coverage ---")
    for label, titles in coverage.items():
        status = "OK  " if titles else "GAP!"
        print(f"  {status} {label:<26} {', '.join(sorted(titles)) if titles else '(no sources)'}")

    chunks: list[Chunk] = []
    for source, tier in ((by_url, "medlineplus"), (wiki, "wikipedia")):
        for url, rec in source.items():
            for piece in chunk_text(rec["summary"]):
                chunks.append(
                    Chunk(
                        text=piece,
                        title=rec["title"],
                        url=url,
                        topic=rec["title"],
                        classes=sorted(rec["classes"]),
                        tier=tier,
                    )
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c)) + "\n")
    return chunks
