#!/usr/bin/env python3
"""
Biotoxin Shellfish Closure Event Builder (ME / MA / NH)
Author: Kunal Rathore

Builds an independent closure record for validating model risk (reviewer R3-4).

Stage 1 — HABHub API /api/v1/area-closures/  (or the saved snapshot)
          one record per (harvest area, notice); test records dropped
Stage 2 — download each linked state notice (.doc/.docx/.pdf) once, extract text
Stage 3 — per notice: date (title → text → API date), toxin (PSP/ASP/DSP),
          action = tighten / relax / mixed / unknown
Output  — closure_events.csv     one row per (area, notice)
          closure_notices.csv    one row per notice (text-derived fields)
          closure_annual.csv     per state × area × year × toxin summary

Notes
-----
* HABHub `effectiveDate` is unreliable (e.g. a 04/21/20 notice dated 2026-03-05),
  so the notice date comes from the title, then the notice text.
* Maine notices state changes relative to the current state of a biotoxin area
  ("this notice closes …", "this notice repeals …"); each clause is classified.
* Massachusetts/New Hampshire notices are classified from title + lead text.
* No ASP (domoic acid) records exist in HABHub for MA; Maine ASP appears only
  in a few notices. Toxicity values are not available here (closures only).
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import zipfile

import pandas as pd
import requests

# ============================================================================
# CONFIG
# ============================================================================

HABHUB_API    = "https://habhub-api.whoi.edu/api/v1"
SNAPSHOT_FILE = "raw_data/closures/habhub_area_closures_2026-12-14.json"
NOTICE_DIR    = "raw_data/closures/notices"          # download cache (git-ignored)
OUTPUT_DIR    = "processed_data/closures"
REQUEST_DELAY = 0.2

TEST_TITLE = re.compile(r"\btest|zippy", re.I)
MONTHS     = "January|February|March|April|May|June|July|August|September|October|November|December"

# Maine clause verbs. Ambiguous verbs ("creates", "expands", "adds") are resolved
# by whether the object is an exception area (relax) or a closure (tighten).
ME_TIGHTEN = (r"precautionarily closes|closes|implements|increases|sets a closure|"
              r"reinstates (?:the|an|a) [^,]{0,40}closure|(?:removes|eliminates|reduces)(?: an| one| the)? exception")
ME_RELAX   = r"repeals|reopens|opens|reduces|reinstates|lifts"
ME_AMBIG   = r"creates|expands|adds|redefines"
ME_FILLER  = re.compile(r"^(?:this notice\s+)*(?:also|further|additionally)\s+", re.I)

# ============================================================================
# HELPERS
# ============================================================================

def load_area_closures(refresh: bool) -> list:
    if refresh:
        r = requests.get(f"{HABHUB_API}/area-closures/", timeout=300)
        r.raise_for_status()
        return r.json()["features"]
    with open(SNAPSHOT_FILE) as f:
        return json.load(f)["features"]


def flatten(features: list) -> pd.DataFrame:
    rows = []
    for a in features:
        p = a["properties"]
        for e in p.get("closures") or []:
            rows.append({
                "record_id":   e["id"],
                "state":       p["state"],
                "area":        p["name"],
                "area_desc":   p.get("areaDescription") or "",
                "area_acres":  float(p["acres"]) if p.get("acres") else None,
                "title":       (e.get("title") or "").strip(),
                "api_date":    e.get("effectiveDate"),
                "organism":    e.get("causativeOrganism"),
                "species":     ";".join(s["species"] for s in e.get("species") or []),
                "doc_url":     e.get("documentLink"),
            })
    df = pd.DataFrame(rows)
    return df[~df["title"].str.contains(TEST_TITLE)].reset_index(drop=True)


def cache_path(url: str) -> str:
    h = hashlib.sha1(url.encode()).hexdigest()[:10]
    return os.path.join(NOTICE_DIR, f"{h}_{os.path.basename(url)}")


def download(urls) -> None:
    os.makedirs(NOTICE_DIR, exist_ok=True)
    for i, u in enumerate(urls):
        fn = cache_path(u)
        if os.path.exists(fn):
            continue
        try:
            r = requests.get(u, timeout=60)
            if r.ok:
                with open(fn, "wb") as f:
                    f.write(r.content)
            else:
                print(f"    HTTP {r.status_code}: {u}")
        except Exception as e:
            print(f"    error: {e}: {u}")
        time.sleep(REQUEST_DELAY)
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(urls)}")


def doc_text(b: bytes) -> str:
    """Word 97 binary: text is stored as cp1252 or UTF-16LE runs."""
    a = "\n".join(x.decode("cp1252") for x in re.findall(rb"[\x20-\x7e\r\n\t\x91-\x97]{6,}", b))
    u = "\n".join(x.decode("utf-16le") for x in re.findall(rb"(?:[\x20-\x7e\r\n\t]\x00){6,}", b))
    return u if len(u) > len(a) else a


def pdf_text(path: str) -> str:
    try:
        return subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True,
                              text=True, encoding="utf8", errors="ignore").stdout
    except FileNotFoundError:
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)


def extract_text(path: str) -> str:
    ext = path.rsplit(".", 1)[-1].lower()
    try:
        if ext == "docx":
            x = zipfile.ZipFile(path).read("word/document.xml").decode("utf8")
            t = re.sub(r"<[^>]+>", "", re.sub(r"</w:p>", "\n", x))
        elif ext == "pdf":
            t = pdf_text(path)
        elif ext == "doc":
            with open(path, "rb") as f:
                t = doc_text(f.read())
        else:
            t = ""
    except Exception as e:
        print(f"    text error {os.path.basename(path)}: {e}")
        t = ""
    return re.sub(r"\s+", " ", t.replace("\r", "\n"))


def parse_title_date(title: str):
    m = re.match(r"^\s*(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})", title)
    if not m:
        return None
    mo, d, y = (int(g) for g in m.groups())
    y = y + 2000 if y < 100 else y
    if not 2005 <= y <= 2030:          # typo years in titles (e.g. "06/02/222")
        return None
    try:
        return pd.Timestamp(year=y, month=mo, day=d)
    except ValueError:
        return None


def parse_text_date(text: str):
    m = re.search(rf"({MONTHS})\s+(\d{{1,2}}),\s*(\d{{4}})", text)
    return pd.to_datetime(" ".join(m.groups()), format="%B %d %Y", errors="coerce") if m else None


def toxin_of(text: str, organism: str | None) -> str:
    t = []
    if re.search(r"\bPSP\b|paralytic|red tide|saxitoxin", text, re.I): t.append("PSP")
    if re.search(r"\bASP\b|amnesic|domoic", text, re.I):               t.append("ASP")
    if re.search(r"\bDSP\b|diarrh|okadaic", text, re.I):               t.append("DSP")
    if not t and organism:
        t = {"Alexandrium spp.": ["PSP"], "Dinophysis sp.": ["DSP"]}.get(organism, [])
    return "+".join(t) or "unknown"


def classify_title(title: str) -> str:
    """Fallback when the notice file is missing or has no text (e.g. scanned PDF)."""
    if re.search(r"repeal|lift|re-?open|open(?:ed|ing)?\b", title, re.I):
        return "relax"
    if re.search(r"clos", title, re.I):
        return "tighten"
    return "unknown"


def classify_me(title: str, text: str) -> tuple[str, str]:
    """Classify every 'this notice …' clause of a Maine notice."""
    clauses = re.findall(r"this notice (?!is in effect|can be|this notice)(.{0,600}?)(?: due to| because|\. |$)",
                         text, re.I)
    if not clauses:
        return classify_title(title), ""
    kinds = set()
    for clause in clauses:
        for part in re.split(r",\s*(?:and\s+)?|\band\b", clause):
            part = ME_FILLER.sub("", part.strip()).lower()
            if not part:
                continue
            if re.match(ME_AMBIG, part):
                kinds.add("relax" if re.search(r"exception", part[:80]) else "tighten")
            elif re.match(ME_TIGHTEN, part):
                kinds.add("tighten")
            elif re.match(ME_RELAX, part):
                kinds.add("relax")
    kind = "mixed" if len(kinds) > 1 else (kinds.pop() if kinds else "unknown")
    return kind, " | ".join(clauses)[:300]


def classify_ma_nh(title: str, text: str) -> tuple[str, str]:
    """MA DMF notices: '… closure issued on <date> will be rescinded' = relax;
    'closure of / closing <area>' = tighten. Falls back to the title."""
    if len(text) < 200:
        return classify_title(title), title[:300]
    relax   = re.search(r"rescind|lifted|re-?open(?:ed|ing|s)?\b|open(?:ed)? to (?:the )?harvest", text, re.I)
    tighten = re.search(r"closure of|closing\b|(?:is|are) (?:hereby )?closed to|precautionary (?:PSP |DSP |ASP )?closure (?:of|for|in)",
                        text, re.I)
    if relax and tighten:
        # rescinding notices restate what stays closed; the first operative verb wins
        kind = "relax" if relax.start() < tighten.start() or re.search(r"rescind", text, re.I) else "tighten"
    else:
        kind = "relax" if relax else ("tighten" if tighten else classify_title(title))
    m = relax or tighten
    return kind, (text[max(0, m.start() - 80): m.start() + 200] if m else title)[:300]

# ============================================================================
# MAIN
# ============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="fetch live from HABHub instead of snapshot")
    args = ap.parse_args()

    ev = flatten(load_area_closures(args.refresh))
    print(f"Records after dropping tests: {len(ev)}  ({ev.state.value_counts().to_dict()})")

    urls = sorted(ev["doc_url"].dropna().unique())
    print(f"Downloading {len(urls)} unique notices -> {NOTICE_DIR}")
    download(urls)

    notices = []
    for u in urls:
        fn = cache_path(u)
        notices.append({"doc_url": u, "text": extract_text(fn) if os.path.exists(fn) else ""})
    nt = pd.DataFrame(notices)
    ev = ev.merge(nt, on="doc_url", how="left")
    ev["text"] = ev["text"].fillna("")

    ev["title_date"] = pd.to_datetime(ev["title"].map(parse_title_date))
    ev["text_date"]  = pd.to_datetime(ev["text"].map(parse_text_date))
    ev["notice_date"] = ev["title_date"].fillna(ev["text_date"]).fillna(pd.to_datetime(ev["api_date"]))
    ev["date_source"] = (ev["title_date"].notna().map({True: "title"})
                         .fillna(ev["text_date"].notna().map({True: "text"})).fillna("api"))
    ev["toxin"] = [toxin_of(t, o) for t, o in zip(ev["text"], ev["organism"])]

    acts = [classify_me(ti, t) if s == "ME" else classify_ma_nh(ti, t)
            for s, ti, t in zip(ev["state"], ev["title"], ev["text"])]
    ev["action"], ev["action_text"] = zip(*acts)
    ev["year"] = ev["notice_date"].dt.year

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cols = ["record_id", "state", "area", "area_desc", "area_acres", "notice_date", "date_source",
            "year", "toxin", "organism", "action", "species", "title", "action_text", "api_date", "doc_url"]
    ev = ev.sort_values(["state", "area", "notice_date"])
    ev[cols].to_csv(f"{OUTPUT_DIR}/closure_events.csv", index=False)

    nl = (ev.drop_duplicates(["state", "doc_url", "title"])
            [["state", "notice_date", "year", "toxin", "action", "title", "action_text", "doc_url"]])
    nl.to_csv(f"{OUTPUT_DIR}/closure_notices.csv", index=False)

    tight = ev[ev["action"].isin(["tighten", "mixed"])]
    relax = ev[ev["action"].isin(["relax", "mixed"])]
    key = ["state", "area", "year", "toxin"]
    annual = (ev.groupby(key).agg(n_notices=("doc_url", "nunique"))
                .join(tight.groupby(key).agg(n_tighten=("doc_url", "nunique"),
                                             first_tighten=("notice_date", "min")))
                .join(relax.groupby(key).agg(n_relax=("doc_url", "nunique"),
                                             last_relax=("notice_date", "max")))
                .reset_index())
    annual["season_days"] = (annual["last_relax"] - annual["first_tighten"]).dt.days
    annual.to_csv(f"{OUTPUT_DIR}/closure_annual.csv", index=False)

    print("\nDate source:", ev["date_source"].value_counts().to_dict())
    print("Action (per area-record):", ev["action"].value_counts().to_dict())
    print("\nNotices by state x year x toxin x action:")
    print(nl.groupby(["state", "year", "toxin", "action"]).size().unstack(fill_value=0).to_string())
    print(f"\nSaved -> {OUTPUT_DIR}/closure_events.csv, closure_notices.csv, closure_annual.csv")


if __name__ == "__main__":
    main()
