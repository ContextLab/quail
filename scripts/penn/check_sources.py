"""Makes scripts/penn/sources.json: the bibliographic data of every citation key of the
hosted datasets, taken from cdl.bib (the Context Lab bibliography,
https://github.com/ContextLab/CDL-bibliography) and checked against Crossref.

    python scripts/penn/check_sources.py --bib <cdl.bib> --out <dir> [--mailto ADDRESS]
    python scripts/penn/check_sources.py --bib <cdl.bib> --compare scripts/penn/sources.json

The first form looks up the DOI of every key in Crossref and writes <dir>/sources.json and
<dir>/sources.md (a table for reading).  An entry has ``crossref_ok`` true when the title
and year of cdl.bib agree with Crossref; build_hf_dataset.py uses only such entries.
``--mailto`` is passed to Crossref (its "polite" pool); it is not written anywhere.

The second form needs no network: it reads cdl.bib again and checks that the fields taken
from it (authors, title, journal, volume, pages, DOI, the APA citation) are the ones in the
given sources.json.

scripts/penn/sources.json was made with the first form from cdl.bib of
ContextLab/CDL-bibliography at commit b51c96e73aeb9054dcccfb34464a0845c7cce1f7
(branch add-polyn-2009-cmr) on 2026-12-08.
"""
import argparse
import json
import re
import time
import urllib.parse
import urllib.request

KEYS = ("HealKaha16 LohnEtal15 HealEtal14a HealKaha14 MillEtal13 PolyEtal11 PolyEtal09a "
        "PolyEtal09b KleiEtal05 HowaKaha99 KahaEtal02 HowaEtal07a ZaroEtal06 GoloEtal08 "
        "LohnKaha14 Murd62a ZimaEtal18 MannEtal23a HeusEtal21 ChenEtal17").split()
NOTE = {"PolyEtal09a": "Requested as PolyEtal09; renamed to PolyEtal09a on branch add-polyn-2009-cmr "
                       "(still PolyEtal09 on master).",
        "PolyEtal09b": "New entry on branch add-polyn-2009-cmr (not on master)."}
BIB_FIELDS = ("type", "authors", "year", "title", "journal", "booktitle", "volume", "number",
              "pages", "doi", "publisher", "apa")
text = None
mailto = None


def entry(key):
    m = re.search(r"@(\w+)\{" + re.escape(key) + r",\n(.*?)\}\}\n", text, re.S)
    if not m:
        return None
    fields = {"type": m.group(1)}
    for line in (m.group(2) + "}").split("\n"):
        fm = re.match(r"\s*(\w+) = \{(.*)\},?$", line)
        if fm:
            fields[fm.group(1).lower()] = fm.group(2)
    return fields


def plain(s):
    s = re.sub(r"\\textsuperscript\{(\w+)\}", r"\1", s)
    s = re.sub(r"\\[`'^\"~]\{?(\w)\}?", r"\1", s)
    return s.replace("{", "").replace("}", "").replace("--", "\u2013").replace("\\&", "&")


def apa_name(name):
    m = re.match(r"(.*?)\s*(\{[^{}]*\}|\S+)$", name.strip())
    given, family = m.group(1), plain(m.group(2))
    initials = " ".join(p + "." if len(p) == 1 else "-".join(q + "." for q in p.split("-")) if re.fullmatch(r"[A-Z](-[A-Z])+", p) else p
                        for p in plain(given).split())
    return f"{family}, {initials}" if initials else family


def apa(f):
    names = [apa_name(n) for n in f.get("author", "").split(" and ")]
    if len(names) == 1:
        auth = names[0]
    elif len(names) == 2:
        auth = ", & ".join(names)
    else:
        auth = ", ".join(names[:-1]) + ", & " + names[-1]
    title = plain(f.get('title', ''))
    out = f"{auth} ({f.get('year')}). {title}{'' if title.endswith('?') else '.'} "
    venue = plain(f.get("journal", f.get("booktitle", "")))
    if venue:
        out += f"*{venue}*"
        if f.get("volume"):
            out += f", *{plain(f['volume'])}*"
        if f.get("number"):
            out += f"({plain(f['number'])})"
        if f.get("pages"):
            out += f", {plain(f['pages'])}"
        out += "."
    if f.get("doi"):
        out += f" https://doi.org/{f['doi']}"
    return out.strip()


def norm(s):
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"[^a-z0-9]", "", plain(s).lower())


def crossref(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    agent = "quail-check-sources"
    if mailto:
        url += "?mailto=" + urllib.parse.quote(mailto)
        agent += f" (mailto:{mailto})"
    req = urllib.request.Request(url, headers={"User-Agent": agent})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["message"]



def lookup():
    result = {}
    for key in KEYS:
        f = entry(key)
        if f is None:
            result[key] = {"found": False, "crossref_ok": False, "notes": "key not in cdl.bib"}
            continue
        rec = {"found": True, "type": f["type"], "authors": f.get("author", "").split(" and ")}
        for k in ("year", "title", "journal", "booktitle", "volume", "number", "pages", "doi", "publisher"):
            if k in f:
                rec[k] = f[k]
        rec["apa"] = apa(f)
        notes = [NOTE[key]] if key in NOTE else []
        ok = False
        if not f.get("doi"):
            notes.append("no DOI in cdl.bib; not checked against Crossref")
        else:
            try:
                m = crossref(f["doi"])
                ctitle = (m.get("title") or [""])[0]
                years = sorted({str(m[d]["date-parts"][0][0]) for d in ("issued", "published-print", "published-online", "published")
                                if m.get(d) and m[d]["date-parts"][0][0]})
                rec["crossref"] = {"title": ctitle, "years": years,
                                   "container": (m.get("container-title") or [""])[0],
                                   "volume": m.get("volume"), "issue": m.get("issue"), "page": m.get("page"),
                                   "authors": [" ".join(x for x in (a.get("given"), a.get("family"), a.get("name")) if x)
                                               for a in m.get("author", [])]}
                t_ok = norm(ctitle).rstrip() == norm(f.get("title", "")) or norm(ctitle) == norm(f.get("title", "") + ".")
                y_ok = f.get("year") in years
                ok = t_ok and y_ok
                if not t_ok:
                    notes.append(f"title differs from Crossref: {ctitle!r}")
                if not y_ok:
                    notes.append(f"year {f.get('year')} not among Crossref years {years}")
                for bk, ck in (("volume", "volume"), ("number", "issue"), ("pages", "page")):
                    bv, cv = f.get(bk), m.get(ck)
                    if bv and cv and bv.replace("--", "-") != cv:
                        notes.append(f"{bk}: bib {bv!r} vs Crossref {cv!r}")
                    elif cv and not bv:
                        notes.append(f"{bk} absent in bib; Crossref has {cv!r}")
                if len(rec["authors"]) != len(rec["crossref"]["authors"]):
                    notes.append(f"author count: bib {len(rec['authors'])} vs Crossref {len(rec['crossref']['authors'])}")
            except Exception as e:  # report, never guess
                notes.append(f"Crossref lookup failed: {e}")
            time.sleep(0.3)
        rec["crossref_ok"] = ok
        rec["notes"] = "; ".join(notes)
        result[key] = rec

    return result


def write(result, out_dir):
    json.dump(result, open(out_dir + "/sources.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    with open(out_dir + "/sources.md", "w", encoding="utf-8") as h:
        h.write("# Dataset sources: cdl.bib fields checked against Crossref\n\n")
        h.write("|Key|Authors|Year|Title|Journal|Vol|No|Pages|DOI|Crossref OK|Notes|\n|-|-|-|-|-|-|-|-|-|-|-|\n")
        for k, r in result.items():
            if not r.get("found"):
                h.write(f"|{k}|NOT FOUND||||||||no|{r['notes']}|\n")
                continue
            h.write("|" + "|".join([k, ", ".join(plain(a) for a in r["authors"]), r.get("year", ""), plain(r.get("title", "")),
                                    plain(r.get("journal", r.get("booktitle", ""))), r.get("volume", ""), r.get("number", ""),
                                    plain(r.get("pages", "")), r.get("doi", ""), "yes" if r["crossref_ok"] else "no",
                                    r["notes"]]) + "|\n")
        h.write("\n## APA-style citations\n\n")
        for k, r in result.items():
            if r.get("found"):
                h.write(f"- **{k}**: {r['apa']}\n")


def bib_record(key):
    f = entry(key)
    if f is None:
        return None
    rec = {"type": f["type"], "authors": f.get("author", "").split(" and "), "apa": apa(f)}
    for k in ("year", "title", "journal", "booktitle", "volume", "number", "pages", "doi", "publisher"):
        if k in f:
            rec[k] = f[k]
    return rec


def compare(path):
    """Differences between cdl.bib and the cdl.bib fields of sources.json."""
    data = json.load(open(path, encoding="utf-8"))
    bad = []
    for key in KEYS:
        rec, old = bib_record(key), data.get(key)
        if rec is None or old is None:
            bad.append(f"{key}: in cdl.bib {rec is not None}, in {path} {old is not None}")
            continue
        for k in BIB_FIELDS:
            if rec.get(k) != old.get(k):
                bad.append(f"{key}.{k}: cdl.bib {rec.get(k)!r}, {path} {old.get(k)!r}")
    return bad


def main(argv=None):
    global text, mailto
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bib", required=True, help="cdl.bib")
    ap.add_argument("--out", help="folder to write sources.json and sources.md to")
    ap.add_argument("--mailto", help="contact address passed to Crossref (not stored)")
    ap.add_argument("--compare", help="sources.json to check against cdl.bib (no network)")
    args = ap.parse_args(argv)
    text = open(args.bib, encoding="utf-8").read()
    mailto = args.mailto
    if args.compare:
        bad = compare(args.compare)
        for line in bad:
            print("DIFF", line)
        print(f"{len(KEYS)} keys, {len(bad)} differences")
        return 1 if bad else 0
    if not args.out:
        ap.error("--out or --compare is needed")
    result = lookup()
    write(result, args.out)
    for k, r in result.items():
        print(k, r.get("crossref_ok"), "|", r.get("apa", ""), "|", r.get("notes"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
