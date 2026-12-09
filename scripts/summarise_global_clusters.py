"""Full breakdown of the groups the 94 % threshold produces on the whole
library, after dereplication.

run_global_strain_clustering.py produced the distance matrix. This script
dereplicates at 99.9 %, reclusters, attaches a country to every representative
(from the GenBank record where the description does not carry one), and writes
the per-group table that Section 3.10 refers to.

Usage:
    python scripts/summarise_global_clusters.py
"""
from __future__ import annotations

import collections
import csv
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "global_strain_clusters_2026-10"
OUT = SRC
CUT = 0.94
DEREP = 0.999
CACHE = SRC / "country_cache.json"

NAMED = {"ref:IL": "TYLCV-IL", "ref:Mild": "TYLCV-Mild"}


def fetch_countries(accs):
    cache = json.loads(CACHE.read_text(encoding="utf8")) if CACHE.exists() else {}
    todo = [a for a in accs if a not in cache and re.match(r"^[A-Z]{1,2}_?\d", a)]
    for i in range(0, len(todo), 150):
        chunk = todo[i:i + 150]
        url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
               "?db=nuccore&id=" + ",".join(chunk) + "&rettype=gb&retmode=text")
        try:
            txt = urllib.request.urlopen(url, timeout=180).read().decode(
                "utf8", "replace")
        except Exception as exc:
            print(f"  fetch failed for chunk {i}: {exc}", flush=True)
            continue
        for blk in txt.split("\n//"):
            m = re.search(r"^LOCUS\s+(\S+)", blk, re.M)
            if not m:
                continue
            acc = m.group(1)
            g = re.search(r'/(?:geo_loc_name|country)="([^":]+)', blk)
            hit = [a for a in chunk if a.split(".")[0] == acc]
            if hit:
                cache[hit[0]] = g.group(1).strip() if g else "unknown"
        print(f"  countries {min(i + 150, len(todo))}/{len(todo)}", flush=True)
        time.sleep(0.4)
    for a in accs:
        cache.setdefault(a, "South Korea" if "__" in a else "unknown")
    CACHE.write_text(json.dumps(cache, indent=0, ensure_ascii=False),
                     encoding="utf8")
    # one country, one string: the panel placeholder and the GenBank spellings
    # of the same country must not be counted twice
    alias = {"Korea (panel)": "South Korea", "Korea": "South Korea",
             "Republic of Korea": "South Korea", "Viet Nam": "Vietnam",
             "USA": "United States"}
    return {a: alias.get(v, v) for a, v in cache.items()}


def main():
    meta = json.loads((SRC / "names.json").read_text(encoding="utf8"))
    names, tag = meta["names"], meta["tag"]
    D = np.load(SRC / "distance_matrix.npy")
    idx = {n: i for i, n in enumerate(names)}

    # dereplicate, keeping panel isolates as representatives where possible
    keep, absorbed = [], collections.defaultdict(list)
    for n in sorted(names, key=lambda x: (0 if tag[x].startswith("KR") else 1, x)):
        i = idx[n]
        hit = next((k for k in keep if 1 - D[i, idx[k]] >= DEREP), None)
        if hit:
            absorbed[hit].append(n)
        else:
            keep.append(n)
    print(f"{len(names)} -> {len(keep)} representatives "
          f"({len(names) - len(keep)} absorbed)", flush=True)

    ki = [idx[k] for k in keep]
    Dk = D[np.ix_(ki, ki)].astype(float)
    lab = fcluster(linkage(squareform(Dk, checks=False), method="average"),
                   t=1 - CUT, criterion="distance")
    cnt = collections.Counter(lab)
    order = {c: r for r, (c, _) in enumerate(cnt.most_common(), 1)}
    groups = collections.defaultdict(list)
    for n, c in zip(keep, lab):
        groups[order[c]].append(n)

    print("resolving countries", flush=True)
    country = fetch_countries(keep)

    rows = []
    for g in sorted(groups):
        mem = groups[g]
        ii = [keep.index(m) for m in mem]
        sub = Dk[np.ix_(ii, ii)]
        tri = sub[np.triu_indices(len(ii), 1)] if len(ii) > 1 else np.array([0.0])
        cs = collections.Counter(country.get(m, "unknown") for m in mem)
        cs.pop("unknown", None)
        named = sorted({NAMED[tag[m]] for m in mem if tag[m] in NAMED})
        kr = sum(1 for m in mem if tag[m].startswith("KR")
                 or country.get(m, "").startswith("South Korea"))
        jp = sum(1 for m in mem if tag[m].startswith("JP")
                 or country.get(m, "") == "Japan")
        rows.append({
            "group": f"G{g}", "n": len(mem),
            "korean": kr, "japanese": jp, "other": len(mem) - kr - jp,
            "n_countries": len(cs),
            "top_countries": "; ".join(f"{k} {v}" for k, v in cs.most_common(4)),
            "carries_strain_name": ", ".join(named) if named else "none",
            "mean_identity": round(100 * (1 - tri.mean()), 2),
            "min_identity": round(100 * (1 - tri.max()), 2),
            "members": ";".join(mem),
        })

    with open(OUT / "global_group_summary.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "members"],
                           delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "global_group_members.tsv", "w", newline="",
              encoding="utf8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["group", "name", "tag", "country"])
        for r in rows:
            for m in r["members"].split(";"):
                w.writerow([r["group"], m, tag[m], country.get(m, "unknown")])

    print(f"\n=== {len(rows)} groups at {CUT:.0%}, average linkage, "
          f"{len(keep)} dereplicated genomes ===")
    print(f"{'grp':>4} {'n':>5} {'KR':>4} {'JP':>4} {'other':>6} "
          f"{'#ctry':>6} {'mean':>7} {'min':>7}  name / countries")
    for r in rows:
        print(f"{r['group']:>4} {r['n']:5d} {r['korean']:4d} {r['japanese']:4d} "
              f"{r['other']:6d} {r['n_countries']:6d} "
              f"{r['mean_identity']:6.2f}% {r['min_identity']:6.2f}%  "
              f"{r['carries_strain_name']:<22s} {r['top_countries'][:54]}")
    named_n = sum(1 for r in rows if r["carries_strain_name"] != "none")
    print(f"\ngroups carrying an existing strain name: {named_n} / {len(rows)}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
