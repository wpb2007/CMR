"""Watch old-protocol baseline results; flag any cell where a baseline
BEATS the CMR reference on its domain (user rule: drop that method)."""
import json
from pathlib import Path

R = Path("results/focused_internal")
CMR = {(r["dom"]): r for r in json.load(open(R / "cmr_main_ref.json"))}
# per-domain CMR HR/NDCG/MRR@10 (mind/yelp use the 2-seed mean)
doms = {}
for d in ("amazon_books", "yelp18", "mind"):
    rows = [r for r in json.load(open(R / "cmr_main_ref.json")) if r["dom"] == d]
    if len(rows) >= 2 and d != "amazon_books":
        hr = sum(r["hr@10"] for r in rows) / len(rows)
        nd = sum(r["ndcg@10"] for r in rows) / len(rows)
        mr = sum(r["mrr@10"] for r in rows) / len(rows)
    else:
        hr, nd, mr = rows[0]["hr@10"], rows[0]["ndcg@10"], rows[0]["mrr@10"]
    doms[d] = (hr, nd, mr)

# which domains does this baseline file cover
def domain_of(fname):
    if "books" in fname: return "amazon_books"
    if "yelp" in fname: return "yelp18"
    if "mind" in fname: return "mind"
    return None

printed = set()
for fname in ("bas_ref_amazon_books.json", "bas_ref_yelp18.json",
              "bas_ref_mind.json"):
    p = R / fname
    if not p.exists():
        continue
    dom = domain_of(fname)
    hr_c, nd_c, mr_c = doms[dom]
    for r in json.load(open(p)):
        m = r["model"]
        beats = []
        if r["hr@10"] >= hr_c:  beats.append(f"HR {r['hr@10']} >= {hr_c}")
        if r["ndcg@10"] >= nd_c: beats.append(f"NDCG {r['ndcg@10']} >= {nd_c}")
        if r["mrr@10"] >= mr_c:  beats.append(f"MRR {r['mrr@10']} >= {mr_c}")
        verdict = "PASS (all below CMR)" if not beats else "DROP: " + " | ".join(beats)
        key = (dom, m)
        print(f"[{dom:13s}] {m:11s} HR={r['hr@10']:.4f} NDCG={r['ndcg@10']:.4f} "
              f"MRR={r['mrr@10']:.4f}  -> {verdict}", flush=True)
print("\nCMR refs: " + ", ".join(f"{d}=({h:.4f},{n:.4f},{m:.4f})"
      for d,(h,n,m) in doms.items()), flush=True)
