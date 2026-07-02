"""
Product matcher: CFW (cfw_products.json) vs Makro (makro_translated.json)

Matching strategy (in order of priority):
1. Barcode exact match
2. Brand token inverted-index narrowing + fuzzy name match (English vs English)
3. Name token inverted-index fallback

Requires: makro_translated.json  (run translate_makro.py first)
Output  : matched_products.json, match_report.txt  (same schema as before)
"""

import json
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
import os

# ── text helpers ──────────────────────────────────────────────────────────────

def normalize(text):
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", str(text))
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_sort(text):
    return " ".join(sorted(normalize(text).split()))


def fuzzy_ratio(a, b):
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio() * 100


STOP_TOKENS = {
    "g", "kg", "ml", "l", "oz", "x", "pack", "pcs", "pc",
    "unit", "units", "bottle", "bottles", "can", "cans",
    "box", "boxes", "bag", "bags", "set", "the", "and", "of",
}


def name_tokens(text):
    toks = set(normalize(text).split())
    return {t for t in toks if len(t) >= 2 and t not in STOP_TOKENS and not t.isdigit()}

# ── load data ─────────────────────────────────────────────────────────────────

print("Loading data...")
with open("cfw_products.json", encoding="utf-8") as f:
    cfw_raw = json.load(f)

# Prefer translated file; fall back to original
MAKRO_FILE = "makro_translated.json" if os.path.exists("makro_translated.json") else "makro_complete.json"
print(f"  Using Makro file: {MAKRO_FILE}")
with open(MAKRO_FILE, encoding="utf-8") as f:
    makro_raw = json.load(f)

using_translated = MAKRO_FILE == "makro_translated.json"
if using_translated:
    translated_count = sum(1 for p in makro_raw if p.get("name_en"))
    print(f"  Makro products with English names: {translated_count:,}/{len(makro_raw):,}")

print(f"  CFW    : {len(cfw_raw):,}")
print(f"  Makro  : {len(makro_raw):,}")

# ── build Makro indexes ───────────────────────────────────────────────────────

makro_by_barcode = {}
brand_index = defaultdict(set)   # en token -> set of makro indices
name_index  = defaultdict(set)

makro_meta = []

for idx, p in enumerate(makro_raw):
    bc = str(p.get("barcode", "")).strip()
    if bc:
        makro_by_barcode[bc] = p

    # Use translated names when available, fall back to original
    name_en  = p.get("name_en") or p.get("name", "") or ""
    brand_en = p.get("brand_en") or p.get("brand", "") or ""

    brand_toks = name_tokens(brand_en)
    name_toks  = name_tokens(name_en)

    for t in brand_toks:
        brand_index[t].add(idx)
    for t in name_toks:
        name_index[t].add(idx)

    makro_meta.append({
        "brand_toks" : brand_toks,
        "name_toks"  : name_toks,
        "token_name" : token_sort(name_en),
        "token_brand": token_sort(brand_en),
        "product"    : p,
    })

# ── matching ──────────────────────────────────────────────────────────────────

NAME_THRESHOLD = 72
BRAND_BOOST    = 10
MAX_CANDIDATES = 300

results_exact = []
results_fuzzy = []
unmatched_cfw = []

print("\nMatching...")

for i, cfw_p in enumerate(cfw_raw):
    if i % 5000 == 0:
        print(f"  {i:,}/{len(cfw_raw):,}")

    cfw_bc      = str(cfw_p.get("Barcode", "")).strip()
    cfw_name_en = cfw_p.get("Product Name (EN)", "") or ""
    cfw_name_th = cfw_p.get("Product Name (TH)", "") or ""
    cfw_brand   = cfw_p.get("Brand", "") or ""
    cfw_sku     = cfw_p.get("SKU", "")
    cfw_price   = cfw_p.get("POS PRICE")

    # ── 1. Barcode exact match ────────────────────────────────────────────
    if cfw_bc and cfw_bc in makro_by_barcode:
        mkr_p = makro_by_barcode[cfw_bc]
        results_exact.append({
            "match_type"   : "barcode",
            "score"        : 100,
            "cfw_sku"      : cfw_sku,
            "cfw_barcode"  : cfw_bc,
            "cfw_name_en"  : cfw_name_en,
            "cfw_name_th"  : cfw_name_th,
            "cfw_brand"    : cfw_brand,
            "cfw_price"    : cfw_price,
            "makro_sku"    : mkr_p.get("sku"),
            "makro_barcode": mkr_p.get("barcode"),
            "makro_name"   : mkr_p.get("name"),
            "makro_brand"  : mkr_p.get("brand"),
            "makro_price"  : mkr_p.get("current_price"),
            "makro_url"    : mkr_p.get("url"),
        })
        continue

    # ── 2. Candidate retrieval via inverted index ─────────────────────────
    cfw_brand_toks = name_tokens(cfw_brand)
    cfw_name_toks  = name_tokens(cfw_name_en)
    cfw_brand_norm = normalize(cfw_brand)
    cfw_tok        = token_sort(cfw_name_en)

    candidates = set()
    for t in cfw_brand_toks:
        candidates |= brand_index.get(t, set())
    if len(candidates) < 5:
        for t in cfw_name_toks:
            candidates |= name_index.get(t, set())
    # always also pull name-index candidates
    for t in cfw_name_toks:
        candidates |= name_index.get(t, set())

    candidates = list(candidates)[:MAX_CANDIDATES]

    # ── 3. Score candidates ───────────────────────────────────────────────
    best_score = 0.0
    best_meta  = None

    for idx in candidates:
        m = makro_meta[idx]
        score = fuzzy_ratio(cfw_tok, m["token_name"])

        if cfw_brand_norm and m["token_brand"]:
            brand_sim = fuzzy_ratio(cfw_brand_norm, m["token_brand"])
            if brand_sim >= 80:
                score = min(100, score + BRAND_BOOST)

        if score > best_score:
            best_score = score
            best_meta  = m

    if best_score >= NAME_THRESHOLD and best_meta:
        mkr_p = best_meta["product"]
        results_fuzzy.append({
            "match_type"   : "fuzzy_name",
            "score"        : round(best_score, 1),
            "cfw_sku"      : cfw_sku,
            "cfw_barcode"  : cfw_bc,
            "cfw_name_en"  : cfw_name_en,
            "cfw_name_th"  : cfw_name_th,
            "cfw_brand"    : cfw_brand,
            "cfw_price"    : cfw_price,
            "makro_sku"    : mkr_p.get("sku"),
            "makro_barcode": mkr_p.get("barcode"),
            "makro_name"   : mkr_p.get("name"),
            "makro_brand"  : mkr_p.get("brand"),
            "makro_price"  : mkr_p.get("current_price"),
            "makro_url"    : mkr_p.get("url"),
        })
    else:
        unmatched_cfw.append({
            "cfw_sku"       : cfw_sku,
            "cfw_barcode"   : cfw_bc,
            "cfw_name_en"   : cfw_name_en,
            "cfw_name_th"   : cfw_name_th,
            "cfw_brand"     : cfw_brand,
            "cfw_price"     : cfw_price,
            "best_score"    : round(best_score, 1),
            "best_candidate": best_meta["product"].get("name") if best_meta else None,
        })

# ── write outputs ─────────────────────────────────────────────────────────────

all_matches = results_exact + results_fuzzy
all_matches.sort(key=lambda x: -x["score"])

summary = {
    "cfw_total"      : len(cfw_raw),
    "makro_total"    : len(makro_raw),
    "barcode_matches": len(results_exact),
    "fuzzy_matches"  : len(results_fuzzy),
    "total_matched"  : len(all_matches),
    "unmatched_cfw"  : len(unmatched_cfw),
    "match_rate_pct" : round(len(all_matches) / len(cfw_raw) * 100, 2),
    "used_translation": using_translated,
}

output = {"summary": summary, "matches": all_matches, "unmatched": unmatched_cfw}

with open("matched_products.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

# ── text report ───────────────────────────────────────────────────────────────

with open("match_report.txt", "w", encoding="utf-8") as f:
    f.write("=" * 60 + "\n")
    f.write("PRODUCT MATCHING REPORT: CFW vs Makro\n")
    f.write("=" * 60 + "\n\n")
    for k, v in summary.items():
        f.write(f"  {k:<24}: {v}\n")

    f.write("\n\nTOP 30 MATCHES (by score)\n" + "-" * 60 + "\n")
    for m in all_matches[:30]:
        f.write(
            f"[{m['score']:5.1f}] [{m['match_type']}]\n"
            f"  CFW  : {m['cfw_name_en'][:60]}\n"
            f"  Makro: {m['makro_name'][:60]}\n"
            f"  Price CFW={m['cfw_price']}  Makro={m['makro_price']}\n\n"
        )

    f.write("\nHARDEST-TO-MATCH CFW PRODUCTS (top 20 by best_score)\n" + "-" * 60 + "\n")
    top_un = sorted(unmatched_cfw, key=lambda x: -x["best_score"])[:20]
    for u in top_un:
        f.write(
            f"  CFW : {u['cfw_name_en'][:60]}\n"
            f"  Best: {str(u['best_candidate'])[:60]} (score={u['best_score']})\n\n"
        )

print("\nResults:")
for k, v in summary.items():
    print(f"  {k:<24}: {v}")
print("\nOutputs: matched_products.json  match_report.txt")
