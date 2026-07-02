"""
CFW x Makro Product Matcher
Adapted from PriceHawk's ProductMix4Matcher pipeline.

Pipeline:
  1. TF-IDF char n-gram coarse stage  → top-150 candidates per CFW product
  2. 6-dimension fine scoring         → weighted similarity score
  3. Output matched_products.json (same schema as before)

Inputs : cfw_products.json, makro_translated.json
Output : matched_products.json, match_report.txt

Install deps: pip install scikit-learn rapidfuzz
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import json, re, os
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

try:
    from rapidfuzz import fuzz as rfuzz
    USE_RAPIDFUZZ = True
except ImportError:
    USE_RAPIDFUZZ = False

# ── config ────────────────────────────────────────────────────────────────────

COARSE_TOP_K   = 150     # TF-IDF candidates per CFW product
FINAL_TOP_N    = 10      # max matches kept in output per CFW product
NAME_THRESHOLD = 0.40    # minimum total_score to count as a match

WEIGHTS = {
    "name"      : 0.55,
    "brand"     : 0.18,
    "model"     : 0.10,
    "price"     : 0.05,
    "volume"    : 0.06,
    "dimensions": 0.06,
}

# ── text helpers ──────────────────────────────────────────────────────────────

def normalize_text(text):
    if not text:
        return ""
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s\u0E00-\u0E7F]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_numbers(text):
    """Extract meaningful numbers (ignore pack counts like 'x6')."""
    if not text:
        return []
    # Remove patterns like "x6", "x 12" (pack multipliers)
    text = re.sub(r"\bx\s*\d+\b", " ", str(text), flags=re.IGNORECASE)
    return [float(n) for n in re.findall(r"\d+\.?\d*", text)]


def text_similarity(a, b):
    a, b = normalize_text(a), normalize_text(b)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def token_based_similarity(text1, text2):
    """
    Jaccard + weighted overlap + fuzzy unmatched tokens + number penalty.
    Ported directly from PriceHawk token_based_similarity().
    """
    t1 = normalize_text(text1)
    t2 = normalize_text(text2)
    if not t1 or not t2:
        return 0.0

    toks1 = set(t1.split())
    toks2 = set(t2.split())
    if not toks1 or not toks2:
        return 0.0

    inter = toks1 & toks2
    union = toks1 | toks2
    jaccard          = len(inter) / len(union)
    weighted_overlap = len(inter) / min(len(toks1), len(toks2))

    # number penalty
    nums1 = set(re.findall(r"\d+\.?\d*", t1))
    nums2 = set(re.findall(r"\d+\.?\d*", t2))
    number_penalty = 1.0
    if nums1 and nums2 and not (nums1 & nums2):
        number_penalty = 0.5

    # fuzzy unmatched tokens
    unmatched1 = toks1 - inter
    unmatched2 = toks2 - inter
    fuzzy_matches = 0
    for tok1 in unmatched1:
        for tok2 in unmatched2:
            ratio = (rfuzz.ratio(tok1, tok2) / 100) if USE_RAPIDFUZZ else SequenceMatcher(None, tok1, tok2).ratio()
            if ratio > 0.8:
                fuzzy_matches += 0.5
                break
    max_tok    = max(len(toks1), len(toks2))
    fuzzy_score = fuzzy_matches / max_tok if max_tok else 0.0

    return (0.4 * jaccard + 0.5 * weighted_overlap + 0.1 * fuzzy_score) * number_penalty


def compare_numbers(nums1, nums2):
    """Compare two lists of numbers with ±5% tolerance."""
    if not nums1 or not nums2:
        return 0.0
    matches = 0
    for n1 in nums1:
        for n2 in nums2:
            if abs(n1 - n2) / max(n1, n2, 1) < 0.05:
                matches += 1
                break
    return matches / max(len(nums1), len(nums2))


def price_similarity(p1, p2):
    if not p1 or not p2 or p1 == 0 or p2 == 0:
        return 0.0
    diff = abs(p1 - p2) / max(p1, p2)
    if diff < 0.10:
        return 1.0 - diff
    elif diff < 0.30:
        return 0.7 - (diff - 0.1)
    return max(0, 0.5 - diff)

# ── field extractors for CFW and Makro ───────────────────────────────────────

def cfw_to_product(p):
    """Normalize a CFW record into a common product dict."""
    # Pack size info: extract from name or Pack Size field
    pack = p.get("Pack Size") or 1
    # Volume/weight from Thai field
    vol_raw = str(p.get("น้ำหนัก สินค้า(กก.)", "") or "")
    dim_raw = (
        f"{p.get('ความยาว สินค้า(ซม.)','')} "
        f"{p.get('ความกว้าง สินค้า(ซม.)','')} "
        f"{p.get('ส่วนสูง สินค้า(ซม.)','')}".strip()
    )
    return {
        "sku"          : str(p.get("SKU", "")),
        "barcode"      : str(p.get("Barcode", "")),
        "name"         : p.get("Product Name (EN)", "") or "",
        "name_th"      : p.get("Product Name (TH)", "") or "",
        "brand"        : p.get("Brand", "") or "",
        "model"        : p.get("Model", "") or "",
        "category"     : p.get("Category Name", "") or "",
        "current_price": p.get("POS PRICE") or 0,
        "volume"       : vol_raw,
        "dimensions"   : dim_raw,
        "color"        : p.get("Color Name", "") or "",
        "pack_size"    : pack,
        "_raw"         : p,
    }


def makro_to_product(p):
    """Normalize a Makro (translated) record into a common product dict."""
    return {
        "sku"          : str(p.get("sku", "")),
        "barcode"      : str(p.get("barcode", "")),
        "name"         : p.get("name_en", "") or p.get("name", "") or "",
        "name_th"      : p.get("name", "") or "",
        "brand"        : p.get("brand_en", "") or p.get("brand", "") or "",
        "model"        : p.get("model", "") or "",
        "category"     : p.get("category", "") or "",
        "current_price": p.get("current_price") or 0,
        "volume"       : p.get("volume", "") or "",
        "dimensions"   : p.get("dimensions", "") or "",
        "color"        : p.get("color", "") or "",
        "url"          : p.get("url", ""),
        "_raw"         : p,
    }

# ── similarity scoring ────────────────────────────────────────────────────────

def calculate_similarity(cfw_p, mkr_p):
    """
    6-dimension weighted scoring (adapted from PriceHawk calculate_similarity).
    Returns (total_score, breakdown_dict)
    """
    scores = {}

    # 1. Name — token-based (handles number penalty + fuzzy tokens)
    scores["name"] = token_based_similarity(cfw_p["name"], mkr_p["name"]) * WEIGHTS["name"]

    # 2. Brand — text similarity (no brand dict for CFW, rely on text)
    brand_sim = text_similarity(cfw_p["brand"], mkr_p["brand"])
    # Boost if brand appears in competitor name (handles missing brand metadata)
    if cfw_p["brand"] and cfw_p["brand"].lower() in mkr_p["name"].lower():
        brand_sim = max(brand_sim, 0.6)
    scores["brand"] = brand_sim * WEIGHTS["brand"]

    # 3. Model
    scores["model"] = text_similarity(cfw_p["model"], mkr_p["model"]) * WEIGHTS["model"]

    # 4. Price
    scores["price"] = price_similarity(
        cfw_p["current_price"], mkr_p["current_price"]
    ) * WEIGHTS["price"]

    # 5. Volume / weight
    vol_nums_cfw = extract_numbers(cfw_p["volume"])
    vol_nums_mkr = extract_numbers(mkr_p["volume"])
    scores["volume"] = compare_numbers(vol_nums_cfw, vol_nums_mkr) * WEIGHTS["volume"]

    # 6. Dimensions
    dim_nums_cfw = extract_numbers(cfw_p["dimensions"])
    dim_nums_mkr = extract_numbers(mkr_p["dimensions"])
    scores["dimensions"] = compare_numbers(dim_nums_cfw, dim_nums_mkr) * WEIGHTS["dimensions"]

    total = sum(scores.values())
    return total, scores

# ── TF-IDF coarse stage ───────────────────────────────────────────────────────

def build_tfidf_index(products):
    texts = []
    for p in products:
        combined = f"{p['name']} {p['brand']} {p['model']}"
        texts.append(normalize_text(combined))

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=50000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def coarse_match_tfidf(cfw_products, makro_products, top_k=COARSE_TOP_K):
    print("  Building TF-IDF index for Makro products...")
    vectorizer, makro_tfidf = build_tfidf_index(makro_products)

    print("  Vectorizing CFW products...")
    cfw_texts = [
        normalize_text(f"{p['name']} {p['brand']} {p['model']}")
        for p in cfw_products
    ]
    cfw_tfidf = vectorizer.transform(cfw_texts)

    print("  Computing cosine similarity (batched)...")
    chunk_size = 200
    all_candidates = []

    for start in range(0, len(cfw_products), chunk_size):
        end = min(start + chunk_size, len(cfw_products))
        sim = sklearn_cosine(cfw_tfidf[start:end], makro_tfidf)
        for row in sim:
            top_idx = np.argpartition(row, -top_k)[-top_k:]
            top_idx = top_idx[np.argsort(row[top_idx])[::-1]]
            all_candidates.append(top_idx.tolist())

    return all_candidates

# ── load data ─────────────────────────────────────────────────────────────────

print("Loading data...")
with open("cfw_products.json", encoding="utf-8") as f:
    cfw_raw = json.load(f)

MAKRO_FILE = "makro_translated.json" if os.path.exists("makro_translated.json") else "makro_complete.json"
print(f"  Makro file: {MAKRO_FILE}")
with open(MAKRO_FILE, encoding="utf-8") as f:
    makro_raw = json.load(f)

print(f"  CFW    : {len(cfw_raw):,}")
print(f"  Makro  : {len(makro_raw):,}")

cfw_products   = [cfw_to_product(p)   for p in cfw_raw]
makro_products = [makro_to_product(p) for p in makro_raw]

# Barcode index
makro_by_barcode = {
    p["barcode"]: p for p in makro_products if p["barcode"]
}

# ── stage 1: coarse TF-IDF ────────────────────────────────────────────────────

print("\nStage 1: TF-IDF coarse matching...")
all_candidates = coarse_match_tfidf(cfw_products, makro_products, top_k=COARSE_TOP_K)

# ── stage 2: fine scoring ─────────────────────────────────────────────────────

print("\nStage 2: Fine scoring candidates...")
results_exact  = []
results_fuzzy  = []
unmatched_cfw  = []

for i, cfw_p in enumerate(cfw_products):
    if i % 5000 == 0:
        print(f"  {i:,}/{len(cfw_products):,}")

    cfw_bc = cfw_p["barcode"]

    # ── barcode exact match ───────────────────────────────────────────────
    if cfw_bc and cfw_bc in makro_by_barcode:
        mkr_p = makro_by_barcode[cfw_bc]
        score, breakdown = calculate_similarity(cfw_p, mkr_p)
        results_exact.append({
            "match_type"   : "barcode",
            "score"        : 100.0,
            "cfw_sku"      : cfw_p["sku"],
            "cfw_barcode"  : cfw_bc,
            "cfw_name_en"  : cfw_p["name"],
            "cfw_name_th"  : cfw_p["name_th"],
            "cfw_brand"    : cfw_p["brand"],
            "cfw_price"    : cfw_p["current_price"],
            "makro_sku"    : mkr_p["sku"],
            "makro_barcode": mkr_p["barcode"],
            "makro_name"   : mkr_p["name_th"],
            "makro_brand"  : mkr_p["brand"],
            "makro_price"  : mkr_p["current_price"],
            "makro_url"    : mkr_p["url"],
            "score_breakdown": breakdown,
        })
        continue

    # ── fine score the TF-IDF candidates ─────────────────────────────────
    candidate_indices = all_candidates[i]
    scored = []
    for idx in candidate_indices:
        mkr_p = makro_products[idx]
        score, breakdown = calculate_similarity(cfw_p, mkr_p)
        scored.append((score, breakdown, mkr_p))

    scored.sort(key=lambda x: -x[0])
    best_score, best_breakdown, best_mkr = scored[0] if scored else (0, {}, None)

    if best_score >= NAME_THRESHOLD and best_mkr:
        results_fuzzy.append({
            "match_type"     : "fuzzy_tfidf",
            "score"          : round(best_score, 4),
            "cfw_sku"        : cfw_p["sku"],
            "cfw_barcode"    : cfw_bc,
            "cfw_name_en"    : cfw_p["name"],
            "cfw_name_th"    : cfw_p["name_th"],
            "cfw_brand"      : cfw_p["brand"],
            "cfw_price"      : cfw_p["current_price"],
            "makro_sku"      : best_mkr["sku"],
            "makro_barcode"  : best_mkr["barcode"],
            "makro_name"     : best_mkr["name_th"],
            "makro_brand"    : best_mkr["brand"],
            "makro_price"    : best_mkr["current_price"],
            "makro_url"      : best_mkr["url"],
            "score_breakdown": best_breakdown,
        })
    else:
        unmatched_cfw.append({
            "cfw_sku"       : cfw_p["sku"],
            "cfw_barcode"   : cfw_bc,
            "cfw_name_en"   : cfw_p["name"],
            "cfw_name_th"   : cfw_p["name_th"],
            "cfw_brand"     : cfw_p["brand"],
            "cfw_price"     : cfw_p["current_price"],
            "best_score"    : round(best_score, 4),
            "best_candidate": best_mkr["name_th"] if best_mkr else None,
        })

# ── output ────────────────────────────────────────────────────────────────────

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
    "used_translation": MAKRO_FILE == "makro_translated.json",
    "coarse_top_k"   : COARSE_TOP_K,
    "score_threshold": NAME_THRESHOLD,
    "weights"        : WEIGHTS,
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
        if k == "weights":
            f.write(f"  {'weights':<24}: {v}\n")
        else:
            f.write(f"  {k:<24}: {v}\n")

    f.write("\n\nTOP 30 MATCHES (by score)\n" + "-" * 60 + "\n")
    for m in all_matches[:30]:
        bd = m.get("score_breakdown", {})
        f.write(
            f"[{m['score']:.4f}] [{m['match_type']}]\n"
            f"  CFW  : {m['cfw_name_en'][:60]}\n"
            f"  Makro: {m['makro_name'][:60]}\n"
            f"  Price: CFW={m['cfw_price']}  Makro={m['makro_price']}\n"
            f"  Scores: name={bd.get('name',0):.3f} brand={bd.get('brand',0):.3f} "
            f"model={bd.get('model',0):.3f} price={bd.get('price',0):.3f} "
            f"vol={bd.get('volume',0):.3f} dim={bd.get('dimensions',0):.3f}\n\n"
        )

    f.write("\nHARDEST-TO-MATCH (top 20 unmatched by best_score)\n" + "-" * 60 + "\n")
    top_un = sorted(unmatched_cfw, key=lambda x: -x["best_score"])[:20]
    for u in top_un:
        f.write(
            f"  CFW : {u['cfw_name_en'][:60]}\n"
            f"  Best: {str(u['best_candidate'])[:60]} (score={u['best_score']})\n\n"
        )

print("\nResults:")
for k, v in summary.items():
    if k not in ("weights",):
        print(f"  {k:<24}: {v}")
print("\nOutputs: matched_products.json  match_report.txt")
