"""
Translate Makro product names and brands from Thai to English.
Uses deep-translator (free Google Translate, no API key needed).

Install: pip install deep-translator

Output: makro_translated.json
  - Same structure as makro_complete.json
  - Adds fields: name_en, brand_en
  - Resumes from where it left off if interrupted (progress saved every 100 items)
"""

import json
import time
import sys

try:
    from deep_translator import GoogleTranslator
except ImportError:
    print("Installing deep-translator...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "deep-translator"])
    from deep_translator import GoogleTranslator

CACHE_FILE   = "makro_translated.json"
SOURCE_FILE  = "makro_complete.json"
BATCH_SIZE   = 1       # translate one at a time (more reliable)
SAVE_EVERY   = 50      # save progress every N products
SLEEP_SEC    = 0.15    # delay between requests to avoid rate limiting

# ── load source ──────────────────────────────────────────────────────────────

print(f"Loading {SOURCE_FILE}...")
with open(SOURCE_FILE, encoding="utf-8") as f:
    makro_raw = json.load(f)
print(f"  Total products: {len(makro_raw):,}")

# ── load existing progress ────────────────────────────────────────────────────

try:
    with open(CACHE_FILE, encoding="utf-8") as f:
        translated = json.load(f)
    print(f"  Resuming — {len(translated):,} already translated")
except FileNotFoundError:
    translated = []
    print("  Starting fresh")

already_done = {p["product_key"] for p in translated if "name_en" in p}
translator = GoogleTranslator(source="th", target="en")

# ── translate ─────────────────────────────────────────────────────────────────

def safe_translate(text):
    """Translate Thai text to English. Returns original on failure."""
    if not text or not text.strip():
        return text or ""
    # If already mostly ASCII/English, skip translation
    thai_chars = sum(1 for c in text if "\u0e00" <= c <= "\u0e7f")
    if thai_chars < 3:
        return text
    try:
        result = translator.translate(text)
        return result or text
    except Exception as e:
        err_safe = str(e).encode("ascii", "ignore").decode("ascii")
        print(f"    [warn] translate failed: {err_safe}")
        time.sleep(1.0)
        return text

remaining = [p for p in makro_raw if p.get("product_key") not in already_done]
print(f"  Remaining to translate: {len(remaining):,}\n")

for i, product in enumerate(remaining):
    name    = product.get("name", "") or ""
    brand   = product.get("brand", "") or ""

    name_en  = safe_translate(name)
    time.sleep(SLEEP_SEC)
    brand_en = safe_translate(brand)
    time.sleep(SLEEP_SEC)

    enriched = {**product, "name_en": name_en, "brand_en": brand_en}
    translated.append(enriched)

    done_total = len(already_done) + i + 1
    if (i + 1) % SAVE_EVERY == 0 or (i + 1) == len(remaining):
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(translated, f, ensure_ascii=False, indent=2)
        pct = done_total / len(makro_raw) * 100
        name_safe    = name[:50].encode("ascii", "ignore").decode("ascii")
        name_en_safe = name_en[:50].encode("ascii", "ignore").decode("ascii")
        print(f"  [{done_total:,}/{len(makro_raw):,}] {pct:.1f}%  |  {name_safe} -> {name_en_safe}")

print(f"\nDone! Saved to {CACHE_FILE}")
print(f"Total translated: {len(translated):,}")
