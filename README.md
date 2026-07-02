# match-cfw

Matches PriceHawk's CFW product list against Makro's scraped product catalog, so each CFW SKU is linked to its corresponding Makro product for price comparison.

## How it works

The matcher (`match-system/matcher.py`) runs a two-stage pipeline:

1. **TF-IDF coarse stage** — builds a character n-gram TF-IDF index over Makro product names and pulls the top-K (default 150) candidates per CFW product by cosine similarity.
2. **Fine scoring** — scores each candidate on 6 weighted dimensions (name, brand, model, price, volume, dimensions) and applies penalties/bonuses for things like protein-type conflicts (beef vs. pork vs. seafood, etc.), anatomy mismatches, flavor mismatches, and pack-size agreement.

Exact barcode matches are accepted immediately at score 100. Everything else needs to clear `NAME_THRESHOLD` (default 0.38) to be accepted; matches scoring between 0.35–0.42 are routed to a review queue for manual checking. `DIS_`/`DISCOUNT`-prefixed CFW variants reuse their parent product's match result instead of being re-scored.

## Project layout

```
match-cfw/
├── PriceHawk_SKUList_Release1.xlsx   # source CFW SKU list (raw export)
├── cfw_products.json                 # CFW product catalog (matcher input)
├── makro_translated.json             # Makro catalog with translated fields (preferred matcher input)
├── makro_complete.json               # Makro catalog, untranslated fallback
├── match-system/
│   ├── matcher.py                    # core matching engine
│   ├── run.py                        # CLI entry point
│   ├── convert_xlsx.py               # converts the xlsx SKU list into matcher-ready JSON
│   ├── cfw_release1.json             # converted CFW input for Release 1
│   ├── matched_*.json                # matcher output (per run)
│   └── report_*.txt / match_report_*.txt  # human-readable run summaries
├── old/, result1/, result2/          # earlier iterations of the matcher, kept for reference
└── explore.ipynb                     # exploratory notebook
```

## Setup

```
pip install scikit-learn rapidfuzz openpyxl numpy
```

`rapidfuzz` is optional — the matcher falls back to `difflib.SequenceMatcher` if it isn't installed, just slower.

## Usage

Convert a raw CFW xlsx SKU list into the JSON format the matcher expects:

```
cd match-system
python convert_xlsx.py --input ../PriceHawk_SKUList_Release1.xlsx --output cfw_release1.json
```

Run the matcher:

```
cd match-system
python run.py --cfw cfw_release1.json --output matched_release1.json --report report_release1.txt
```

Useful flags:

| Flag | Default | Description |
|---|---|---|
| `--cfw` | `cfw_products.json` | CFW products JSON input |
| `--makro` | auto-detected | Makro products JSON (prefers `makro_translated.json`, falls back to `makro_complete.json`) |
| `--output` | timestamped | Output JSON path |
| `--report` | timestamped | Report text file path |
| `--threshold` | `0.38` | Minimum score to accept a match |
| `--coarse` | `150` | TF-IDF candidate pool size per CFW product |

If `--output`/`--report` are omitted, filenames are auto-timestamped (e.g. `matched_cfw_release1_20260526_180210.json`) so every run is preserved.

## Output

Each entry in the output JSON is a match record:

```json
{
  "match_type": "barcode | fuzzy | ...",
  "review_required": false,
  "score": 0.81,
  "cfw_sku": "...",
  "cfw_barcode": "...",
  "cfw_name_en": "...",
  "cfw_name_th": "...",
  "cfw_brand": "...",
  "cfw_price": 0,
  "makro_sku": "...",
  "makro_barcode": "...",
  "makro_name": "...",
  "makro_brand": "...",
  "makro_price": 0,
  "makro_url": "...",
  "score_breakdown": { "...": "..." }
}
```

The accompanying report file breaks down match counts by confidence tier:

- **HIGH** (score ≥ 0.55, est. >95% precision)
- **MEDIUM** (score 0.42–0.55, est. 80–95% precision)
- **REVIEW** (score 0.35–0.42, needs manual check)
