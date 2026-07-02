"""
Convert PriceHawk_SKUList_Release1.xlsx → cfw_release1.json

The output JSON has the exact same field names that cfw_to_product() in matcher.py
expects, so you can pass it directly to run.py:

    python convert_xlsx.py
    python run.py --cfw cfw_release1.json --output matched_release1.json --report report_release1.txt

Column mapping  (xlsx → cfw_products.json key):
  SKU                  → SKU
  Barcode IBC          → Barcode
  Product_Name_ENG     → Product Name (EN)
  Product_Name_TH      → Product Name (TH)
  Sub-Dept Name        → Category Name        (best proxy for category)
  Brand                → Brand
  Model                → Model
  Pack Size            → Pack Size
  น้ำหนัก สินค้า(กก.) → น้ำหนัก สินค้า(กก.)
  ส่วนสูง สินค้า(ซม.) → ส่วนสูง สินค้า(ซม.)
  ความกว้าง สินค้า(ซม.) → ความกว้าง สินค้า(ซม.)
  ความยาว สินค้า(ซม.) → ความยาว สินค้า(ซม.)
  Dept                 → Dept
  Dept Name            → Dept Name
  Sub-Dept             → Sub-Dept
  Class                → Class
  Class Name           → Class Name
  Sub-Class            → Sub-Class
  Sub-Class Name       → Sub-Class Name
  POS PRICE            → 0  (not in xlsx)
"""

import sys
import io
import json
import os
import argparse

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

try:
    import openpyxl
except ImportError:
    print("openpyxl not found. Install it: pip install openpyxl")
    sys.exit(1)


def convert(xlsx_path: str, output_path: str) -> None:
    print(f"Reading: {xlsx_path}")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active

    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        print("ERROR: workbook is empty.")
        sys.exit(1)

    # Build header → column index map (case-insensitive strip)
    raw_headers = rows[0]
    header_map = {str(h).strip(): i for i, h in enumerate(raw_headers) if h is not None}

    def col(name: str):
        """Return column index for header name, or None if missing."""
        return header_map.get(name)

    # Verify required columns exist
    required = ["SKU", "Product_Name_ENG", "Product_Name_TH", "Brand"]
    missing = [r for r in required if col(r) is None]
    if missing:
        print(f"ERROR: Missing required columns: {missing}")
        print(f"Available columns: {list(header_map.keys())}")
        sys.exit(1)

    def get(row, name, default=None):
        idx = col(name)
        if idx is None:
            return default
        v = row[idx] if idx < len(row) else None
        return v if v is not None else default

    def to_str(v, default=""):
        return str(v).strip() if v is not None else default

    def to_float(v, default=0.0):
        try:
            return float(v) if v is not None else default
        except (ValueError, TypeError):
            return default

    records = []
    skipped = 0

    for row_num, row in enumerate(rows[1:], start=2):
        sku = get(row, "SKU")
        if not sku:
            skipped += 1
            continue

        # Dimensions — xlsx uses ความยาว/ความกว้าง/ส่วนสูง
        dim_length = to_float(get(row, "ความยาว สินค้า(ซม.)"))
        dim_width  = to_float(get(row, "ความกว้าง สินค้า(ซม.)"))
        dim_height = to_float(get(row, "ส่วนสูง สินค้า(ซม.)"))

        # Use Sub-Dept Name as Category Name (closest match to existing structure)
        # Also store Class Name as sub-category for richer matching context
        sub_dept_name = to_str(get(row, "Sub-Dept Name"))
        class_name    = to_str(get(row, "Class Name"))
        category_name = sub_dept_name or class_name

        record = {
            "SKU"                     : to_str(sku),
            "Barcode"                 : to_str(get(row, "Barcode IBC"), ""),
            "Product Name (EN)"       : to_str(get(row, "Product_Name_ENG")),
            "Product Name (TH)"       : to_str(get(row, "Product_Name_TH")),
            "Category Name"           : category_name,
            "Dept"                    : to_str(get(row, "Dept")),
            "Dept Name"               : to_str(get(row, "Dept Name")),
            "Sub-Dept"                : to_str(get(row, "Sub-Dept")),
            "Sub-Dept Name"           : sub_dept_name,
            "Class"                   : to_str(get(row, "Class")),
            "Class Name"              : class_name,
            "Sub-Class"               : to_str(get(row, "Sub-Class")),
            "Sub-Class Name"          : to_str(get(row, "Sub-Class Name")),
            "Brand"                   : to_str(get(row, "Brand")),
            "Model"                   : to_str(get(row, "Model")),
            "Pack Size"               : to_float(get(row, "Pack Size"), 1),
            "POS PRICE"               : 0,
            "น้ำหนัก สินค้า(กก.)"    : to_float(get(row, "น้ำหนัก สินค้า(กก.)")),
            "ส่วนสูง สินค้า(ซม.)"    : dim_height,
            "ความกว้าง สินค้า(ซม.)"  : dim_width,
            "ความยาว สินค้า(ซม.)"    : dim_length,
            # Extra fields kept for reference but not used by matcher
            "Color Name"              : "",
            "KVI"                     : to_str(get(row, "KVI")),
            "Buyer_ID"                : to_str(get(row, "Buyer_ID")),
        }
        records.append(record)

    wb.close()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Converted : {len(records):,} products  ({skipped} rows skipped)")
    print(f"Output    : {output_path}")
    print()
    print("To run matching:")
    rel_out = os.path.basename(output_path)
    print(f"  python run.py --cfw {rel_out} --output matched_release1.json --report report_release1.txt")


if __name__ == "__main__":
    base   = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(base)

    parser = argparse.ArgumentParser(description="Convert CFW xlsx → matcher-ready JSON")
    parser.add_argument(
        "--input",
        default=os.path.join(parent, "PriceHawk_SKUList_Release1.xlsx"),
        help="Path to xlsx file (default: ../PriceHawk_SKUList_Release1.xlsx)",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base, "cfw_release1.json"),
        help="Output JSON path (default: match-system/cfw_release1.json)",
    )
    args = parser.parse_args()
    convert(args.input, args.output)
