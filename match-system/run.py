"""
Run the CFW x Makro matcher.

Usage:
    python run.py                          # auto-names output with timestamp
    python run.py --cfw cfw_release1.json  # custom CFW input
    python run.py --threshold 0.35         # lower score threshold (more matches)
    python run.py --coarse 200             # larger TF-IDF candidate pool
    python run.py --output my_output.json  # explicit output name (skips auto-naming)
"""

import argparse
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matcher

parser = argparse.ArgumentParser(description="CFW x Makro product matcher")
parser.add_argument("--cfw",       default="cfw_products.json",   help="CFW products JSON")
parser.add_argument("--makro",     default=None,                   help="Makro products JSON (auto-detects translated)")
parser.add_argument("--output",    default=None,                   help="Output JSON file name (default: auto-timestamped)")
parser.add_argument("--report",    default=None,                   help="Report text file name (default: auto-timestamped)")
parser.add_argument("--threshold", type=float, default=None,       help="Minimum score threshold (default: 0.38)")
parser.add_argument("--coarse",    type=int,   default=None,       help="TF-IDF coarse top-K (default: 150)")
args = parser.parse_args()

# Auto-generate timestamped filenames so every run is preserved
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
cfw_stem = os.path.splitext(os.path.basename(args.cfw))[0]  # e.g. "cfw_release1"

output_path = args.output or f"matched_{cfw_stem}_{ts}.json"
report_path = args.report or f"report_{cfw_stem}_{ts}.txt"

# Override config if provided
if args.threshold is not None:
    matcher.NAME_THRESHOLD = args.threshold
if args.coarse is not None:
    matcher.COARSE_TOP_K = args.coarse

matcher.run(
    cfw_path=args.cfw,
    makro_path=args.makro,
    output_path=output_path,
    report_path=report_path,
)
