"""
CFW x Makro Product Matcher — core engine
Adapted from PriceHawk's ProductMix4Matcher pipeline.

Pipeline:
  1. TF-IDF char n-gram coarse stage  → top-150 candidates per CFW product
  2. 6-dimension fine scoring         → weighted similarity score
  3. Output matched_products.json

Inputs : ../cfw_products.json, ../makro_translated.json  (or makro_complete.json)
Output : matched_products.json, match_report.txt

Install deps: pip install scikit-learn rapidfuzz
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

import json, re, os, time
from difflib import SequenceMatcher

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

try:
    from rapidfuzz import fuzz as rfuzz
    USE_RAPIDFUZZ = True
except ImportError:
    USE_RAPIDFUZZ = False

# ── logging helper ────────────────────────────────────────────────────────────

_run_start: float = 0.0

def _log(msg: str, *, step_start: float | None = None) -> float:
    """Print a timestamped log line. Returns current time for use as next step_start."""
    now = time.time()
    elapsed_total = now - _run_start if _run_start else 0.0
    if step_start is not None:
        step_sec = now - step_start
        print(f"[{elapsed_total:6.1f}s] {msg}  (+{step_sec:.1f}s)", flush=True)
    else:
        print(f"[{elapsed_total:6.1f}s] {msg}", flush=True)
    return now

# ── config ────────────────────────────────────────────────────────────────────

COARSE_TOP_K   = 150     # TF-IDF candidates per CFW product
NAME_THRESHOLD = 0.38    # minimum total_score to accept a match
REVIEW_THRESHOLD = 0.42  # fuzzy matches below this go to review_queue

WEIGHTS = {
    "name"      : 0.55,
    "brand"     : 0.18,
    "model"     : 0.10,
    "price"     : 0.05,
    "volume"    : 0.06,
    "dimensions": 0.06,
}

TYPE_TOKENS = {
    "meat_beef"       : {"beef", "sirloin", "ribeye", "tenderloin", "brisket", "shank",
                         "striploin", "chuck", "rump", "oxtail", "veal", "wagyu",
                         "วัว", "เนื้อวัว", "เนื้อโค", "โคขุน", "วากิว"},
    "meat_pork"       : {"pork", "bacon", "ham", "sausage", "salami", "chorizo", "lard",
                         "pork belly", "spare rib", "หมู", "เบคอน", "แฮม", "ไส้กรอก",
                         "หมูสามชั้น", "ซี่โครงหมู"},
    "meat_chicken"    : {"chicken", "nugget", "fillet", "poultry", "karaage",
                         "ไก่", "นักเก็ต", "ไก่ทอด"},
    "meat_duck"       : {"duck", "เป็ด", "เนื้อเป็ด"},
    "meat_lamb"       : {"lamb", "mutton", "sheep", "แกะ", "เนื้อแกะ"},
    "seafood"         : {"fish", "salmon", "tuna", "shrimp", "prawn", "squid", "crab",
                         "lobster", "clam", "mussel", "oyster", "octopus", "scallop",
                         "anchovy", "mackerel", "tilapia", "catfish", "surimi", "snapper",
                         "seabass", "grouper", "sardine", "herring",
                         "ปลา", "กุ้ง", "หมึก", "ปู", "หอย", "ซีฟู้ด", "กุ้งแม่น้ำ",
                         "ปลาแซลมอน", "ปลาทูน่า", "ปลากะพง", "ปลาเก๋า"},
    "dairy_butter"    : {"butter", "margarine", "ghee", "shortening",
                         "เนย", "มาการีน", "เนยใส"},
    "dairy_cheese"    : {"cheese", "mozzarella", "cheddar", "parmesan", "brie", "gouda",
                         "ricotta", "feta", "emmental", "gruyere", "camembert",
                         "ชีส", "มอสซาเรลล่า", "เชดด้า"},
    "dairy_cream"     : {"cream", "whipping", "whipped", "topping", "condensed",
                         "ครีม", "วิป", "ครีมข้น", "นมข้นหวาน"},
    "dairy_milk"      : {"milk", "yogurt", "yoghurt", "kefir",
                         "นม", "โยเกิร์ต", "นมสด", "นมพาสเจอร์"},
    "grain_rice"      : {"rice", "jasmine", "fragrant", "glutinous", "sticky",
                         "ข้าว", "ข้าวหอมมะลิ", "ข้าวเหนียว", "ข้าวกล้อง"},
    "grain_flour"     : {"flour", "starch", "powder", "tempura", "batter",
                         "แป้ง", "แป้งสาลี", "แป้งข้าว", "แป้งมัน", "แป้งทอด"},
    "grain_noodle"    : {"noodle", "pasta", "spaghetti", "ramen", "udon", "soba",
                         "vermicelli", "instant noodle", "rice noodle",
                         "เส้น", "บะหมี่", "มาม่า", "เส้นหมี่", "วุ้นเส้น", "เส้นก๋วยเตี๋ยว"},
    "oil_cooking"     : {"oil", "olive oil", "canola", "sunflower", "palm oil",
                         "sesame oil", "coconut oil", "vegetable oil",
                         "น้ำมัน", "น้ำมันพืช", "น้ำมันปาล์ม", "น้ำมันมะกอก",
                         "น้ำมันงา", "น้ำมันรำข้าว", "น้ำมันมะพร้าว"},
    "snack_sweet"     : {"cookie", "biscuit", "cake", "chocolate", "candy", "wafer",
                         "gummy", "jelly", "marshmallow", "brownie", "mochi", "lollipop",
                         "toffee", "caramel", "fudge",
                         "ขนม", "คุกกี้", "บิสกิต", "เค้ก", "ช็อกโกแลต",
                         "ลูกอม", "ทอฟฟี่", "เยลลี่"},
    "snack_savory"    : {"cracker", "chip", "crisp", "popcorn", "pretzel", "nuts", "peanut",
                         "cashew", "almond", "seaweed snack", "rice cracker",
                         "แคร็กเกอร์", "ข้าวโพดอบ", "มันฝรั่ง", "ถั่ว", "สาหร่าย"},
    "sauce_condiment" : {"sauce", "ketchup", "mayo", "mayonnaise", "dressing", "salad",
                         "paste", "syrup", "vinegar", "seasoning", "marinade",
                         "oyster sauce", "soy sauce", "fish sauce", "chili sauce",
                         "sriracha", "ponzu", "teriyaki", "miso", "nam prik",
                         "ซอส", "เครื่องปรุง", "น้ำจิ้ม", "น้ำสลัด", "น้ำส้มสายชู",
                         "ซีอิ๊ว", "น้ำปลา", "น้ำพริก", "เต้าเจี้ยว"},
    "drink"           : {"juice", "soda", "cola", "beverage", "drink", "tea", "coffee",
                         "water", "energy", "isotonic", "smoothie", "kombucha",
                         "latte", "espresso", "americano", "cappuccino",
                         "น้ำ", "เครื่องดื่ม", "ชา", "กาแฟ", "น้ำผลไม้", "น้ำแร่"},
    "produce_fruit"   : {"banana", "mango", "orange", "apple", "grape", "fruit",
                         "watermelon", "pineapple", "papaya", "coconut", "durian",
                         "lychee", "longan", "guava", "dragon fruit", "passion fruit",
                         "ผลไม้", "กล้วย", "มะม่วง", "ส้ม", "แอปเปิ้ล", "องุ่น",
                         "สับปะรด", "ลิ้นจี่", "ลำไย", "ฝรั่ง", "มังคุด"},
    "produce_veg"     : {"eggplant", "vegetable", "broccoli", "cabbage", "spinach",
                         "carrot", "onion", "garlic", "tomato", "cucumber", "lettuce",
                         "mushroom", "corn", "bean", "pea", "bamboo", "shallot",
                         "ผัก", "มะเขือ", "กระหล่ำ", "หัวหอม", "กระเทียม", "แครอท",
                         "เห็ด", "ข้าวโพด", "ถั่ว", "หน่อไม้", "หอมแดง"},
    "frozen_processed": {"nugget", "pop", "gyoza", "dumpling", "dim sum", "spring roll",
                         "tempura", "katsu", "meatball", "frankfurter", "shumai",
                         "wonton", "croquette", "fishball", "fishcake",
                         "นักเก็ต", "เกี๊ยว", "ลูกชิ้น", "ปอเปี๊ยะ", "ลูกชิ้นปลา"},
    "sugar_sweet"     : {"sugar", "brown sugar", "palm sugar", "honey", "syrup", "molasses",
                         "น้ำตาล", "น้ำตาลทราย", "น้ำตาลมะพร้าว", "น้ำผึ้ง"},
    "spice_herb"      : {"pepper", "chili", "cumin", "coriander", "turmeric", "cinnamon",
                         "cardamom", "bay leaf", "basil", "oregano", "thyme", "paprika",
                         "msg", "salt", "curry powder",
                         "พริก", "พริกไทย", "ขมิ้น", "อบเชย", "ผงกะหรี่",
                         "ผงชูรส", "เกลือ", "ผักชี"},
}

TYPE_CONFLICT_PAIRS = {
    # cross-protein conflicts
    frozenset(("meat_beef",    "meat_pork")),
    frozenset(("meat_beef",    "meat_chicken")),
    frozenset(("meat_beef",    "meat_duck")),
    frozenset(("meat_beef",    "seafood")),
    frozenset(("meat_pork",    "meat_chicken")),
    frozenset(("meat_pork",    "meat_duck")),
    frozenset(("meat_pork",    "seafood")),
    frozenset(("meat_chicken", "meat_duck")),
    frozenset(("meat_chicken", "seafood")),
    frozenset(("meat_duck",    "seafood")),
    # dairy sub-type conflicts
    frozenset(("dairy_butter", "dairy_cheese")),
    frozenset(("dairy_butter", "dairy_milk")),
    frozenset(("dairy_cheese", "dairy_milk")),
    frozenset(("dairy_cream",  "dairy_butter")),
    # snack conflicts
    frozenset(("snack_sweet",  "snack_savory")),
    frozenset(("snack_sweet",  "sauce_condiment")),
    frozenset(("snack_savory", "sauce_condiment")),
    # drink vs food conflicts
    frozenset(("drink", "sauce_condiment")),
    frozenset(("drink", "meat_beef")),
    frozenset(("drink", "meat_pork")),
    frozenset(("drink", "meat_chicken")),
    frozenset(("drink", "meat_duck")),
    frozenset(("drink", "seafood")),
    frozenset(("drink", "snack_sweet")),
    frozenset(("drink", "snack_savory")),
    frozenset(("drink", "dairy_cheese")),
    frozenset(("drink", "dairy_butter")),
    # produce conflicts
    frozenset(("produce_fruit", "produce_veg")),
    frozenset(("produce_fruit", "meat_beef")),
    frozenset(("produce_fruit", "meat_pork")),
    frozenset(("produce_fruit", "meat_chicken")),
    frozenset(("produce_fruit", "meat_duck")),
    frozenset(("produce_fruit", "seafood")),
    frozenset(("produce_veg",   "snack_sweet")),
    frozenset(("produce_veg",   "dairy_cheese")),
    # frozen processed vs raw meat (nugget/pop ≠ raw breast/thigh)
    frozenset(("frozen_processed", "meat_beef")),
    frozenset(("frozen_processed", "meat_duck")),
    frozenset(("frozen_processed", "seafood")),
    # lamb vs other proteins
    frozenset(("meat_lamb",    "meat_beef")),
    frozenset(("meat_lamb",    "meat_pork")),
    frozenset(("meat_lamb",    "meat_chicken")),
    frozenset(("meat_lamb",    "meat_duck")),
    frozenset(("meat_lamb",    "seafood")),
    # grain conflicts
    frozenset(("grain_rice",   "grain_flour")),
    frozenset(("grain_rice",   "grain_noodle")),
    frozenset(("grain_flour",  "grain_noodle")),
    frozenset(("grain_rice",   "snack_sweet")),
    frozenset(("grain_flour",  "snack_savory")),
    # oil vs dairy
    frozenset(("oil_cooking",  "dairy_butter")),
    frozenset(("oil_cooking",  "dairy_milk")),
    frozenset(("oil_cooking",  "dairy_cream")),
    frozenset(("oil_cooking",  "drink")),
    # sugar vs savory
    frozenset(("sugar_sweet",  "sauce_condiment")),
    frozenset(("sugar_sweet",  "spice_herb")),
    frozenset(("sugar_sweet",  "meat_beef")),
    frozenset(("sugar_sweet",  "meat_pork")),
    frozenset(("sugar_sweet",  "meat_chicken")),
    frozenset(("sugar_sweet",  "seafood")),
    # spice vs sweet
    frozenset(("spice_herb",   "snack_sweet")),
    frozenset(("spice_herb",   "dairy_milk")),
    frozenset(("spice_herb",   "drink")),
}

# Filling/stuffing terms for processed foods (gyoza, dumpling, bao, spring roll etc.)
# When both products are processed foods but have different declared fillings → conflict.
FILLING_TERM_PATTERNS = {
    "filling_pork"    : [r"\bpork\b", r"หมู"],
    "filling_chicken" : [r"\bchicken\b", r"ไก่"],
    "filling_beef"    : [r"\bbeef\b", r"เนื้อวัว", r"เนื้อ(?=เกี๊ยว|บาว|ซาลาเปา)"],
    "filling_shrimp"  : [r"\bshrimp\b", r"\bprawn\b", r"กุ้ง"],
    "filling_veg"     : [r"\bvegetable\b", r"\bveg\b", r"\bveggies?\b", r"ผัก"],
    "filling_cheese"  : [r"\bcheese\b", r"ชีส"],
    "filling_tuna"    : [r"\btuna\b", r"ทูน่า"],
    "filling_tofu"    : [r"\btofu\b", r"เต้าหู้"],
    "filling_custard" : [r"\bcustard\b", r"คัสตาร์ด", r"สังขยา"],
}

FILLING_CONFLICT_PAIRS = {
    frozenset(("filling_pork",    "filling_chicken")),
    frozenset(("filling_pork",    "filling_beef")),
    frozenset(("filling_pork",    "filling_shrimp")),
    frozenset(("filling_pork",    "filling_veg")),
    frozenset(("filling_pork",    "filling_tuna")),
    frozenset(("filling_pork",    "filling_cheese")),
    frozenset(("filling_chicken", "filling_beef")),
    frozenset(("filling_chicken", "filling_shrimp")),
    frozenset(("filling_chicken", "filling_veg")),
    frozenset(("filling_chicken", "filling_tuna")),
    frozenset(("filling_shrimp",  "filling_beef")),
    frozenset(("filling_shrimp",  "filling_veg")),
    frozenset(("filling_tuna",    "filling_veg")),
    frozenset(("filling_cheese",  "filling_shrimp")),
    frozenset(("filling_custard", "filling_pork")),
    frozenset(("filling_custard", "filling_chicken")),
    frozenset(("filling_custard", "filling_shrimp")),
}

# Keywords that indicate a product is a filled/stuffed processed food
_FILLED_FOOD_PATTERNS = [
    r"\bgyoza\b", r"\bdumpling\b", r"\bdim.?sum\b", r"\bbao\b", r"\bshumai\b",
    r"\bspring.?roll\b", r"\bwonton\b", r"\bpie\b", r"\bpastry\b", r"\bdoughnut\b",
    r"\bdonut\b", r"\bbun\b", r"\bravioli\b", r"\bempanada\b",
    r"เกี๊ยว", r"ซาลาเปา", r"ปอเปี๊ยะ", r"โดนัท",
]

PROTEIN_GROUPS = {"meat_beef", "meat_pork", "meat_chicken", "meat_duck", "seafood"}
MIX_HINT_TOKENS = {
    "mix", "mixed", "combo", "assorted", "variety", "plus", "with", "and", "w", "x",
    # Thai mixed-product keywords
    "ผสม", "รวม", "หลาย", "และ",
}

ANATOMY_TERM_PATTERNS = {
    "feet"      : [r"\bfeet\b", r"\bfoot\b", r"\bpaw\b", r"ตีน", r"เท้า"],
    "neck"      : [r"\bneck\b", r"คอ(?:ไก่|หมู|เป็ด|วัว)?"],
    "skin"      : [r"\bskin\b", r"หนัง(?:ไก่|หมู|เป็ด)?"],
    "liver"     : [r"\bliver\b", r"ตับ(?:ไก่|หมู|เป็ด|วัว)?"],
    "wing"      : [r"\bwings?\b", r"ปีก(?:ไก่|เป็ด)?", r"ปีกกลาง"],
    "breast"    : [r"\bbreast\b", r"\bchest\b", r"อก(?:ไก่|เป็ด)?", r"หน้าอก"],
    "thigh"     : [r"\bthigh\b", r"สะโพก(?:ไก่|เป็ด)?"],
    "drumstick" : [r"\bdrumstick\b", r"น่อง(?:ไก่|เป็ด)?", r"น่องติดสะโพก"],
    "heart"     : [r"\bheart\b", r"หัวใจ"],
    "kidney"    : [r"\bkidney\b", r"ไต"],
    "tongue"    : [r"\btongue\b", r"ลิ้น(?:วัว|หมู)?"],
    "fat"       : [r"\bfat\b", r"\blard\b", r"\bbackfat\b", r"ไขมัน", r"มัน(?:วัว|หมู|เป็ด|ไก่)"],
    "head"      : [r"\bhead\b", r"หัว(?:ไก่|หมู|เป็ด|วัว)?"],
    "tail"      : [r"\btail\b", r"หาง(?:หมู|วัว)?"],
    "gizzard"   : [r"\bgizzard\b", r"กึ๋น"],
    "tripe"     : [r"\btripe\b", r"\bstomach\b", r"ผ้าขี้ริ้ว", r"กระเพาะ"],
    "intestine" : [r"\bintestine\b", r"\bgut\b", r"\bbowel\b", r"ไส้(?:หมู|วัว|ไก่)?"],
    "loin"      : [r"\bloin\b", r"\bsirloin\b", r"\btenderloin\b", r"\bstriploin\b",
                   r"สันใน", r"สันนอก", r"สันหลัง"],
    "belly"     : [r"\bbelly\b", r"\bspare.?rib\b", r"สามชั้น", r"ซี่โครง", r"หมูสามชั้น"],
    "shoulder"  : [r"\bshoulder\b", r"\bbutt\b", r"ไหล่(?:หมู|วัว)?", r"สะบัก"],
    "rack"      : [r"\brack\b", r"\brib\s*eye\b", r"\brib\b", r"ซี่โครง", r"ริบอาย"],
    "minced"    : [r"\bminced?\b", r"\bground\b", r"\bchop(?:ped)?\b", r"บด", r"สับ", r"เนื้อบด"],
    "slice"     : [r"\bslic(?:e|ed)\b", r"\bsliced\b", r"สไลด์", r"หั่นบาง", r"แล่", r"หั่นชิ้น"],
    "whole"     : [r"\bwhole\b", r"\bfull\b", r"\bentire\b", r"ทั้งตัว", r"ตัวละ"],
    "fillet"    : [r"\bfillet\b", r"\bfilet\b", r"ฟิลเลต์", r"เนื้อล้วน"],
    "bone_in"   : [r"\bbone.?in\b", r"\bwith.?bone\b", r"(?<!ไม่)ติดกระดูก"],
    "boneless"  : [r"\bboneless\b", r"\bde.?boned\b", r"ไม่ติดกระดูก", r"เนื้อไม่มีกระดูก"],
    "shank"     : [r"\bshank\b", r"\bknuckle\b", r"ขา(?:หมู|วัว|เป็ด)?", r"สแกงค์", r"ขาหมู"],
    "cheek"     : [r"\bcheek\b", r"แก้ม(?:หมู|วัว)?"],
    "ear"       : [r"\bear\b", r"หู(?:หมู|วัว)?"],
}

ANATOMY_CONFLICT_PAIRS = {
    # feet / extremity vs internal organs
    frozenset(("feet",      "neck")),
    frozenset(("feet",      "fat")),
    frozenset(("feet",      "liver")),
    frozenset(("feet",      "gizzard")),
    frozenset(("feet",      "heart")),
    frozenset(("feet",      "breast")),
    frozenset(("feet",      "thigh")),
    frozenset(("feet",      "loin")),
    frozenset(("feet",      "fillet")),
    # skin vs organ
    frozenset(("skin",      "liver")),
    frozenset(("skin",      "tongue")),
    frozenset(("skin",      "gizzard")),
    frozenset(("skin",      "heart")),
    frozenset(("skin",      "loin")),
    frozenset(("skin",      "fillet")),
    # wing vs other major cuts
    frozenset(("wing",      "breast")),
    frozenset(("wing",      "thigh")),
    frozenset(("wing",      "drumstick")),
    frozenset(("wing",      "loin")),
    frozenset(("wing",      "belly")),
    frozenset(("wing",      "fillet")),
    # breast vs leg cuts
    frozenset(("breast",    "thigh")),
    frozenset(("breast",    "drumstick")),
    frozenset(("breast",    "neck")),
    frozenset(("breast",    "feet")),
    frozenset(("breast",    "gizzard")),
    frozenset(("breast",    "liver")),
    # drumstick vs upper leg/internal
    frozenset(("drumstick", "thigh")),
    frozenset(("drumstick", "liver")),
    frozenset(("drumstick", "gizzard")),
    frozenset(("drumstick", "loin")),
    # internal organ conflicts
    frozenset(("gizzard",   "liver")),
    frozenset(("gizzard",   "heart")),
    frozenset(("gizzard",   "tongue")),
    frozenset(("tongue",    "liver")),
    frozenset(("tongue",    "fat")),
    frozenset(("tongue",    "heart")),
    frozenset(("kidney",    "liver")),
    frozenset(("kidney",    "heart")),
    frozenset(("kidney",    "gizzard")),
    # loin/belly/shank cuts vs others
    frozenset(("loin",      "belly")),
    frozenset(("loin",      "shank")),
    frozenset(("loin",      "neck")),
    frozenset(("belly",     "loin")),
    frozenset(("belly",     "shank")),
    frozenset(("belly",     "neck")),
    frozenset(("shank",     "loin")),
    frozenset(("shank",     "breast")),
    frozenset(("shank",     "fillet")),
    # texture/form conflicts
    frozenset(("minced",    "whole")),
    frozenset(("minced",    "slice")),
    frozenset(("minced",    "bone_in")),
    frozenset(("minced",    "breast")),
    frozenset(("minced",    "thigh")),
    frozenset(("minced",    "wing")),
    frozenset(("slice",     "whole")),
    frozenset(("slice",     "breast")),
    frozenset(("slice",     "thigh")),
    frozenset(("slice",     "fillet")),
    frozenset(("bone_in",   "boneless")),
    frozenset(("fillet",    "bone_in")),
    frozenset(("fillet",    "minced")),
    frozenset(("whole",     "fillet")),
    frozenset(("whole",     "breast")),
    frozenset(("whole",     "thigh")),
    # new cuts
    frozenset(("shoulder",  "loin")),
    frozenset(("shoulder",  "belly")),
    frozenset(("shoulder",  "shank")),
    frozenset(("rack",      "belly")),
    frozenset(("rack",      "shank")),
    frozenset(("rack",      "shoulder")),
    frozenset(("tripe",     "liver")),
    frozenset(("tripe",     "heart")),
    frozenset(("tripe",     "loin")),
    frozenset(("tripe",     "breast")),
    frozenset(("intestine", "liver")),
    frozenset(("intestine", "loin")),
    frozenset(("intestine", "breast")),
    frozenset(("cheek",     "loin")),
    frozenset(("cheek",     "belly")),
    frozenset(("ear",       "loin")),
    frozenset(("ear",       "belly")),
    frozenset(("ear",       "breast")),
}

FLAVOR_TERM_PATTERNS = {
    "orange"        : [r"\borange\b", r"ส้ม(?!สายชู)"],
    "guava"         : [r"\bguava\b", r"ฝรั่ง"],
    "lemon"         : [r"\blemon\b", r"เลมอน"],
    "lime"          : [r"\blime\b", r"มะนาว"],
    "grape"         : [r"\bgrape\b", r"องุ่น"],
    "apple"         : [r"\bapple\b", r"แอปเปิ้ล"],
    "mango"         : [r"\bmango\b", r"มะม่วง"],
    "lychee"        : [r"\blychee\b", r"ลิ้นจี่"],
    "longan"        : [r"\blongan\b", r"ลำไย"],
    "passionfruit"  : [r"\bpassion\s*fruit\b", r"\bpassionfruit\b", r"เสาวรส"],
    "watermelon"    : [r"\bwatermelon\b", r"แตงโม"],
    "pineapple"     : [r"\bpineapple\b", r"สับปะรด"],
    "banana"        : [r"\bbanana\b", r"กล้วย"],
    "berry"         : [r"\bberry\b", r"เบอร์รี่"],
    "strawberry"    : [r"\bstrawberry\b", r"สตรอว์เบอร์"],
    "blueberry"     : [r"\bblueberry\b", r"บลูเบอร์รี่"],
    "peach"         : [r"\bpeach\b", r"พีช"],
    "coconut"       : [r"\bcoconut\b", r"มะพร้าว"],
    "jasmine"       : [r"\bjasmine\b", r"มะลิ"],
    "matcha"        : [r"\bmatcha\b", r"\bgreen\s*tea\b", r"มัทฉะ", r"ชาเขียว"],
    "honey"         : [r"\bhoney\b", r"น้ำผึ้ง"],
    "caramel"       : [r"\bcaramel\b", r"คาราเมล"],
    "vanilla"       : [r"\bvanilla\b", r"วานิลลา", r"วนิลา"],
    "taro"          : [r"\btaro\b", r"เผือก"],
    "sesame"        : [r"\bsesame\b", r"งา"],
    "peanut_flavor" : [r"\bpeanut\b", r"ถั่วลิสง"],
    "spicy"         : [r"\bspicy\b", r"\bhot\b", r"\bchili\b", r"เผ็ด", r"รสเผ็ด"],
    "original"      : [r"\boriginal\b", r"\bclassic\b", r"\bplain\b", r"รสดั้งเดิม", r"สูตรดั้งเดิม"],
    "cheese_flavor" : [r"\bcheesy\b", r"\bcheese\s+flavor\b", r"รสชีส"],
    "chocolate_dark" : [r"\bdark\b", r"ดาร์ค"],
    "chocolate_white": [r"\bwhite\b", r"ไวท์", r"ขาว"],
    # Chili variety — different chili species must not cross-match
    "chili_jinda"    : [r"\bjinda\b", r"พริกจินดา"],
    "chili_goat"     : [r"\bgoat\s+pepper\b", r"\bgoat\s+chili\b", r"พริกชี้ฟ้า"],
    "chili_kee_noo"  : [r"\bbird.?eye\b", r"พริกขี้หนู"],
    # Dried herb/spice that is NOT chili — to avoid chili ↔ galangal/bael crossmatch
    "herb_galangal"  : [r"\bgalangal\b", r"ข่า(?:อบ|แห้ง|สด)?"],
    "herb_bael"      : [r"\bbael\b", r"มะตูม"],
    # Egg form — ไข่หวาน (sweet rolled egg / tamagoyaki) vs ไข่ม้วน (rolled egg different style)
    "egg_tamagoyaki" : [r"\btamagoyaki\b", r"ไข่หวาน(?:ญี่ปุ่น)?"],
    "egg_rolled"     : [r"\brolled\s+egg\b", r"ไข่ม้วน"],
}

# ── brand alias table ────────────────────────────────────────────────────────
# Maps known CFW private-label / house brands to their Makro equivalents (and
# vice-versa).  Each entry is a frozenset of normalized brand names that are
# considered equivalent for scoring purposes.
#
# How it works: before computing brand_sim in calculate_similarity, we resolve
# each brand through this table.  If both brands map to the same canonical
# group, brand_sim is raised to 0.90 so it acts like a strong brand match and
# the brand_mismatch_penalty does NOT fire.
BRAND_ALIAS_GROUPS: list[frozenset[str]] = [
    # Meiji Thai brand normalisation
    frozenset({"meiji", "เมจิ"}),
    # Dutchie / ดัชชี่
    frozenset({"dutchie", "duchy", "ดัชชี่"}),
    # Mmilk / M Milk / เอ็มมิลค์
    frozenset({"mmilk", "m milk", "เอ็มมิลค์"}),
    # Godeng / Goden / โกเด้ง  (Makro spells it "Goden")
    frozenset({"godeng", "goden", "โกเด้ง"}),
    # Surapon / Surapon Foods / สุรพลฟู้ดส์
    frozenset({"surapon foods", "surapon", "สุรพลฟู้ดส์"}),
    # Kaoloon / Kowloon / เกาลูน  (Makro spells it "Kowloon")
    frozenset({"kaoloon", "kowloon", "เกาลูน"}),
    # Sambua / Sam Bua / สามบัว  (Makro spells it "Sam Bua")
    frozenset({"sambua", "sam bua", "สามบัว"}),
    # Little Chef / Little C / ลิตเติลเชฟ  (CFW truncates to "LITTLE C")
    # Note: already in list below — kept here so the short form maps too
    frozenset({"little c", "little chef", "ลิตเติลเชฟ", "ลิตเติ้ลเชฟ"}),
    # Momiji / โมมิจิ
    frozenset({"momiji", "โมมิจิ"}),
    # Richesse / ริชเชส
    frozenset({"richesse", "ริชเชส"}),
    # Yolida / โยลิดา
    frozenset({"yolida", "โยลิดา"}),
    # Tofuoishi / โตฟู โออิชิ
    frozenset({"tofuoishi", "tofu oishi", "โตฟู โออิชิ", "โตฟูโออิชิ"}),
    # Chaosua / เจ้าสัว
    frozenset({"chaosua", "เจ้าสัว"}),
    # Donmuang / ดอนเมือง
    frozenset({"donmuang", "ดอนเมือง"}),
    # Fongfong / ฟองฟอง
    frozenset({"fongfong", "ฟองฟอง"}),
    # TSS / หมูสองตัว
    frozenset({"tss", "หมูสองตัว"}),
    # Bingo / บิงโก
    frozenset({"bingo", "บิงโก"}),
    # Banpai / บ้านไผ่
    frozenset({"banpai", "บ้านไผ่"}),
    # Lekkorat / เล็กโคราช
    frozenset({"lekkorat", "เล็กโคราช"}),
    # Along / อาหลง
    frozenset({"along", "อาหลง"}),
    # King Marine Foods / คิงมารีนฟู้ดส์
    frozenset({"king marine foods", "king marine", "คิงมารีนฟู้ดส์"}),
    # Umino / อูมิโนะ
    frozenset({"umino", "อูมิโนะ"}),
    # BMP
    frozenset({"bmp", "บีเอ็มพี"}),
    # Daraya / ดารายะ
    frozenset({"daraya", "ดารายะ"}),
    # Nakara / นาการะ
    frozenset({"nakara", "นาการะ"}),
    # Torii / โทริอิ
    frozenset({"torii", "โทริอิ"}),
    # Kai Pan Sook / ไก่ปันสุข
    frozenset({"kai pan sook", "ไก่ปันสุข"}),
    # Duckking / ดั๊กคิง
    frozenset({"duckking", "ดั๊กคิง"}),
    # Nangpayabaan / นางพยาบาล
    frozenset({"nangpayabaan", "นางพยาบาล"}),
    # Master Martini / มาสเตอร์มาร์ตินี
    frozenset({"master martini", "มาสเตอร์มาร์ตินี", "มาสเตอร์ มาร์ตินี่"}),
    # Tasty Life / เทสตี้ไลฟ์
    frozenset({"tasty life", "เทสตี้ไลฟ์"}),
    # PFP / พีเอฟพี
    frozenset({"pfp", "พีเอฟพี"}),
    # Nobito / โนบิโตะ
    frozenset({"nobito", "โนบิโตะ"}),
    # Mahachai / มหาชัย
    frozenset({"mahachai", "มหาชัย"}),
    # Jongga / จองกา
    frozenset({"jongga", "จองกา", "จงกา"}),
    # Blue Band / บลูแบนด์
    frozenset({"blue band", "blueband", "บลูแบนด์"}),
    # Tyson / ไทสัน
    frozenset({"tyson", "ไทสัน"}),
    # Coca / โคคา
    frozenset({"coca", "โคคา"}),
    # King Food 2 U / คิงฟูดทูยู
    frozenset({"king food 2 u", "king food to you", "คิงฟูดทูยู"}),
    # FB / เอฟบี
    frozenset({"fb", "เอฟบี"}),
    # Anchor / แองเคอร์
    frozenset({"anchor", "แองเคอร์"}),
]

# Pre-build lookup: normalized brand name → group index
_BRAND_ALIAS_MAP: dict[str, int] = {}
for _gi, _group in enumerate(BRAND_ALIAS_GROUPS):
    for _alias in _group:
        _BRAND_ALIAS_MAP[_alias] = _gi


def resolve_brand_alias(brand_norm: str) -> int | None:
    """Return group index if this brand is in BRAND_ALIAS_GROUPS, else None."""
    return _BRAND_ALIAS_MAP.get(brand_norm)


# ── precomputed cache ─────────────────────────────────────────────────────────
# Each product dict gets a "_c" key holding all expensive derived values so they
# are computed once at load time and never repeated during scoring.

def precompute(product: dict) -> dict:
    """Compute and attach all derived fields to product["_c"]. Returns the product."""
    name_text  = normalize_text(f"{product.get('name', '')} {product.get('name_th', '')}")
    full_text  = normalize_text(
        f"{product.get('name', '')} {product.get('name_th', '')} {product.get('category', '')}"
    )
    name_toks  = set(name_text.split())
    name_nums  = set(re.findall(r"\d+\.?\d*", name_text))
    brand_norm = normalize_text(product.get("brand", ""))
    brand_toks = set(brand_norm.split())

    # Type groups
    full_toks = set(full_text.split())
    type_groups: set[str] = set()
    for group, keywords in TYPE_TOKENS.items():
        if full_toks & keywords:
            type_groups.add(group)
    if "seafood" in type_groups and ("sauce" in full_toks or "ซอส" in full_toks):
        if "fish" in full_toks or "oyster" in full_toks or "ปลา" in full_toks or "หอย" in full_toks:
            type_groups.discard("seafood")
    if "produce_fruit" in type_groups and (
        "milk" in full_toks or "cream" in full_toks or "นม" in full_toks or "กะทิ" in full_toks
    ):
        type_groups.discard("produce_fruit")
    if "produce_fruit" in type_groups and "drink" in type_groups:
        type_groups.discard("produce_fruit")
    if "produce_veg" in type_groups and "sauce_condiment" in type_groups:
        type_groups.discard("produce_veg")

    # is_mixed
    protein_count = len(type_groups & PROTEIN_GROUPS)
    is_mixed = (
        protein_count >= 2
        or "ผสม" in product.get("name_th", "")
        or "ผสม" in product.get("name", "")
        or bool(name_toks & MIX_HINT_TOKENS)
    )

    # Anatomy terms
    anatomy_terms: set[str] = set()
    for term, patterns in ANATOMY_TERM_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, full_text):
                anatomy_terms.add(term)
                break

    # Flavor terms
    flavor_terms: set[str] = set()
    for term, patterns in FLAVOR_TERM_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, full_text):
                flavor_terms.add(term)
                break

    # Filling terms + is_filled_food
    is_filled = any(re.search(p, full_text) for p in _FILLED_FOOD_PATTERNS)
    filling_terms: set[str] = set()
    if is_filled:
        for term, patterns in FILLING_TERM_PATTERNS.items():
            for pat in patterns:
                if re.search(pat, full_text):
                    filling_terms.add(term)
                    break

    # Volume / dimension numbers
    vol_nums  = extract_numbers(product.get("volume", ""))
    dim_nums  = extract_numbers(product.get("dimensions", ""))

    # Size extraction from name (for size_match_bonus)
    name_sizes  = []
    name_pack   = None
    for m in re.finditer(r"(\d+\.?\d*)\s*(kg|g|ml|l|pack\d+)?", name_text, re.IGNORECASE):
        val  = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit.startswith("pack"):
            name_pack = int(unit[4:]) if unit[4:].isdigit() else None
        elif val > 0:
            name_sizes.append((val, unit))
    # Also extract pack from packN tokens
    pm = re.search(r"\bpack(\d+)\b", name_text)
    if pm:
        name_pack = int(pm.group(1))

    product["_c"] = {
        "name_text"    : name_text,
        "name_toks"    : name_toks,
        "name_nums"    : name_nums,
        "full_text"    : full_text,
        "brand_norm"   : brand_norm,
        "brand_toks"   : brand_toks,
        "type_groups"  : type_groups,
        "is_mixed"     : is_mixed,
        "anatomy_terms": anatomy_terms,
        "flavor_terms" : flavor_terms,
        "is_filled"    : is_filled,
        "filling_terms": filling_terms,
        "vol_nums"     : vol_nums,
        "dim_nums"     : dim_nums,
        "name_sizes"   : name_sizes,
        "name_pack"    : name_pack,
    }
    return product

# ── text helpers ──────────────────────────────────────────────────────────────

def normalize_text(text):
    if not text:
        return ""

    text = str(text).lower().strip()
    text = text.replace("×", "x")

    # Remove promo/discount noise tokens that are common in CFW names.
    text = re.sub(r"\bdiscount\b", " ", text)
    text = re.sub(r"\bdis[_\-](?=\w)", " ", text)
    text = re.sub(r"\bdis\b", " ", text)
    text = re.sub(r"\bpromo(?:tion)?\b", " ", text)

    # Standardize units (EN + common Thai abbreviations/words).
    text = re.sub(r"\b(kilograms?|kgs?)\b", "kg", text)
    text = re.sub(r"\b(grams?|gms?)\b", "g", text)
    text = re.sub(r"\b(millilit(?:er|re)s?|mls?)\b", "ml", text)
    text = re.sub(r"\b(liters?|litres?|ltr|lt|l\.)\b", "l", text)
    text = re.sub(r"(กิโลกรัม|กก\.)", "kg", text)
    text = re.sub(r"(กรัม|ก\.)", "g", text)
    text = re.sub(r"(มิลลิลิตร|มล\.)", "ml", text)
    text = re.sub(r"(ลิตร|ล\.)", "l", text)

    # Normalize pack expressions to a common token: packN
    text = re.sub(r"\bx\s*(\d{1,3})\b", r" pack\1 ", text)
    text = re.sub(r"\b(\d{1,3})\s*(?:pcs?|pieces?|pack|packs?|pk|ctn|cartons?|box|boxes|ชิ้น|แพ็ค)\b", r" pack\1 ", text)

    text = re.sub(r"[^\w\s\u0E00-\u0E7F]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_numbers(text):
    """Extract meaningful numbers — strip pack multipliers like x6."""
    if not text:
        return []
    text = re.sub(r"\bx\s*\d+\b", " ", str(text), flags=re.IGNORECASE)
    return [float(n) for n in re.findall(r"\d+\.?\d*", text)]


def text_similarity(a, b):
    a, b = normalize_text(a), normalize_text(b)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def token_based_similarity(text1, text2, c1=None, c2=None):
    """
    Jaccard + weighted overlap + fuzzy unmatched tokens + number penalty.
    Pass precomputed cache dicts (c1, c2) from product["_c"] to skip normalize/tokenize.
    """
    if c1 is not None:
        t1, toks1, nums1 = c1["name_text"], c1["name_toks"], c1["name_nums"]
    else:
        t1 = normalize_text(text1)
        toks1 = set(t1.split())
        nums1 = set(re.findall(r"\d+\.?\d*", t1))

    if c2 is not None:
        t2, toks2, nums2 = c2["name_text"], c2["name_toks"], c2["name_nums"]
    else:
        t2 = normalize_text(text2)
        toks2 = set(t2.split())
        nums2 = set(re.findall(r"\d+\.?\d*", t2))

    if not t1 or not t2 or not toks1 or not toks2:
        return 0.0

    inter            = toks1 & toks2
    union            = toks1 | toks2
    jaccard          = len(inter) / len(union)
    weighted_overlap = len(inter) / min(len(toks1), len(toks2))

    number_penalty = 1.0
    if nums1 and nums2 and not (nums1 & nums2):
        # Before penalizing, check if numbers match after unit normalization.
        # e.g. "1 kg" → 1000g, "1000g" → 1000g  →  should NOT penalize.
        def _unit_nums(text):
            """Extract (value_in_base_unit) set: kg→g (*1000), l→ml (*1000), else as-is."""
            result = set()
            for m in re.finditer(r"(\d+\.?\d*)\s*(kg|g|ml|l)\b", text, re.IGNORECASE):
                v, u = float(m.group(1)), m.group(2).lower()
                if u == "kg": result.add(v * 1000)
                elif u == "l": result.add(v * 1000)
                else: result.add(v)
            return result
        base1 = _unit_nums(t1)
        base2 = _unit_nums(t2)
        if base1 and base2 and (base1 & base2):
            number_penalty = 1.0  # unit-normalized numbers match
        else:
            number_penalty = 0.5

    unmatched1    = toks1 - inter
    unmatched2    = toks2 - inter
    fuzzy_matches = 0
    for tok1 in unmatched1:
        for tok2 in unmatched2:
            ratio = (rfuzz.ratio(tok1, tok2) / 100) if USE_RAPIDFUZZ else SequenceMatcher(None, tok1, tok2).ratio()
            if ratio > 0.8:
                fuzzy_matches += 0.5
                break
    max_tok     = max(len(toks1), len(toks2))
    fuzzy_score = fuzzy_matches / max_tok if max_tok else 0.0

    return (0.4 * jaccard + 0.5 * weighted_overlap + 0.1 * fuzzy_score) * number_penalty


def detect_type_groups(product):
    c = product.get("_c")
    if c:
        return c["type_groups"]
    # fallback for products without precomputed cache
    text = normalize_text(
        f"{product.get('name', '')} {product.get('name_th', '')} {product.get('category', '')}"
    )
    toks = set(text.split())
    groups: set[str] = set()
    for group, keywords in TYPE_TOKENS.items():
        if toks & keywords:
            groups.add(group)
    if "seafood" in groups and ("sauce" in toks or "ซอส" in toks):
        if "fish" in toks or "oyster" in toks or "ปลา" in toks or "หอย" in toks:
            groups.discard("seafood")
    if "produce_fruit" in groups and ("milk" in toks or "cream" in toks or "นม" in toks or "กะทิ" in toks):
        groups.discard("produce_fruit")
    if "produce_fruit" in groups and "drink" in groups:
        groups.discard("produce_fruit")
    if "produce_veg" in groups and "sauce_condiment" in groups:
        groups.discard("produce_veg")
    return groups


def is_mixed_product(product, groups):
    c = product.get("_c")
    if c:
        return c["is_mixed"]
    text = normalize_text(
        f"{product.get('name', '')} {product.get('name_th', '')} {product.get('category', '')}"
    )
    toks = set(text.split())
    return (
        len(groups & PROTEIN_GROUPS) >= 2
        or "ผสม" in str(product.get("name_th", ""))
        or "ผสม" in str(product.get("name", ""))
        or bool(toks & MIX_HINT_TOKENS)
    )


def type_conflict_penalty(cfw_p, mkr_p):
    cfw_groups = detect_type_groups(cfw_p)
    mkr_groups = detect_type_groups(mkr_p)
    if not cfw_groups or not mkr_groups:
        return 1.0, []

    cfw_mixed = is_mixed_product(cfw_p, cfw_groups)
    mkr_mixed = is_mixed_product(mkr_p, mkr_groups)

    conflicts = []
    for cg in cfw_groups:
        for mg in mkr_groups:
            pair = frozenset((cg, mg))
            if pair in TYPE_CONFLICT_PAIRS:
                if pair.issubset(PROTEIN_GROUPS) and (cfw_mixed or mkr_mixed):
                    continue
                conflicts.append(tuple(sorted((cg, mg))))

    if not conflicts:
        return 1.0, []

    penalty = max(0.55, 1.0 - 0.25 * len(set(conflicts)))
    return penalty, sorted(set(conflicts))


def detect_anatomy_terms(product):
    c = product.get("_c")
    if c:
        return c["anatomy_terms"]
    text = normalize_text(
        f"{product.get('name', '')} {product.get('name_th', '')} {product.get('category', '')}"
    )
    terms: set[str] = set()
    for term, patterns in ANATOMY_TERM_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text):
                terms.add(term)
                break
    return terms


_FORM_TERMS = {"minced", "slice", "whole", "fillet", "bone_in", "boneless"}

def anatomy_conflict_penalty(cfw_p, mkr_p):
    cfw_terms = detect_anatomy_terms(cfw_p)
    mkr_terms = detect_anatomy_terms(mkr_p)
    if not cfw_terms or not mkr_terms:
        return 1.0, []

    # Shared terms on both sides → no conflict for those terms.
    shared = cfw_terms & mkr_terms
    cfw_only = cfw_terms - shared
    mkr_only = mkr_terms - shared

    if not cfw_only or not mkr_only:
        return 1.0, []

    hard_conflicts = []
    soft_conflicts = []
    for ct in cfw_only:
        for mt in mkr_only:
            pair = frozenset((ct, mt))
            if pair in ANATOMY_CONFLICT_PAIRS:
                # form-term conflicts (bone_in/boneless/slice/minced/whole/fillet)
                # are softer than anatomical part conflicts
                if ct in _FORM_TERMS or mt in _FORM_TERMS:
                    soft_conflicts.append(tuple(sorted((ct, mt))))
                else:
                    hard_conflicts.append(tuple(sorted((ct, mt))))

    all_conflicts = sorted(set(hard_conflicts + soft_conflicts))
    if not all_conflicts:
        return 1.0, []

    # Hard anatomical mismatch: strong penalty (0.45–0.78).
    # Soft form mismatch only: lighter penalty (0.85).
    if hard_conflicts:
        penalty = min(0.78, max(0.45, 1.0 - 0.30 * len(set(hard_conflicts))))
    else:
        penalty = max(0.82, 1.0 - 0.06 * len(set(soft_conflicts)))

    return penalty, all_conflicts


def detect_flavor_terms(product):
    c = product.get("_c")
    if c:
        return c["flavor_terms"]
    text = normalize_text(
        f"{product.get('name', '')} {product.get('name_th', '')} {product.get('category', '')}"
    )
    terms: set[str] = set()
    for term, patterns in FLAVOR_TERM_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text):
                terms.add(term)
                break
    return terms


def flavor_conflict_penalty(cfw_p, mkr_p):
    cfw_flavors = detect_flavor_terms(cfw_p)
    mkr_flavors = detect_flavor_terms(mkr_p)
    if not cfw_flavors or not mkr_flavors:
        return 1.0, []

    # Allow "dark" and "white" to conflict only in chocolate/couverture contexts.
    cfw_c = cfw_p.get("_c")
    mkr_c = mkr_p.get("_c")
    cfw_text = cfw_c["name_text"] if cfw_c else normalize_text(f"{cfw_p.get('name', '')} {cfw_p.get('name_th', '')}")
    mkr_text = mkr_c["name_text"] if mkr_c else normalize_text(f"{mkr_p.get('name', '')} {mkr_p.get('name_th', '')}")
    choc_context = any(t in cfw_text or t in mkr_text for t in ("chocolate", "คูเวอร์", "couver", "cocoa"))

    # If any shared canonical flavor exists, no conflict.
    if cfw_flavors & mkr_flavors:
        return 1.0, []

    # Flavor pairs that are too similar to penalize each other.
    FLAVOR_SIBLINGS = {
        frozenset(("lemon",    "lime")),         # citrus siblings
        frozenset(("berry",    "strawberry")),   # berry family
        frozenset(("matcha",   "jasmine")),      # green tea variants
        frozenset(("honey",    "lemon")),        # honey-lemon common combo
        frozenset(("honey",    "lime")),
        frozenset(("honey",    "matcha")),
        frozenset(("coconut",  "matcha")),       # common latte combos
        frozenset(("coconut",  "honey")),
    }
    # Hard conflict pairs: these must never cross-match (penalty ×0.55)
    FLAVOR_HARD_CONFLICTS = {
        frozenset(("chili_jinda",  "chili_goat")),    # พริกจินดา ≠ พริกชี้ฟ้า
        frozenset(("chili_jinda",  "chili_kee_noo")), # พริกจินดา ≠ พริกขี้หนู
        frozenset(("chili_goat",   "chili_kee_noo")), # พริกชี้ฟ้า ≠ พริกขี้หนู
        frozenset(("chili_jinda",  "herb_galangal")), # พริกจินดา ≠ ข่า
        frozenset(("chili_jinda",  "herb_bael")),     # พริกจินดา ≠ มะตูม
        frozenset(("chili_goat",   "herb_galangal")), # พริกชี้ฟ้า ≠ ข่า
        frozenset(("chili_goat",   "herb_bael")),     # พริกชี้ฟ้า ≠ มะตูม
        frozenset(("chili_kee_noo","herb_galangal")), # พริกขี้หนู ≠ ข่า
        frozenset(("chili_kee_noo","herb_bael")),     # พริกขี้หนู ≠ มะตูม
        frozenset(("herb_galangal","herb_bael")),     # ข่า ≠ มะตูม
        frozenset(("egg_tamagoyaki","egg_rolled")),   # ไข่หวาน ≠ ไข่ม้วน
    }

    conflicts = []
    hard_flavor_conflicts = []
    for cf in cfw_flavors:
        for mf in mkr_flavors:
            if cf == mf:
                continue
            if frozenset((cf, mf)) in FLAVOR_SIBLINGS:
                continue
            if {"chocolate_dark", "chocolate_white"} == {cf, mf} and not choc_context:
                continue
            pair = tuple(sorted((cf, mf)))
            if frozenset((cf, mf)) in FLAVOR_HARD_CONFLICTS:
                hard_flavor_conflicts.append(pair)
            else:
                conflicts.append(pair)

    all_conflicts = sorted(set(hard_flavor_conflicts + conflicts))
    if not all_conflicts:
        return 1.0, []

    if hard_flavor_conflicts:
        penalty = max(0.55, 1.0 - 0.25 * len(set(hard_flavor_conflicts)))
    else:
        penalty = max(0.65, 1.0 - 0.20 * len(set(conflicts)))
    return penalty, all_conflicts


def _is_filled_food(product):
    c = product.get("_c")
    if c:
        return c["is_filled"]
    text = normalize_text(f"{product.get('name', '')} {product.get('name_th', '')} {product.get('category', '')}")
    return any(re.search(p, text) for p in _FILLED_FOOD_PATTERNS)


def detect_filling_terms(product):
    c = product.get("_c")
    if c:
        return c["filling_terms"]
    text = normalize_text(f"{product.get('name', '')} {product.get('name_th', '')} {product.get('category', '')}")
    terms: set[str] = set()
    for term, patterns in FILLING_TERM_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text):
                terms.add(term)
                break
    return terms


def filling_conflict_penalty(cfw_p, mkr_p):
    """Only fires when both products are filled/stuffed processed foods."""
    if not _is_filled_food(cfw_p) or not _is_filled_food(mkr_p):
        return 1.0, []

    cfw_fillings = detect_filling_terms(cfw_p)
    mkr_fillings = detect_filling_terms(mkr_p)
    if not cfw_fillings or not mkr_fillings:
        return 1.0, []

    if cfw_fillings & mkr_fillings:
        return 1.0, []

    conflicts = []
    for cf in cfw_fillings:
        for mf in mkr_fillings:
            if frozenset((cf, mf)) in FILLING_CONFLICT_PAIRS:
                conflicts.append(tuple(sorted((cf, mf))))

    if not conflicts:
        return 1.0, []

    penalty = max(0.55, 1.0 - 0.25 * len(set(conflicts)))
    return penalty, sorted(set(conflicts))


# ── size match bonus ─────────────────────────────────────────────────────────

# Extracts (value, unit) pairs from normalized text for size comparison.
_SIZE_PATTERN = re.compile(
    r"(\d+\.?\d*)\s*(kg|g|ml|l|pack\d+)?", re.IGNORECASE
)
# Units that represent weight/volume (not pack counts)
_WEIGHT_UNITS = {"kg", "g", "ml", "l"}


def extract_sizes(text: str) -> list[tuple[float, str]]:
    """Return list of (value, unit) from normalized text. Pack tokens are excluded."""
    sizes = []
    for m in _SIZE_PATTERN.finditer(text):
        val = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit.startswith("pack"):
            continue  # pack counts handled separately
        if val == 0:
            continue
        sizes.append((val, unit))
    return sizes


def extract_pack_count(text: str) -> int | None:
    """Extract pack multiplier (x6, x12, pack6 etc.) from normalized text."""
    m = re.search(r"\bpack(\d+)\b", text)
    if m:
        return int(m.group(1))
    return None


def size_match_bonus(cfw_p: dict, mkr_p: dict) -> tuple[float, str]:
    """
    Returns (multiplier, reason).

    Rules:
      - If weight/volume matches (±5%):  ×1.08  (strong confirmation)
      - If weight/volume mismatches:     ×0.90  (different size variant)
      - If pack count matches:           additional ×1.04
      - If pack count mismatches >2x:    additional ×0.88 (e.g. x25 vs x50)
      - If no size info on either side:  ×1.00  (neutral)
    """
    cfw_c = cfw_p.get("_c")
    mkr_c = mkr_p.get("_c")

    if cfw_c and mkr_c:
        cfw_sizes = cfw_c["name_sizes"]
        mkr_sizes = mkr_c["name_sizes"]
        cfw_pack  = cfw_c["name_pack"]
        mkr_pack  = mkr_c["name_pack"]
    else:
        cfw_text  = normalize_text(cfw_p.get("name", ""))
        mkr_text  = normalize_text(mkr_p.get("name", ""))
        cfw_sizes = extract_sizes(cfw_text)
        mkr_sizes = extract_sizes(mkr_text)
        cfw_pack  = extract_pack_count(cfw_text)
        mkr_pack  = extract_pack_count(mkr_text)

    multiplier = 1.0
    reasons = []

    # Weight/volume comparison — find the primary size (largest weight value)
    cfw_weights = [(v, u) for v, u in cfw_sizes if u in _WEIGHT_UNITS]
    mkr_weights = [(v, u) for v, u in mkr_sizes if u in _WEIGHT_UNITS]

    if cfw_weights and mkr_weights:
        # Normalize to grams/ml for comparison
        def to_base(v, u):
            if u == "kg": return v * 1000, "g"
            if u == "l":  return v * 1000, "ml"
            return v, u or "g"

        cfw_base = [to_base(v, u) for v, u in cfw_weights]
        mkr_base = [to_base(v, u) for v, u in mkr_weights]

        # Check if any weight pair matches within ±5%
        matched_weight = False
        for cv, cu in cfw_base:
            for mv, mu in mkr_base:
                if cu != mu:
                    continue
                if cv > 0 and abs(cv - mv) / max(cv, mv) <= 0.05:
                    matched_weight = True
                    break

        if matched_weight:
            multiplier *= 1.08
            reasons.append("weight_match")
        else:
            multiplier *= 0.90
            reasons.append("weight_mismatch")

    # Pack count comparison
    if cfw_pack and mkr_pack:
        if cfw_pack == mkr_pack:
            multiplier *= 1.04
            reasons.append(f"pack_match(x{cfw_pack})")
        else:
            ratio = max(cfw_pack, mkr_pack) / min(cfw_pack, mkr_pack)
            if ratio >= 2.0:
                multiplier *= 0.88
                reasons.append(f"pack_mismatch(x{cfw_pack}vsx{mkr_pack})")
            # small diff (e.g. x24 vs x25) → neutral

    return multiplier, ",".join(reasons) if reasons else "no_size"


def compare_numbers(nums1, nums2):
    """Compare two number lists with ±5% tolerance."""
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

# ── field normalizers ─────────────────────────────────────────────────────────

def cfw_to_product(p):
    dim_raw = (
        f"{p.get('ความยาว สินค้า(ซม.)', '')} "
        f"{p.get('ความกว้าง สินค้า(ซม.)', '')} "
        f"{p.get('ส่วนสูง สินค้า(ซม.)', '')}".strip()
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
        "volume"       : str(p.get("น้ำหนัก สินค้า(กก.)", "") or ""),
        "dimensions"   : dim_raw,
        "color"        : p.get("Color Name", "") or "",
    }


def makro_to_product(p):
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
    }

# ── similarity scoring ────────────────────────────────────────────────────────

def brand_mismatch_penalty(cfw_p, mkr_p, brand_sim):
    """
    Apply a soft penalty when both products have a known brand but share
    no brand tokens at all. Rationale: high name similarity across different
    brands usually means a category match, not a product match.

    Penalty tiers (only fires when brand_sim < 0.15):
      name_score >= 0.40 (strong name hit despite brand mismatch): ×0.82
      name_score >= 0.25 (moderate name hit):                       ×0.88
      otherwise (weak name, different brand):                        ×0.92
    """
    cfw_c = cfw_p.get("_c")
    mkr_c = mkr_p.get("_c")
    cfw_brand = cfw_c["brand_norm"] if cfw_c else normalize_text(cfw_p.get("brand", ""))
    mkr_brand = mkr_c["brand_norm"] if mkr_c else normalize_text(mkr_p.get("brand", ""))
    if not cfw_brand or not mkr_brand:
        return 1.0, False

    if brand_sim >= 0.40:
        return 1.0, False

    # Brand alias: if both brands are in the same alias group, they're equivalent
    _cfw_ai = resolve_brand_alias(cfw_brand)
    _mkr_ai = resolve_brand_alias(mkr_brand)
    if _cfw_ai is not None and _mkr_ai is not None and _cfw_ai == _mkr_ai:
        return 1.0, False

    cfw_name_n = cfw_c["name_text"] if cfw_c else normalize_text(cfw_p.get("name", ""))
    mkr_name_n = mkr_c["full_text"] if mkr_c else normalize_text(mkr_p.get("name", "") + " " + mkr_p.get("name_th", ""))
    if cfw_brand in mkr_name_n or mkr_brand in cfw_name_n:
        return 1.0, False
    # Cross-script: check if Makro's Thai brand appears in CFW's Thai name (or vice versa)
    cfw_th = normalize_text(cfw_p.get("name_th", ""))
    mkr_th = normalize_text(mkr_p.get("name_th", ""))
    if mkr_brand and (mkr_brand in cfw_th or mkr_brand in cfw_name_n):
        return 1.0, False
    if cfw_brand and (cfw_brand in mkr_th or cfw_brand in mkr_name_n):
        return 1.0, False
    # Fuzzy cross-script: partial match of Makro brand in CFW Thai name
    if mkr_brand and cfw_th:
        _ratio = (rfuzz.partial_ratio(mkr_brand, cfw_th) / 100) if USE_RAPIDFUZZ else SequenceMatcher(None, mkr_brand, cfw_th).ratio()
        if _ratio >= 0.75:
            return 1.0, False

    cfw_brand_toks = cfw_c["brand_toks"] if cfw_c else set(cfw_brand.split())
    mkr_brand_toks = mkr_c["brand_toks"] if mkr_c else set(mkr_brand.split())
    if cfw_brand_toks & mkr_brand_toks:
        return 1.0, False

    name_score_raw = token_based_similarity(cfw_p["name"], mkr_p["name"], cfw_c, mkr_c)
    if name_score_raw >= 0.40:
        return 0.82, True
    if name_score_raw >= 0.25:
        return 0.88, True
    return 0.92, True


def calculate_similarity(cfw_p, mkr_p):
    """6-dimension weighted score. Returns (total, breakdown_dict)."""
    cfw_c = cfw_p.get("_c")
    mkr_c = mkr_p.get("_c")
    scores = {}

    scores["name"] = token_based_similarity(cfw_p["name"], mkr_p["name"], cfw_c, mkr_c) * WEIGHTS["name"]

    brand_sim = text_similarity(cfw_p["brand"], mkr_p["brand"])
    if cfw_p["brand"] and cfw_p["brand"].lower() in mkr_p["name"].lower():
        brand_sim = max(brand_sim, 0.6)
    # Brand alias check: known equivalent brands (e.g. "A CHOICE" == "ARO/เอโร่")
    cfw_brand_n   = normalize_text(cfw_p.get("brand", ""))
    mkr_brand_n   = normalize_text(mkr_p.get("brand", ""))
    _cfw_alias = resolve_brand_alias(cfw_brand_n)
    _mkr_alias = resolve_brand_alias(mkr_brand_n)
    if _cfw_alias is not None and _mkr_alias is not None and _cfw_alias == _mkr_alias:
        brand_sim = max(brand_sim, 0.90)
    # Cross-script brand check: brand in Thai name (e.g. "LITTLE CHEF" brand vs
    # "ลิตเติลเชฟ" appearing in CFW Thai name or Makro Thai name)
    cfw_name_th_n = normalize_text(cfw_p.get("name_th", ""))
    mkr_name_th_n = normalize_text(mkr_p.get("name_th", ""))
    if mkr_brand_n and (mkr_brand_n in cfw_name_th_n or mkr_brand_n in mkr_name_th_n):
        brand_sim = max(brand_sim, 0.70)
    elif cfw_brand_n and (cfw_brand_n in mkr_name_th_n or cfw_brand_n in cfw_name_th_n):
        brand_sim = max(brand_sim, 0.70)
    # Fuzzy cross-script: Makro's Thai brand vs CFW's Thai name tokens
    if brand_sim < 0.40 and mkr_brand_n and cfw_name_th_n:
        _br_ratio = (rfuzz.partial_ratio(mkr_brand_n, cfw_name_th_n) / 100) if USE_RAPIDFUZZ else SequenceMatcher(None, mkr_brand_n, cfw_name_th_n).ratio()
        if _br_ratio >= 0.75:
            brand_sim = max(brand_sim, 0.65)
    scores["brand"] = brand_sim * WEIGHTS["brand"]

    scores["model"] = text_similarity(cfw_p["model"], mkr_p["model"]) * WEIGHTS["model"]

    scores["price"] = price_similarity(
        cfw_p["current_price"], mkr_p["current_price"]
    ) * WEIGHTS["price"]

    scores["volume"] = compare_numbers(
        cfw_c["vol_nums"] if cfw_c else extract_numbers(cfw_p["volume"]),
        mkr_c["vol_nums"] if mkr_c else extract_numbers(mkr_p["volume"]),
    ) * WEIGHTS["volume"]

    scores["dimensions"] = compare_numbers(
        cfw_c["dim_nums"] if cfw_c else extract_numbers(cfw_p["dimensions"]),
        mkr_c["dim_nums"] if mkr_c else extract_numbers(mkr_p["dimensions"]),
    ) * WEIGHTS["dimensions"]

    base_score = sum(scores.values())
    type_penalty,    conflict_pairs     = type_conflict_penalty(cfw_p, mkr_p)
    anatomy_penalty, anatomy_conflicts  = anatomy_conflict_penalty(cfw_p, mkr_p)
    flavor_penalty,  flavor_conflicts   = flavor_conflict_penalty(cfw_p, mkr_p)
    filling_penalty, filling_conflicts  = filling_conflict_penalty(cfw_p, mkr_p)
    brand_penalty,   brand_penalized    = brand_mismatch_penalty(cfw_p, mkr_p, brand_sim)
    size_bonus,      size_reason        = size_match_bonus(cfw_p, mkr_p)
    final_penalty = type_penalty * anatomy_penalty * flavor_penalty * filling_penalty * brand_penalty

    scores["type_penalty"]       = type_penalty
    scores["type_conflicts"]     = conflict_pairs
    scores["anatomy_penalty"]    = anatomy_penalty
    scores["anatomy_conflicts"]  = anatomy_conflicts
    scores["flavor_penalty"]     = flavor_penalty
    scores["flavor_conflicts"]   = flavor_conflicts
    scores["filling_penalty"]    = filling_penalty
    scores["filling_conflicts"]  = filling_conflicts
    scores["brand_penalty"]      = brand_penalty
    scores["brand_penalized"]    = brand_penalized
    scores["size_bonus"]         = size_bonus
    scores["size_reason"]        = size_reason
    scores["final_penalty"]      = final_penalty
    scores["base_score"]         = base_score

    return base_score * final_penalty * size_bonus, scores

# ── TF-IDF coarse stage ───────────────────────────────────────────────────────

def _tfidf_text(p: dict) -> str:
    """Text used for TF-IDF — EN name + brand + model + Thai name + brand aliases."""
    c = p.get("_c")
    brand_norm = c["brand_norm"] if c else normalize_text(p.get("brand", ""))
    # Inject all aliases for this brand so products with aliased brands cluster together
    alias_idx = resolve_brand_alias(brand_norm)
    alias_extra = ""
    if alias_idx is not None:
        alias_extra = " ".join(BRAND_ALIAS_GROUPS[alias_idx])
    if c:
        brand_model = normalize_text(f"{p.get('brand', '')} {p.get('model', '')}")
        return f"{c['full_text']} {brand_model} {alias_extra}"
    return normalize_text(f"{p['name']} {p.get('name_th', '')} {p['brand']} {p['model']}") + f" {alias_extra}"


def build_tfidf_index(products):
    texts = [_tfidf_text(p) for p in products]
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=60000,   # raised slightly to handle Thai char n-grams
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def coarse_match_tfidf(cfw_products, makro_products, top_k=COARSE_TOP_K):
    t = _log(f"  Building TF-IDF index ({len(makro_products):,} Makro products, char n-gram 2-4, EN+TH)...")
    vectorizer, makro_tfidf = build_tfidf_index(makro_products)
    t = _log(f"  TF-IDF index built — matrix shape: {makro_tfidf.shape}", step_start=t)

    t = _log(f"  Vectorizing {len(cfw_products):,} CFW products...")
    cfw_texts = [_tfidf_text(p) for p in cfw_products]
    cfw_tfidf = vectorizer.transform(cfw_texts)
    t = _log(f"  CFW vectors ready — shape: {cfw_tfidf.shape}", step_start=t)

    _log(f"  Computing cosine similarity (chunk_size=200, top_k={top_k})...")
    all_candidates = []
    chunk_size = 200
    total_chunks = (len(cfw_products) + chunk_size - 1) // chunk_size
    for chunk_i, start in enumerate(range(0, len(cfw_products), chunk_size)):
        end = min(start + chunk_size, len(cfw_products))
        sim = sklearn_cosine(cfw_tfidf[start:end], makro_tfidf)
        for row in sim:
            top_idx = np.argpartition(row, -top_k)[-top_k:]
            top_idx = top_idx[np.argsort(row[top_idx])[::-1]]
            all_candidates.append(top_idx.tolist())
        if (chunk_i + 1) % 20 == 0 or end == len(cfw_products):
            _log(f"    Cosine chunks: {chunk_i+1}/{total_chunks} ({end:,}/{len(cfw_products):,} products)")
    _log(f"  Cosine similarity done", step_start=t)
    return all_candidates


def precision_band(score):
    """
    Score-to-precision proxy bands (heuristic, not labeled precision):
      - >= 0.55  -> HIGH   (estimated >95% precision)
      - 0.42-0.55 -> MEDIUM (estimated 80-95% precision)
      - 0.35-0.42 -> REVIEW (estimated <80% precision, needs human review)
      - < 0.35   -> UNMATCHED
    """
    if score >= 0.55:
        return "high"
    if score >= 0.42:
        return "medium"
    if score >= 0.35:
        return "review"
    return "unmatched"


def summarize_confidence_tiers(all_matches, review_queue, unmatched, cfw_total):
    """
    Breaks down ALL CFW products into confidence tiers as % of cfw_total.

    Tiers:
      HIGH   : auto-accepted matches with score >= 0.55
      MEDIUM : auto-accepted matches with score in [0.42, 0.55)
      REVIEW : review_queue matches with score in [0.35, 0.42)
      UNMATCHED: no viable candidate found
    """
    counts = {"high": 0, "medium": 0, "review": 0, "unmatched": len(unmatched)}

    for m in all_matches:
        score = float(m.get("score", 0.0))
        if score >= 100.0:  # barcode matches → always high
            counts["high"] += 1
        elif score >= 0.55:
            counts["high"] += 1
        else:
            counts["medium"] += 1

    counts["review"] = len(review_queue)

    pct = {k: round(v * 100.0 / cfw_total, 2) if cfw_total else 0.0 for k, v in counts.items()}
    return counts, pct

# ── main ──────────────────────────────────────────────────────────────────────

def run(
    cfw_path="cfw_products.json",
    makro_path=None,
    output_path="matched_products.json",
    report_path="match_report.txt",
):
    # resolve paths relative to this file's directory
    base = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(base)

    def resolve(path, default_dirs):
        if os.path.isabs(path):
            return path
        for d in default_dirs:
            candidate = os.path.join(d, path)
            if os.path.exists(candidate):
                return candidate
        return path

    cfw_path = resolve(cfw_path, [base, parent])
    if makro_path is None:
        for candidate in [
            os.path.join(parent, "makro_translated.json"),
            os.path.join(base, "makro_translated.json"),
            os.path.join(parent, "makro_complete.json"),
        ]:
            if os.path.exists(candidate):
                makro_path = candidate
                break

    global _run_start
    _run_start = time.time()
    t = _log("Starting CFW x Makro matcher")

    _log(f"Input files:")
    _log(f"  CFW  : {cfw_path}")
    _log(f"  Makro: {makro_path}")

    t = _log("Loading CFW products...", step_start=t)
    with open(cfw_path, encoding="utf-8") as f:
        cfw_raw = json.load(f)
    t = _log(f"  Loaded {len(cfw_raw):,} CFW products", step_start=t)

    with open(makro_path, encoding="utf-8") as f:
        makro_raw = json.load(f)
    t = _log(f"  Loaded {len(makro_raw):,} Makro products", step_start=t)

    t = _log("Normalizing products...", step_start=t)
    cfw_products   = [cfw_to_product(p)   for p in cfw_raw]
    makro_products = [makro_to_product(p) for p in makro_raw]
    makro_by_barcode = {p["barcode"]: p for p in makro_products if p["barcode"]}
    t = _log(f"  Normalized. Barcode index: {len(makro_by_barcode):,} Makro entries", step_start=t)

    t = _log("Precomputing product feature cache...")
    for p in cfw_products:
        precompute(p)
    for p in makro_products:
        precompute(p)
    t = _log(f"  Precomputed {len(cfw_products)+len(makro_products):,} product caches", step_start=t)

    # Pre-sort CFW products so parents always come before their DIS_ variants.
    # This maximises cache-reuse: when a DIS_ product is processed its parent
    # result is already in _result_cache so we skip re-scoring entirely.
    _DIS_RE = re.compile(r"^(?:dis[_\-]|discount\s+)", re.IGNORECASE)
    t = _log("Pre-sorting CFW: parents before DIS_ variants...")
    parents = [p for p in cfw_products if not _DIS_RE.match(p["name"])]
    dis_variants = [p for p in cfw_products if _DIS_RE.match(p["name"])]
    cfw_products = parents + dis_variants
    t = _log(f"  Sorted: {len(parents):,} parents + {len(dis_variants):,} DIS_ variants", step_start=t)

    # Build clean-name → index map on the sorted list.
    cfw_clean_name_index = {}
    for idx, p in enumerate(cfw_products):
        clean = _DIS_RE.sub("", p["name"]).strip().lower()
        if clean not in cfw_clean_name_index:
            cfw_clean_name_index[clean] = idx
    t = _log(f"  DIS_ index built over sorted list", step_start=t)

    # Stage 1
    _log("\n── Stage 1: TF-IDF coarse matching ──────────────────")
    t = _log("  Building TF-IDF index for Makro products...")
    all_candidates = coarse_match_tfidf(cfw_products, makro_products)
    t = _log(f"  Coarse stage done — {len(all_candidates):,} candidate lists generated", step_start=t)

    # Stage 2
    _log("\n── Stage 2: Fine scoring ─────────────────────────────")
    t = _log("  Starting fine scoring loop...")
    results_exact = []
    results_fuzzy = []
    results_review = []
    unmatched_cfw = []
    dis_reused = 0

    # Holds the result for each CFW index once computed, so DIS_ variants can copy it.
    _result_cache: dict[int, tuple] = {}   # cfw_idx → (best_score, best_breakdown, best_mkr)

    for i, cfw_p in enumerate(cfw_products):
        if i % 5000 == 0 and i > 0:
            _log(f"  Progress: {i:,}/{len(cfw_products):,} — "
                 f"matched={len(results_fuzzy)+len(results_exact):,} "
                 f"review={len(results_review):,} "
                 f"unmatched={len(unmatched_cfw):,} "
                 f"dis_reused={dis_reused:,}")

        cfw_bc = cfw_p["barcode"]

        # barcode match
        if cfw_bc and cfw_bc in makro_by_barcode:
            mkr_p = makro_by_barcode[cfw_bc]
            score, breakdown = calculate_similarity(cfw_p, mkr_p)
            results_exact.append(_build_match(cfw_p, mkr_p, 100.0, breakdown, "barcode"))
            _result_cache[i] = (100.0, breakdown, mkr_p)
            continue

        # DIS_ / DISCOUNT variant — reuse the clean product's scored result if available
        this_clean = _DIS_RE.sub("", cfw_p["name"]).strip().lower()
        is_dis = _DIS_RE.match(cfw_p["name"]) is not None
        parent_idx = cfw_clean_name_index.get(this_clean)
        if is_dis and parent_idx is not None and parent_idx != i and parent_idx in _result_cache:
            dis_reused += 1
            best_score, best_breakdown, best_mkr = _result_cache[parent_idx]
            if best_score >= NAME_THRESHOLD and best_mkr:
                match_type = "dis_variant_fuzzy" if best_score >= REVIEW_THRESHOLD else "dis_variant_review"
                review_req = best_score < REVIEW_THRESHOLD
                entry = _build_match(cfw_p, best_mkr, round(best_score, 4), best_breakdown, match_type, review_required=review_req)
                entry["dis_parent_sku"] = cfw_products[parent_idx]["sku"]
                if review_req:
                    results_review.append(entry)
                else:
                    results_fuzzy.append(entry)
            else:
                unmatched_cfw.append({
                    "cfw_sku"       : cfw_p["sku"],
                    "cfw_barcode"   : cfw_bc,
                    "cfw_name_en"   : cfw_p["name"],
                    "cfw_name_th"   : cfw_p["name_th"],
                    "cfw_brand"     : cfw_p["brand"],
                    "cfw_price"     : cfw_p["current_price"],
                    "best_score"    : round(best_score, 4) if best_score else 0,
                    "best_candidate": best_mkr["name_th"] if best_mkr else None,
                    "note"          : "dis_variant_unmatched",
                })
            continue

        # fine score candidates
        scored = []
        for idx in all_candidates[i]:
            mkr_p = makro_products[idx]
            score, breakdown = calculate_similarity(cfw_p, mkr_p)
            scored.append((score, breakdown, mkr_p))
        scored.sort(key=lambda x: -x[0])

        best_score, best_breakdown, best_mkr = scored[0] if scored else (0, {}, None)
        _result_cache[i] = (best_score, best_breakdown, best_mkr)

        if best_score >= NAME_THRESHOLD and best_mkr:
            if best_score >= REVIEW_THRESHOLD:
                results_fuzzy.append(
                    _build_match(
                        cfw_p, best_mkr, round(best_score, 4), best_breakdown, "fuzzy_tfidf", review_required=False
                    )
                )
            else:
                results_review.append(
                    _build_match(
                        cfw_p, best_mkr, round(best_score, 4), best_breakdown, "review_queue", review_required=True
                    )
                )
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

    t = _log(f"  Fine scoring done — {len(cfw_products):,}/{len(cfw_products):,} products processed", step_start=t)

    _log("\n── Stage 3: Aggregating results ──────────────────────")

    # Deduplicate review queue by (cfw_sku, makro_sku) — keep highest score.
    _seen_review = {}
    for m in results_review:
        key = (m["cfw_sku"], m["makro_sku"])
        if key not in _seen_review or m["score"] > _seen_review[key]["score"]:
            _seen_review[key] = m
    dupes_removed = len(results_review) - len(_seen_review)
    results_review = sorted(_seen_review.values(), key=lambda x: -x["score"])
    if dupes_removed:
        _log(f"  Removed {dupes_removed} duplicate review queue entries")

    # Deduplicate matches the same way (shouldn't happen often but guard it).
    _seen_matches = {}
    for m in results_exact + results_fuzzy:
        key = (m["cfw_sku"], m["makro_sku"])
        if key not in _seen_matches or m["score"] > _seen_matches[key]["score"]:
            _seen_matches[key] = m
    all_matches = sorted(_seen_matches.values(), key=lambda x: -x["score"])

    cfw_total = len(cfw_raw)
    tier_counts, tier_pct = summarize_confidence_tiers(all_matches, results_review, unmatched_cfw, cfw_total)

    dis_variant_count = sum(
        1 for m in results_fuzzy + results_review
        if m["match_type"].startswith("dis_variant")
    )
    _log(f"  DIS_ variants reused from cache: {dis_reused:,} / {len(dis_variants):,}")

    summary = {
        "cfw_total"              : cfw_total,
        "makro_total"            : len(makro_raw),
        "barcode_matches"        : len(results_exact),
        "fuzzy_matches"          : len(results_fuzzy),
        "dis_variant_matches"    : dis_variant_count,
        "review_candidates"      : len(results_review),
        "total_matched"          : len(all_matches),
        "total_proposed"         : len(all_matches) + len(results_review),
        "unmatched_cfw"          : len(unmatched_cfw),
        "match_rate_pct"         : round(len(all_matches) / cfw_total * 100, 2),
        "proposed_match_rate_pct": round((len(all_matches) + len(results_review)) / cfw_total * 100, 2),
        "used_translation"       : "translated" in makro_path,
        "coarse_top_k"           : COARSE_TOP_K,
        "score_threshold"        : NAME_THRESHOLD,
        "review_threshold"       : REVIEW_THRESHOLD,
        "confidence_tier_counts" : tier_counts,
        "confidence_tier_pct"    : tier_pct,
        "weights"                : WEIGHTS,
    }

    out = {
        "summary": summary,
        "matches": all_matches,
        "review_queue": results_review,
        "unmatched": unmatched_cfw,
    }

    out_path = os.path.join(base, output_path)
    t = _log(f"  Writing output JSON: {out_path}")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    t = _log(f"  JSON written ({os.path.getsize(out_path)/1024/1024:.1f} MB)", step_start=t)

    rep_path = os.path.join(base, report_path)
    _log(f"  Writing report: {rep_path}")
    _write_report(rep_path, summary, all_matches, results_review, unmatched_cfw)
    t = _log("  Report written", step_start=t)

    total_sec = time.time() - _run_start
    _log(f"\n── Results ───────────────────────────────────────────")
    for k, v in summary.items():
        if k not in ("weights", "confidence_tier_counts", "confidence_tier_pct"):
            _log(f"  {k:<28}: {v}")

    tiers = summary["confidence_tier_pct"]
    tcounts = summary["confidence_tier_counts"]
    print(f"\n{'='*55}")
    print(f"  CONFIDENCE BREAKDOWN (% of {cfw_total:,} CFW products)")
    print(f"{'='*55}")
    print(f"  HIGH    score>=0.55  (est. >95% precision) : {tiers['high']:6.2f}%  ({tcounts['high']:,})")
    print(f"  MEDIUM  score 0.42-0.55 (est. 80-95%)      : {tiers['medium']:6.2f}%  ({tcounts['medium']:,})")
    print(f"  REVIEW  score 0.35-0.42 (needs human check): {tiers['review']:6.2f}%  ({tcounts['review']:,})")
    print(f"  UNMATCHED score<0.35 (no viable match)     : {tiers['unmatched']:6.2f}%  ({tcounts['unmatched']:,})")
    print(f"{'='*55}")
    print(f"\n  Total run time: {total_sec:.1f}s")
    print(f"\nOutputs:\n  {out_path}\n  {rep_path}")
    return out


def _build_match(cfw_p, mkr_p, score, breakdown, match_type, review_required=False):
    return {
        "match_type"     : match_type,
        "review_required": review_required,
        "score"          : score,
        "cfw_sku"        : cfw_p["sku"],
        "cfw_barcode"    : cfw_p["barcode"],
        "cfw_name_en"    : cfw_p["name"],
        "cfw_name_th"    : cfw_p["name_th"],
        "cfw_brand"      : cfw_p["brand"],
        "cfw_price"      : cfw_p["current_price"],
        "makro_sku"      : mkr_p["sku"],
        "makro_barcode"  : mkr_p["barcode"],
        "makro_name"     : mkr_p["name_th"],
        "makro_brand"    : mkr_p["brand"],
        "makro_price"    : mkr_p["current_price"],
        "makro_url"      : mkr_p["url"],
        "score_breakdown": breakdown,
    }


def _write_report(path, summary, all_matches, review_queue, unmatched_cfw):
    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("PRODUCT MATCHING REPORT: CFW vs Makro\n")
        f.write("=" * 60 + "\n\n")
        for k, v in summary.items():
            f.write(f"  {k:<24}: {v}\n")

        tiers = summary.get("confidence_tier_pct", {})
        tcounts = summary.get("confidence_tier_counts", {})
        total = summary["cfw_total"]
        f.write(
            "\n\nCONFIDENCE BREAKDOWN (% of all CFW products)\n"
            + "=" * 60 + "\n"
            + f"  HIGH   (score>=0.55, est. >95% precision) : "
            + f"{tiers.get('high', 0):6.2f}%  ({tcounts.get('high', 0):,} / {total:,})\n"
            + f"  MEDIUM (score 0.42-0.55, est. 80-95%)     : "
            + f"{tiers.get('medium', 0):6.2f}%  ({tcounts.get('medium', 0):,} / {total:,})\n"
            + f"  REVIEW (score 0.35-0.42, needs human check): "
            + f"{tiers.get('review', 0):6.2f}%  ({tcounts.get('review', 0):,} / {total:,})\n"
            + f"  UNMATCHED (score<0.35, no viable match)   : "
            + f"{tiers.get('unmatched', 0):6.2f}%  ({tcounts.get('unmatched', 0):,} / {total:,})\n"
            + "=" * 60 + "\n"
        )

        f.write("\n\nTOP 30 MATCHES\n" + "-" * 60 + "\n")
        for m in all_matches[:30]:
            bd = m.get("score_breakdown", {})
            f.write(
                f"[{m['score']:.4f}] [{m['match_type']}]\n"
                f"  CFW  : {m['cfw_name_en'][:60]}\n"
                f"  Makro: {m['makro_name'][:60]}\n"
                f"  Price: CFW={m['cfw_price']}  Makro={m['makro_price']}\n"
                f"  name={bd.get('name',0):.3f} brand={bd.get('brand',0):.3f} "
                f"model={bd.get('model',0):.3f} price={bd.get('price',0):.3f} "
                f"vol={bd.get('volume',0):.3f} dim={bd.get('dimensions',0):.3f}\n\n"
            )

        f.write("\nREVIEW QUEUE (top 20 by score)\n" + "-" * 60 + "\n")
        for m in review_queue[:20]:
            bd = m.get("score_breakdown", {})
            f.write(
                f"[{m['score']:.4f}] [{m['match_type']}]\n"
                f"  CFW  : {m['cfw_name_en'][:60]}\n"
                f"  Makro: {m['makro_name'][:60]}\n"
                f"  Flags: type={bd.get('type_conflicts', [])} "
                f"anatomy={bd.get('anatomy_conflicts', [])} "
                f"flavor={bd.get('flavor_conflicts', [])} "
                f"filling={bd.get('filling_conflicts', [])} "
                f"brand_pen={bd.get('brand_penalized', False)}\n\n"
            )

        f.write("\nHARDEST-TO-MATCH (top 20 by best_score)\n" + "-" * 60 + "\n")
        for u in sorted(unmatched_cfw, key=lambda x: -x["best_score"])[:20]:
            f.write(
                f"  CFW : {u['cfw_name_en'][:60]}\n"
                f"  Best: {str(u['best_candidate'])[:60]} (score={u['best_score']})\n\n"
            )


if __name__ == "__main__":
    run()
