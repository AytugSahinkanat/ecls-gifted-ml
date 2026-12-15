"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"

NCES_BASE = "https://nces.ed.gov/ecls"
LAYOUT_URL = f"{NCES_BASE}/pdf/K5_file_record_layout.pdf"
DATA_URL = f"{NCES_BASE}/data/2019/ChildK5p.zip"

LAYOUT_PDF = DATA_RAW / "K5_file_record_layout.pdf"
DATA_ZIP = DATA_RAW / "ChildK5p.zip"
DATA_MEMBER = "childK5p.dat"
LAYOUT_CSV = DATA_PROCESSED / "k5_record_layout.csv"
MODEL_DATA = DATA_PROCESSED / "model_data.csv"

# In the raw fixed-width file each child's record spans this many lines.
LINES_PER_RECORD = 27
TOTAL_CHILDREN = 18174

RANDOM_SEED = 42

for folder in (DATA_RAW, DATA_PROCESSED, RESULTS, DOCS):
    folder.mkdir(parents=True, exist_ok=True)
