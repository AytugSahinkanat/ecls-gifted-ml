"""Download the ECLS-K:2011 K-5 public-use file and parse its record layout.

Output: data/processed/k5_record_layout.csv
Columns: name, label, line, start, end  (1-based positions in the raw .dat file)
"""
import csv
import re
import urllib.request

from pypdf import PdfReader

import config as C

# Example row: "1953 C7HAPSKIL C7 CLQ270 IM HAPPY W MY SKILLS/TALENTS 2 2333 - 2334"
# The leading field number is missing on some rows.
LAYOUT_ROW = re.compile(r"^(?:\d+\s+)?([A-Z][A-Z0-9_]*)\s+(.*?)\s+(\d+)\s+(\d+)\s*-\s*(\d+)\s*$")


def download(url, target):
    if target.exists():
        print(f"exists: {target.name}")
        return
    print(f"downloading: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, open(target, "wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)


def parse_layout(pdf_path):
    rows = []
    for page in PdfReader(pdf_path).pages:
        for line in (page.extract_text() or "").splitlines():
            match = LAYOUT_ROW.match(line.strip())
            if match:
                name, label, line_no, start, end = match.groups()
                rows.append((name, label, int(line_no), int(start), int(end)))
    return rows


def main():
    download(C.LAYOUT_URL, C.LAYOUT_PDF)
    download(C.DATA_URL, C.DATA_ZIP)

    rows = parse_layout(C.LAYOUT_PDF)
    names = [r[0] for r in rows]
    assert len(names) == len(set(names)), "duplicate variable names in the record layout"
    assert max(r[2] for r in rows) == C.LINES_PER_RECORD

    with open(C.LAYOUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "label", "line", "start", "end"])
        writer.writerows(rows)
    print(f"{len(rows)} variables -> {C.LAYOUT_CSV.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
