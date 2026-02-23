"""
serial_ocr_pipeline.py  (v14 - Stable PaddleOCR CPU)

Cross-platform OCR pipeline using PaddleOCR (CPU only).
Extracts and reconciles serial numbers from scanned PDF tables.

Serial pattern: [A-Z]{3}[0-9]{3}L[0-9]
"""

from __future__ import annotations
import argparse
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from paddleocr import PaddleOCR

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("serial_ocr")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SERIAL_RE = re.compile(r"[A-Z]{3}\d{3}L\d")
VALID_PREFIXES = ["HON", "HMS"]

_D2L = {"0": "O", "1": "I", "5": "S", "8": "B", "6": "G", "2": "Z"}
_L2D = {"O": "0", "Q": "0", "D": "0", "I": "1", "l": "1",
        "|": "1", "S": "5", "B": "8", "G": "6", "Z": "2"}

EXTRACT_KW = ["material details", "material name", "gate pass"]
COMPARE_KW = ["media unique", "bar code", "barcode",
              "kyndryl", "media movement form"]

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Result:
    extraction: List[str] = field(default_factory=list)
    comparison: List[str] = field(default_factory=list)
    matched: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    extra: List[str] = field(default_factory=list)

# ---------------------------------------------------------------------------
# PDF → Images
# ---------------------------------------------------------------------------
def pdf_to_images(pdf: str, dpi: int):
    from pdf2image import convert_from_path
    pages = convert_from_path(pdf, dpi=dpi)
    return [
        cv2.cvtColor(np.array(p.convert("RGB")), cv2.COLOR_RGB2BGR)
        for p in pages
    ]

# ---------------------------------------------------------------------------
# Serial Correction
# ---------------------------------------------------------------------------
def _closest_prefix(p: str) -> Optional[str]:
    best = None
    best_dist = 999
    for vp in VALID_PREFIXES:
        dist = sum(a != b for a, b in zip(p, vp))
        if dist < best_dist:
            best = vp
            best_dist = dist
    return best if best_dist <= 1 else None


def fix_serial(s: str) -> Optional[str]:
    s = re.sub(r"[^A-Za-z0-9]", "", s).upper()

    if len(s) == 9:
        for drop in range(3, 6):
            r = fix_serial(s[:drop] + s[drop + 1:])
            if r:
                return r
        return None

    if len(s) != 8:
        return None

    c = list(s)

    # Fix prefix
    for i in range(3):
        if c[i] in _D2L:
            c[i] = _D2L[c[i]]

    prefix = _closest_prefix("".join(c[:3]))
    if not prefix:
        return None
    c[:3] = list(prefix)

    # Fix digits
    for i in range(3, 6):
        if c[i] in _L2D:
            c[i] = _L2D[c[i]]
        if not c[i].isdigit():
            return None

    # Fix L position
    if c[6] != "L":
        if c[6] in ("1", "I", "l", "|"):
            c[6] = "L"
        else:
            return None

    if c[7] in _L2D:
        c[7] = _L2D[c[7]]
    if not c[7].isdigit():
        return None

    r = "".join(c)
    return r if SERIAL_RE.fullmatch(r) else None


def serials_from_text(text: str) -> List[str]:
    seen = set()
    out = []
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())

    for i in range(len(compact) - 7):
        candidate = compact[i:i+8]
        fixed = fix_serial(candidate)
        if fixed and fixed not in seen:
            seen.add(fixed)
            out.append(fixed)

    return out

# ---------------------------------------------------------------------------
# OCR Wrapper
# ---------------------------------------------------------------------------
def paddle_ocr_text(ocr_engine, img: np.ndarray) -> str:
    result = ocr_engine.ocr(img, cls=False)

    if result is None:
        return ""

    full_text = []

    for line in result:
        if line is None:
            continue
        for word_info in line:
            if word_info is None:
                continue
            text = word_info[1][0]
            full_text.append(text)

    return " ".join(full_text)

# ---------------------------------------------------------------------------
# Page Processing
# ---------------------------------------------------------------------------
def classify_page(text: str) -> str:
    lower = text.lower()

    ext_score = sum(k in lower for k in EXTRACT_KW)
    cmp_score = sum(k in lower for k in COMPARE_KW)

    if ext_score > cmp_score:
        return "extraction"
    elif cmp_score > ext_score:
        return "comparison"
    else:
        return "unknown"


def process_page(ocr_engine, page_img: np.ndarray):
    full_text = paddle_ocr_text(ocr_engine, page_img)
    serials = serials_from_text(full_text)

    page_type = classify_page(full_text)

    extraction = []
    comparison = []

    if page_type == "extraction":
        extraction = serials
    elif page_type == "comparison":
        comparison = serials
    else:
        # If unclear, don't blindly assign — safer behavior
        extraction = serials

    return extraction, comparison

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class Pipeline:
    def __init__(self, pdf: str, dpi: int = 400):
        self.pdf = pdf
        self.dpi = dpi

        logger.info("Initializing PaddleOCR (CPU only)...")

        self.ocr = PaddleOCR(
            device="cpu",
            use_textline_orientation=True,
            lang="en"
        )

    def run(self) -> Result:
        pages = pdf_to_images(self.pdf, self.dpi)

        ext_all = []
        cmp_all = []

        for idx, page_img in enumerate(pages, start=1):
            logger.info(f"Processing page {idx}/{len(pages)}")
            ep, cp = process_page(self.ocr, page_img)
            ext_all.extend(ep)
            cmp_all.extend(cp)

        return self._build_result(ext_all, cmp_all)

    @staticmethod
    def _build_result(ext_all, cmp_all) -> Result:
        res = Result()

        res.extraction = list(dict.fromkeys(ext_all))
        res.comparison = list(dict.fromkeys(cmp_all))

        es = set(res.extraction)
        cs = set(res.comparison)

        res.matched = sorted(es & cs)
        res.missing = sorted(es - cs)
        res.extra = sorted(cs - es)

        return res

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(res: Result, path: str):
    lines = [
        "=" * 60,
        "SERIAL RECONCILIATION REPORT",
        "=" * 60,
        f"Extraction Count : {len(res.extraction)}",
        f"Comparison Count : {len(res.comparison)}",
        f"Matched          : {len(res.matched)}",
        f"Missing          : {len(res.missing)}",
        f"Extra            : {len(res.extra)}",
        "=" * 60,
    ]

    def section(title: str, items: List[str]):
        lines.append(f"\n--- {title} ({len(items)}) ---")
        if items:
            for s in items:
                lines.append(f"  {s}")
        else:
            lines.append("  (none)")

    section("Extraction Serials", res.extraction)
    section("Comparison Serials", res.comparison)
    section("Matched", res.matched)
    section("Missing (in extraction, not in comparison)", res.missing)
    section("Extra (in comparison, not in extraction)", res.extra)

    lines.append("\n" + "=" * 60)

    report_text = "\n".join(lines)

    Path(path).write_text(report_text)
    print(report_text)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--output", default="report.txt")
    ap.add_argument("--dpi", type=int, default=400)
    args = ap.parse_args()

    pipe = Pipeline(pdf=args.pdf, dpi=args.dpi)
    res = pipe.run()
    write_report(res, args.output)


if __name__ == "__main__":
    main()