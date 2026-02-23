"""
serial_ocr_pipeline.py  (v12)
Extracts and reconciles serial numbers from scanned PDF tables.

Serial pattern: [A-Z]{3}[0-9]{3}L[0-9]   e.g. HON728L6  HMS017L8  HMS058L8

Key fixes in v12
================
1. ADAPTIVE HEADER STRIP
   The old fixed 25% header strip was eating the only data row in small
   tables (e.g. page-5 table h=706px → strip=176px swallowed HMS058L8).
   Fix: header strip is now capped at a FIXED 120px maximum, regardless
   of table height.  For tall tables this is generous; for short tables
   it won't devour real data rows.

2. PASS-0 ALWAYS SCANS THE FULL TABLE IMAGE
   Even after the strip fix, Pass-0 OCRs the *entire* table image
   (header + body) so serials visible anywhere — including the very top
   row — are always captured.

3. REMOVED FRAGILE CROSS-PAGE CONTINUATION DETECTION
   The previous heuristic flagged pages 2 and 6 as "continuations" even
   though they were unrelated transport forms.  The continuation logic
   depended on prev_serial_count which is unreliable.
   Fix: continuation detection is removed entirely.  Instead, the
   adaptive header strip + Pass-0 full-table scan handles the real
   problem (small tables / first row in header zone) robustly without
   any inter-page state.

4. SPEED
   - Single Tesseract call per image via image_to_data() for page OCR.
   - ocr_alpha() uses one whitelist pass (sufficient with sliding-window
     serial scanner).
   - Binary/gray images computed once and reused.
   - _row_scan() helper shared between extraction and comparison paths.
   - Optional --workers flag for parallel page processing.

Usage
-----
    python serial_ocr_pipeline.py --pdf file1.pdf --output report.txt
    python serial_ocr_pipeline.py --pdf file1.pdf --output report.txt --dpi 400 --debug
    python serial_ocr_pipeline.py --pdf file1.pdf --output report.txt --workers 4
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from paddleocr import PaddleOCR
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("serial_ocr")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SERIAL_RE = re.compile(r"[A-Z]{3}\d{3}L\d")

_D2L: Dict[str, str] = {
    "0": "O", "1": "I", "5": "S",
    "8": "B", "6": "G", "2": "Z",
}
_L2D: Dict[str, str] = {
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "|": "1",
    "S": "5", "B": "8", "G": "6", "Z": "2", "T": "7",
}

VALID_PREFIXES = ["HON", "HMS"]

EXTRACT_KW        = ["serial no", "serial number", "serialno"]
COMPARE_KW        = ["media unique serial no", "media unique serial",
                     "media unique", "bar code", "barcode"]
# COMPARE_STRONG_KW: phrases that appear ONLY in comparison/MMF documents.
# "movement form" alone is excluded — "Material Movement Gate Pass" (an
# extraction document) also contains "movement", causing false positives.
# "media movement form" (full phrase) is safe because extraction docs say
# "Material Movement Gate Pass" not "Media Movement Form".
COMPARE_STRONG_KW = ["media unique", "bar code", "barcode", "kyndryl",
                     "media movement form"]
# EXTRACT_STRONG_KW: phrases that appear ONLY in extraction/gate-pass documents.
# Checked with absolute priority — beats any comparison keyword at the same scope.
EXTRACT_STRONG_KW = ["material details", "material name", "gate pass"]

# Fixed maximum header-strip height in pixels (at 400 DPI).
# Keeping this small prevents the strip from swallowing data rows in
# short tables.  Increase only if your headers are taller than this.
MAX_HEADER_PX = 50

_CFG_ALPHA  = ("--oem 3 --psm 6 "
               "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_CFG_ROW    = ("--oem 3 --psm 7 "
               "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_CFG_SPARSE = ("--oem 3 --psm 11 "
               "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_CFG_WORDS  = "--oem 3 --psm 6"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Rect:
    x: int; y: int; w: int; h: int

    def crop(self, img: np.ndarray, pad: int = 0) -> np.ndarray:
        H, W = img.shape[:2]
        return img[max(0, self.y - pad): min(H, self.y + self.h + pad),
                   max(0, self.x - pad): min(W, self.x + self.w + pad)]

    @property
    def area(self) -> int:
        return self.w * self.h

    def __repr__(self) -> str:
        return f"Rect(x={self.x},y={self.y},w={self.w},h={self.h})"


@dataclass
class WordBox:
    text: str; x: int; y: int; w: int; h: int

    @property
    def cy(self) -> int:
        return self.y + self.h // 2


@dataclass
class Result:
    extraction: List[str] = field(default_factory=list)
    comparison: List[str] = field(default_factory=list)
    matched:    List[str] = field(default_factory=list)
    missing:    List[str] = field(default_factory=list)
    extra:      List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. PDF → images
# ---------------------------------------------------------------------------
def pdf_to_images(pdf: str, dpi: int) -> List[np.ndarray]:
    try:
        from pdf2image import convert_from_path
    except ImportError:
        sys.exit("ERROR: pip install pdf2image")
    logger.info(f"Rendering {pdf!r} at {dpi} DPI …")
    pages = convert_from_path(pdf, dpi=dpi)
    imgs  = [cv2.cvtColor(np.array(p.convert("RGB")), cv2.COLOR_RGB2BGR)
             for p in pages]
    logger.info(f"  {len(imgs)} page(s).")
    return imgs


# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------
def _deskew(gray: np.ndarray) -> np.ndarray:
    lines = cv2.HoughLines(
        cv2.Canny(gray, 50, 150, apertureSize=3), 1, np.pi / 180, 150)
    if lines is None:
        return gray
    angles = [(t - np.pi / 2) * 180 / np.pi
              for _, t in lines[:, 0]
              if abs((t - np.pi / 2) * 180 / np.pi) < 15]
    if not angles:
        return gray
    med = float(np.median(angles))
    if abs(med) < 0.3:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), med, 1.0)
    return cv2.warpAffine(gray, M, (w, h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def to_binary(img: np.ndarray) -> np.ndarray:
    """BGR → deskewed adaptive-threshold binary.  Computed once per page."""
    gray = _deskew(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thr  = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(thr, cv2.MORPH_OPEN, k)


def _gray_bin(img: np.ndarray) -> np.ndarray:
    """Grayscale + Otsu threshold.  Fast; used on small table crops."""
    g = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
         if len(img.shape) == 3 else img)
    _, th = cv2.threshold(g, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


# ---------------------------------------------------------------------------
# 3. Table detection (two-layer)
# ---------------------------------------------------------------------------
def detect_tables(binary: np.ndarray, pw: int, ph: int) -> List[Rect]:
    rects: List[Rect] = []
    inv = cv2.bitwise_not(binary)

    hk   = cv2.getStructuringElement(cv2.MORPH_RECT, (max(pw // 20, 30), 1))
    vk   = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(ph // 20, 30)))
    hl   = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk, iterations=2)
    vl   = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk, iterations=2)
    grid = cv2.dilate(cv2.add(hl, vl),
                      np.ones((7, 7), np.uint8), iterations=3)

    for cnt in cv2.findContours(
            grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(cnt)
        if (cv2.contourArea(cnt) > pw * ph * 0.003
                and w > pw * 0.08 and h > ph * 0.03):
            rects.append(Rect(x, y, w, h))

    inv2 = cv2.dilate(cv2.bitwise_not(binary),
                      np.ones((3, 3), np.uint8), iterations=2)
    for cnt in cv2.findContours(
            inv2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(cnt) < pw * ph * 0.003:
            continue
        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) < 4:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w > pw * 0.08 and h > ph * 0.03:
            rects.append(Rect(x, y, w, h))

    merged = _merge(rects, iou=0.3)
    merged.sort(key=lambda r: r.y)
    logger.debug(f"  {len(merged)} table region(s) after merge.")
    return merged


def _iou(a: Rect, b: Rect) -> float:
    ix    = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy    = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _merge(rects: List[Rect], iou: float) -> List[Rect]:
    used = [False] * len(rects)
    out  = []
    for i, r in enumerate(rects):
        if used[i]:
            continue
        grp = [r]
        for j in range(i + 1, len(rects)):
            if not used[j] and _iou(r, rects[j]) > iou:
                grp.append(rects[j]); used[j] = True
        x0 = min(g.x for g in grp)
        y0 = min(g.y for g in grp)
        x1 = max(g.x + g.w for g in grp)
        y1 = max(g.y + g.h for g in grp)
        out.append(Rect(x0, y0, x1 - x0, y1 - y0))
        used[i] = True
    return out


# ---------------------------------------------------------------------------
# 4. OCR helpers
# ---------------------------------------------------------------------------
def _pil(img: np.ndarray):
    from PIL import Image
    if len(img.shape) == 2:
        return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def ocr_alpha(img: np.ndarray) -> str:
    """
    Dual-input OCR: tries both the raw grayscale and Otsu-binarized image.
    Returns combined text from both passes.
    Reason: Otsu binarisation can destroy low-contrast rows (e.g. faint
    table rows produce 'HUNVINSYVVOLO' instead of 'HMS058L8').  The raw
    grayscale path avoids this degradation.
    """
    # Path A: raw grayscale (better for low-contrast / faint ink)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    t1 = ""
    try:
        t1 = pytesseract.image_to_string(gray, config=_CFG_ALPHA)
    except Exception:
        pass
    # Path B: Otsu binary (better for clean high-contrast scans)
    th = _gray_bin(img)
    t2 = ""
    try:
        t2 = pytesseract.image_to_string(th, config=_CFG_ALPHA)
    except Exception:
        pass
    return t1 + "\n" + t2


def ocr_words(img: np.ndarray) -> Tuple[List[WordBox], str]:
    """
    Full-charset word OCR on a page image.
    Returns (word_boxes, full_text).  Single Tesseract call.
    """
    try:
        data = pytesseract.image_to_data(
            _pil(img), config=_CFG_WORDS,
            output_type=pytesseract.Output.DICT)
    except Exception as e:
        logger.debug(f"ocr_words failed: {e}")
        return [], ""

    words: List[WordBox] = []
    for i in range(len(data["text"])):
        txt  = str(data["text"][i]).strip()
        conf = int(data["conf"][i])
        if not txt or conf < 10:
            continue
        words.append(WordBox(
            text=txt,
            x=int(data["left"][i]),
            y=int(data["top"][i]),
            w=int(data["width"][i]),
            h=int(data["height"][i]),
        ))

    full_text = " ".join(w.text for w in words)
    return words, full_text


# ---------------------------------------------------------------------------
# 5. Serial correction
# ---------------------------------------------------------------------------
def _closest_prefix(p: str) -> Optional[str]:
    best = None; best_dist = 999
    for vp in VALID_PREFIXES:
        dist = sum(a != b for a, b in zip(p, vp))
        if dist < best_dist:
            best = vp; best_dist = dist
    return best if best_dist <= 1 else None


def fix_serial(s: str) -> Optional[str]:
    """
    Try to correct an alphanumeric string into a valid serial.

    Position map (ideal 8-char form):
        [0-2]  3-letter prefix  (HMS / HON)
        [3-5]  3 digits
        [6]    letter L
        [7]    1 digit

    Also handles 9-char OCR garbles where one extra character is inserted
    right after the 3-letter prefix, e.g.:
        HMSO058L8  (O inserted at pos 3)  → HMS058L8
    Tesseract commonly does this when a '0' digit is read as 'O' AND the
    real '0' is still present, yielding a doubled/extra character.
    We try dropping each of positions 3, 4, 5 in turn.
    """
    s = re.sub(r"[^A-Za-z0-9]", "", s).upper()

    # 9-char recovery: try dropping pos 3, 4, or 5 one at a time
    if len(s) == 9:
        for drop in range(3, 6):
            candidate = s[:drop] + s[drop + 1:]
            result = fix_serial(candidate)   # recursive, will hit len==8
            if result:
                return result
        return None

    if len(s) != 8:
        return None
    c = list(s)

    # positions 0-2: must be letters
    for i in range(3):
        if c[i] in _D2L:
            c[i] = _D2L[c[i]]
    prefix    = "".join(c[:3])
    corrected = _closest_prefix(prefix)
    if not corrected:
        return None
    c[0:3] = list(corrected)

    # positions 3-5: must be digits
    for i in range(3, 6):
        if c[i] in _L2D:
            c[i] = _L2D[c[i]]
        elif c[i] == "O":
            c[i] = "0"
        if not c[i].isdigit():
            return None

    # position 6: must be L
    if c[6] != "L":
        if c[6] in ("1", "I", "l", "|", "i"):
            c[6] = "L"
        else:
            return None

    # position 7: must be digit
    if c[7] in _L2D:
        c[7] = _L2D[c[7]]
    elif c[7] == "O":
        c[7] = "0"
    if not c[7].isdigit():
        return None

    r = "".join(c)
    return r if SERIAL_RE.fullmatch(r) else None


def serials_from_text(text: str) -> List[str]:
    """
    Extract valid serials from OCR text using two strategies:

    1. Sliding-window over the compacted alphanumeric string.
       Catches serials fused with surrounding noise or split by spaces
       (e.g. "MT HMSO058L8 10" → compact → HMS058L8 found at offset 2).

    2. Token split + substring scan (fast path, preserved for safety).
    """
    seen: set      = set()
    out:  List[str] = []

    def _add(candidate: str) -> None:
        if len(candidate) not in (8, 9):
            return
        fixed = fix_serial(candidate)
        if fixed and fixed not in seen:
            seen.add(fixed)
            out.append(fixed)

    # Strategy 1: sliding window — 8-char AND 9-char windows.
    # 9-char catches HMSO058L8-type garbles (extra char after prefix).
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())
    for i in range(len(compact) - 7):
        _add(compact[i: i + 8])
    for i in range(max(0, len(compact) - 8)):
        _add(compact[i: i + 9])

    # Strategy 2: token scan with 8 and 9-char substrings
    for tok in re.split(r"[\s,;|/\\\n]+", text):
        raw = re.sub(r"[^A-Za-z0-9]", "", tok).upper()
        substrings = (
            [raw]
            + [raw[i: i + 8] for i in range(max(0, len(raw) - 7))]
            + [raw[i: i + 9] for i in range(max(0, len(raw) - 8))]
        )
        for cand in substrings:
            _add(cand)

    return out


def _dedup(lst: List[str]) -> List[str]:
    seen: set = set(); out: List[str] = []
    for x in lst:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


# ---------------------------------------------------------------------------
# 6. Keyword detection
# ---------------------------------------------------------------------------
def page_has_kw(text: str, kw_list: List[str]) -> bool:
    t = re.sub(r"\s+", " ", text.lower().replace("\n", " ")).strip()
    for kw in kw_list:
        if " " in kw:
            if kw in t:
                return True
        else:
            if re.search(r"\b" + re.escape(kw) + r"\b", t):
                return True
    return False


def kw_y_positions(words: List[WordBox], kw_list: List[str]) -> List[int]:
    if not words:
        return []
    lines: List[List[WordBox]] = []
    for wb in sorted(words, key=lambda w: w.y):
        placed = False
        for ln in lines:
            if abs(wb.y - ln[0].y) < 15:
                ln.append(wb); placed = True; break
        if not placed:
            lines.append([wb])
    positions: List[int] = []
    for ln in lines:
        ln_text = re.sub(r"\s+", " ",
                         " ".join(w.text for w in ln).lower()).strip()
        for kw in kw_list:
            matched = ((kw in ln_text) if " " in kw
                       else bool(re.search(
                           r"\b" + re.escape(kw) + r"\b", ln_text)))
            if matched:
                positions.append(min(w.y for w in ln)); break
    return positions


# ---------------------------------------------------------------------------
# 7. Full-page classified serial extraction (fallback)
# ---------------------------------------------------------------------------
def classify_serials_on_page(
        words: List[WordBox],
        full_text: str,
        img_h: int,
) -> Tuple[List[str], List[str]]:

    ext_ys  = kw_y_positions(words, EXTRACT_KW)
    cmp_ys  = kw_y_positions(words, COMPARE_KW)
    has_ext = (bool(ext_ys)
               or page_has_kw(full_text, EXTRACT_STRONG_KW)
               or page_has_kw(full_text, EXTRACT_KW))
    has_cmp = (bool(cmp_ys)
               or page_has_kw(full_text, COMPARE_STRONG_KW)
               or page_has_kw(full_text, COMPARE_KW))
    logger.debug(f"    KW ext={ext_ys} cmp={cmp_ys} "
                 f"has_ext={has_ext} has_cmp={has_cmp}")

    ext_serials: List[str] = []
    cmp_serials: List[str] = []
    unk_serials: List[str] = []
    seen: set    = set()
    max_dist     = img_h * 0.7

    for wb in words:
        raw    = re.sub(r"[^A-Za-z0-9]", "", wb.text).upper()
        if not (7 <= len(raw) <= 9):
            continue
        serial = fix_serial(raw)
        if not serial or serial in seen:
            continue
        seen.add(serial)
        sy = wb.y

        def best_dist(ys: List[int]) -> float:
            return min((abs(sy - y) for y in ys), default=float("inf"))

        d_ext = best_dist(ext_ys)
        d_cmp = best_dist(cmp_ys)

        if d_cmp < max_dist and d_cmp < d_ext:
            cmp_serials.append(serial)
            logger.debug(f"    {serial} → comparison ({d_cmp:.0f}px)")
        elif d_ext < max_dist and d_ext < d_cmp:
            ext_serials.append(serial)
            logger.debug(f"    {serial} → extraction ({d_ext:.0f}px)")
        else:
            unk_serials.append(serial)
            logger.debug(f"    {serial} → unknown "
                         f"(d_ext={d_ext:.0f} d_cmp={d_cmp:.0f})")

    if unk_serials:
        if has_ext and not has_cmp:
            ext_serials.extend(unk_serials)
            logger.info(f"    {len(unk_serials)} unknown → extraction")
        elif has_cmp and not has_ext:
            cmp_serials.extend(unk_serials)
            logger.info(f"    {len(unk_serials)} unknown → comparison")
        else:
            logger.warning(f"    {len(unk_serials)} unclassified: {unk_serials}")

    return ext_serials, cmp_serials


# ---------------------------------------------------------------------------
# 8. Table extraction
# ---------------------------------------------------------------------------
def _row_scan(th: np.ndarray,
              kernel_w: int = 40,
              min_ch: int = 15) -> List[str]:
    """Horizontal morphology → row strips → OCR each strip."""
    kernel   = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
    detect   = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(
        detect, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    texts: List[str] = []
    for c in contours:
        _, y, _, ch = cv2.boundingRect(c)
        if ch < min_ch:
            continue
        row_img = th[y: y + ch, :]
        try:
            texts.append(
                pytesseract.image_to_string(row_img, config=_CFG_ROW))
        except Exception:
            pass
    return texts


def _cell_texts(col_img: np.ndarray,
                col_bin: np.ndarray,
                dbg: str = "") -> List[str]:
    h, w = col_bin.shape[:2]
    if h < 10:
        return []
    inv  = cv2.bitwise_not(col_bin)
    hk   = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 2, 10), 1))
    hl   = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk, iterations=2)
    proj = np.sum(hl > 128, axis=1)
    rows = [y for y in range(h) if proj[y] > w * 0.25]
    ys: List[int] = []
    if rows:
        s = p = rows[0]
        for y in rows[1:]:
            if y - p > 5:
                ys.append((s + p) // 2); s = y
            p = y
        ys.append((s + p) // 2)
    bounds = sorted(set([0] + ys + [h]))
    texts:  List[str] = []
    for i in range(len(bounds) - 1):
        y0, y1 = bounds[i], bounds[i + 1]
        if y1 - y0 < 8:
            continue
        cell = col_img[y0:y1, :]
        cb   = col_bin[y0:y1, :]
        if np.sum(cb > 128) / max(cb.size, 1) > 0.97:
            continue
        if dbg:
            cv2.imwrite(f"{dbg}_cell{i:02d}.png", cell)
        texts.append(ocr_alpha(cell))
    return texts


def extract_from_table(
        img: np.ndarray,
        binary: np.ndarray,
        hdr_text: str,
        ttype: str,
        debug_prefix: str = "",
) -> List[str]:
    """
    Extract serials from a table crop.

    Header-strip logic (extraction tables only):
        hdr_h = min(25% of table height, MAX_HEADER_PX)

    This cap (120 px at 400 DPI) prevents the strip from consuming data
    rows in short tables while still skipping real column-header rows in
    tall tables.

    Additionally, Pass-0 always OCRs the *entire* table image (no strip),
    so serials that happen to land in the header zone are still captured.
    """
    h, w = img.shape[:2]

    # Adaptive but capped header strip
    hdr_h    = min(int(h * 0.25), MAX_HEADER_PX)
    body     = img[hdr_h:, :]
    body_bin = binary[hdr_h:, :]

    if debug_prefix:
        cv2.imwrite(f"{debug_prefix}_body.png", body)

    # ================================================================
    # EXTRACTION TABLE — multi-pass OCR
    # ================================================================
    if ttype == "extraction":
        all_texts: List[str] = []

        # Pass 0: FULL table — no strip, catches serials anywhere
        all_texts.append(ocr_alpha(img))
        logger.debug(f"[ext-p0] {all_texts[-1][:120]!r}")

        # Pass 1: body only
        all_texts.append(ocr_alpha(body))

        # Pass 2: row-by-row scan of body
        th_body = _gray_bin(body)
        all_texts.extend(_row_scan(th_body, kernel_w=40, min_ch=15))

        # Pass 3: cell-level OCR
        all_texts.extend(_cell_texts(body, body_bin, debug_prefix))

        # Pass 4: PSM 11 sparse on full table
        try:
            th_full     = _gray_bin(img)
            sparse_text = pytesseract.image_to_string(
                th_full, config=_CFG_SPARSE)
            all_texts.append(sparse_text)
            logger.debug(f"[ext-p4] {sparse_text[:120]!r}")
        except Exception as e:
            logger.debug(f"[ext-p4] skipped: {e}")

        combined = "\n".join(all_texts)
        logger.debug(f"[ext-combined] {combined[:400]!r}")

        serials = serials_from_text(combined)
        logger.debug(f"[extraction] found: {serials}")
        return serials

    # ================================================================
    # COMPARISON TABLE — row-wise scan
    # ================================================================
    if ttype == "comparison":
        th       = _gray_bin(body)
        row_txts = _row_scan(th, kernel_w=50, min_ch=25)
        serials: List[str] = []
        for txt in row_txts:
            serials.extend(serials_from_text(txt))
        logger.debug(f"[comparison] found: {serials}")
        return serials

    return []


# ---------------------------------------------------------------------------
# 9. Per-page processing
# ---------------------------------------------------------------------------
def _classify_table(
        words: List[WordBox],
        full_text: str,
        hdr_text: str,
        tbl: Rect,
) -> Optional[str]:
    """
    Classify a detected table region as 'extraction', 'comparison', or None.

    Priority rules (in order):
    1. EXTRACT_STRONG_KW in table-local text or header  → extraction (absolute)
    2. COMPARE_STRONG_KW in table-local text or header  → comparison
    3. EXTRACT_STRONG_KW anywhere on page               → extraction
    4. COMPARE_STRONG_KW anywhere on page               → comparison
    5. Weaker keyword lists on full page text

    Extraction keywords always beat comparison keywords at the same scope level.
    This prevents "Material Movement Gate Pass" (a page title that contains
    "movement") from overriding an "Material Details" table on the same page.
    """
    table_words = [w.text for w in words
                   if tbl.y <= w.y <= tbl.y + tbl.h]
    table_text  = " ".join(table_words)

    # --- Step 1: table-local and header text (most specific scope) ---
    for text in [table_text, hdr_text]:
        # Extraction wins at this scope
        if page_has_kw(text, EXTRACT_STRONG_KW):
            return "extraction"
        if page_has_kw(text, COMPARE_STRONG_KW):
            return "comparison"

    # --- Step 2: full page text ---
    if page_has_kw(full_text, EXTRACT_STRONG_KW):
        return "extraction"
    if page_has_kw(full_text, COMPARE_STRONG_KW):
        return "comparison"
    if page_has_kw(full_text, COMPARE_KW):
        return "comparison"
    if page_has_kw(full_text, EXTRACT_KW):
        return "extraction"

    return None


def process_page(
        page_img: np.ndarray,
        page_idx: int,
        debug_prefix: str = "",
) -> Tuple[List[str], List[str]]:

    binary     = to_binary(page_img)
    ph, pw     = page_img.shape[:2]

    logger.info("    Running page-level word OCR …")
    words, full_text = ocr_words(page_img)
    logger.debug(f"    Words: {len(words)}  Sample: {full_text[:200]!r}")

    ext_all: List[str] = []
    cmp_all: List[str] = []
    tables = detect_tables(binary, pw, ph)

    for ti, tbl in enumerate(tables):
        logger.info(f"  Table {ti+1}: {tbl}")
        timg = tbl.crop(page_img, pad=3)
        tbin = tbl.crop(binary, pad=3)
        tpfx = f"{debug_prefix}_t{ti}" if debug_prefix else ""

        # Header OCR uses the adaptive capped strip
        hdr_h    = min(int(timg.shape[0] * 0.25), MAX_HEADER_PX)
        hdr_text = ocr_alpha(timg[:hdr_h, :])
        logger.debug(f"    Header OCR: {hdr_text[:150]!r}")

        ttype = _classify_table(words, full_text, hdr_text, tbl)
        logger.info(f"    Classified as: {ttype or 'UNKNOWN'}")

        if ttype:
            serials = extract_from_table(
                timg, tbin, hdr_text, ttype, tpfx)
            logger.info(f"    → {ttype}: {serials}")
            if ttype == "extraction":
                ext_all.extend(serials)
            else:
                cmp_all.extend(serials)

    # Page-level fallback (word-box proximity classifier)
    existing = set(ext_all) | set(cmp_all)
    page_ext, page_cmp = classify_serials_on_page(words, full_text, ph)
    for s in page_ext:
        if s not in existing:
            ext_all.append(s)
    for s in page_cmp:
        if s not in existing:
            cmp_all.append(s)

    return ext_all, cmp_all


# ---------------------------------------------------------------------------
# 10. Pipeline
# ---------------------------------------------------------------------------
class Pipeline:
    def __init__(self, pdf: str, dpi: int = 400,
                 debug: bool = False, workers: int = 1):
        self.pdf     = pdf
        self.dpi     = dpi
        self.debug   = debug
        self.workers = workers
        if debug:
            logging.getLogger().setLevel(logging.DEBUG)
        try:
            v = pytesseract.get_tesseract_version()
            logger.info(f"Tesseract {v} ready.")
        except Exception as e:
            sys.exit(f"Tesseract not available: {e}")

    def run(self) -> Result:
        pages = pdf_to_images(self.pdf, self.dpi)
        if self.workers > 1:
            return self._run_parallel(pages)
        return self._run_sequential(pages)

    def _run_sequential(self, pages: List[np.ndarray]) -> Result:
        ext_all: List[str] = []
        cmp_all: List[str] = []
        for pi, page_img in enumerate(pages):
            logger.info(f"=== Page {pi+1}/{len(pages)} ===")
            dbg = f"/tmp/serial_dbg_p{pi}" if self.debug else ""
            if dbg:
                cv2.imwrite(f"{dbg}_full.png", page_img)
            ep, cp = process_page(page_img, pi, dbg)
            logger.info(f"  Page result: ext={ep} cmp={cp}")
            ext_all.extend(ep)
            cmp_all.extend(cp)
        return self._build_result(ext_all, cmp_all)

    def _run_parallel(self, pages: List[np.ndarray]) -> Result:
        logger.info(f"  Using {self.workers} worker threads.")
        results: Dict[int, Tuple[List[str], List[str]]] = {}

        def _worker(pi: int, img: np.ndarray):
            dbg = f"/tmp/serial_dbg_p{pi}" if self.debug else ""
            ep, cp = process_page(img, pi, dbg)
            return pi, ep, cp

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(_worker, pi, img): pi
                       for pi, img in enumerate(pages)}
            for fut in as_completed(futures):
                pi, ep, cp = fut.result()
                results[pi] = (ep, cp)
                logger.info(f"  Page {pi+1} done: ext={ep} cmp={cp}")

        ext_all: List[str] = []
        cmp_all: List[str] = []
        for pi in sorted(results):
            ep, cp = results[pi]
            ext_all.extend(ep)
            cmp_all.extend(cp)
        return self._build_result(ext_all, cmp_all)

    @staticmethod
    def _build_result(ext_all: List[str], cmp_all: List[str]) -> Result:
        res = Result()
        res.extraction = _dedup(ext_all)
        res.comparison = _dedup(cmp_all)
        es = set(res.extraction)
        cs = set(res.comparison)
        res.matched = sorted(es & cs)
        res.missing = sorted(es - cs)
        res.extra   = sorted(cs - es)
        return res


# ---------------------------------------------------------------------------
# 11. Report
# ---------------------------------------------------------------------------
def write_report(res: Result, path: str) -> None:
    lines: List[str] = [
        "=" * 60,
        "  SERIAL NUMBER RECONCILIATION REPORT",
        "=" * 60,
        f"\nExtraction Table  : {len(res.extraction)} serial(s)",
        f"Comparison Table  : {len(res.comparison)} serial(s)",
        f"Matched           : {len(res.matched)}",
        f"Missing in Comp.  : {len(res.missing)}",
        f"Extra in Comp.    : {len(res.extra)}",
    ]

    def _sec(title: str, items: List[str]) -> None:
        nonlocal lines
        lines.append(f"\n--- {title} ({len(items)}) ---")
        lines += [f"  {s}" for s in items] if items else ["  (none)"]

    _sec("Extraction Table Serials", res.extraction)
    _sec("Comparison Table Serials", res.comparison)
    _sec("Matched", res.matched)
    _sec("Missing in Comparison (in extraction, NOT in comparison)", res.missing)
    _sec("Extra in Comparison (in comparison, NOT in extraction)", res.extra)
    lines.append("\n" + "=" * 60)
    lines.append(
        "STATUS: FULL MATCH"
        if not res.missing and not res.extra
        else "STATUS: MISMATCH -- see above"
    )
    lines.append("=" * 60)
    text = "\n".join(lines)
    Path(path).write_text(text, encoding="utf-8")
    logger.info(f"Report → {path}")
    print(text)


# ---------------------------------------------------------------------------
# 12. CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Serial number OCR reconciliation pipeline.")
    ap.add_argument("--pdf",     required=True)
    ap.add_argument("--output",  default="report.txt")
    ap.add_argument("--dpi",     type=int, default=400)
    ap.add_argument("--debug",   action="store_true")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel page threads (default 1 = sequential).")
    args = ap.parse_args()

    if not Path(args.pdf).exists():
        sys.exit(f"ERROR: File not found: {args.pdf}")

    pipe = Pipeline(pdf=args.pdf, dpi=args.dpi,
                    debug=args.debug, workers=args.workers)
    res  = pipe.run()
    write_report(res, args.output)


if __name__ == "__main__":
    main()