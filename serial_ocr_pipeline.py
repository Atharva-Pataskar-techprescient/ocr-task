"""
Serial pattern: [A-Z]{3}[0-9]{3}L[0-9]   e.g. HON728L6  HMS017L8  HMS058L8


  - serials_from_text() now uses a SLIDING-WINDOW scan over the compacted
    alphanumeric string in addition to token splitting.  This catches serials
    where OCR fuses them with surrounding characters or inserts spaces inside
    the serial (e.g. "HMS 058L8", "HMS058L82" embedded in noise).
  - fix_serial() explicitly handles 'O'->'0' at digit positions (not just via
    the _L2D dict, which could be bypassed).
  - Added Pass-4 (PSM 11 sparse-text) on the full table image so isolated
    tokens that line-based passes miss are still OCR'd.
  - Combined OCR text is logged at DEBUG level so future diagnostics are easy.

Usage:
    python serial_ocr_pipeline.py --pdf file1.pdf --output report.txt --dpi 400 --debug
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import pytesseract
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("serial_ocr")

SERIAL_RE = re.compile(r"[A-Z]{3}\d{3}L\d")

# digit -> look-alike letter  (used when a position MUST be a letter)
_D2L = {"0": "O", "1": "I", "5": "S", "8": "B", "6": "G", "2": "Z"}

# letter/symbol -> look-alike digit  (used when a position MUST be a digit)
_L2D = {
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "|": "1",
    "S": "5", "B": "8", "G": "6", "Z": "2", "T": "7",
}

VALID_PREFIXES = ["HON", "HMS"]

EXTRACT_KW       = ["serial no", "serial number", "serialno"]
COMPARE_KW       = ["media unique serial no", "media unique serial", "media unique",
                    "bar code", "barcode"]
COMPARE_STRONG_KW = ["media unique", "bar code", "barcode", "kyndryl",
                     "media movement form", "movement form"]
EXTRACT_STRONG_KW = ["material details", "material name", "gate pass"]

CFG_ALPHA = "--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CFG_FULL  = "--oem 3 --psm 6"
CFG_WORD  = "--oem 3 --psm 6"
CFG_ROW   = "--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CFG_SPARSE= "--oem 3 --psm 11 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class Rect:
    x: int; y: int; w: int; h: int

    def crop(self, img: np.ndarray, pad: int = 0) -> np.ndarray:
        H, W = img.shape[:2]
        return img[max(0, self.y-pad):min(H, self.y+self.h+pad),
                   max(0, self.x-pad):min(W, self.x+self.w+pad)]

    @property
    def area(self): return self.w * self.h
    def __repr__(self): return f"Rect(x={self.x},y={self.y},w={self.w},h={self.h})"


@dataclass
class WordBox:
    text: str; x: int; y: int; w: int; h: int
    @property
    def cy(self): return self.y + self.h // 2


@dataclass
class Result:
    extraction: List[str] = field(default_factory=list)
    comparison: List[str] = field(default_factory=list)
    matched:    List[str] = field(default_factory=list)
    missing:    List[str] = field(default_factory=list)
    extra:      List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. PDF -> images
# ---------------------------------------------------------------------------
def pdf_to_images(pdf: str, dpi: int) -> List[np.ndarray]:
    try:
        from pdf2image import convert_from_path
    except ImportError:
        sys.exit("ERROR: pip install pdf2image")
    logger.info(f"Rendering {pdf!r} at {dpi} DPI ...")
    pages = convert_from_path(pdf, dpi=dpi)
    imgs = []
    for p in pages:
        a = np.array(p.convert("RGB"))
        imgs.append(cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
    logger.info(f"  {len(imgs)} page(s).")
    return imgs


# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------
def to_binary(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = _deskew(gray)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thr  = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 10)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(thr, cv2.MORPH_OPEN, k)


def _deskew(g: np.ndarray) -> np.ndarray:
    lines = cv2.HoughLines(cv2.Canny(g, 50, 150, apertureSize=3), 1, np.pi/180, 150)
    if lines is None:
        return g
    angles = [(t - np.pi/2)*180/np.pi for _, t in lines[:, 0]
              if abs((t - np.pi/2)*180/np.pi) < 15]
    if not angles:
        return g
    med = float(np.median(angles))
    if abs(med) < 0.3:
        return g
    h, w = g.shape
    M = cv2.getRotationMatrix2D((w//2, h//2), med, 1.0)
    return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------------------
# 3. Table detection (two-layer)
# ---------------------------------------------------------------------------
def detect_tables(binary: np.ndarray, pw: int, ph: int) -> List[Rect]:
    rects: List[Rect] = []
    inv = cv2.bitwise_not(binary)
    hk  = cv2.getStructuringElement(cv2.MORPH_RECT, (max(pw//20, 30), 1))
    vk  = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(ph//20, 30)))
    hl  = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk, iterations=2)
    vl  = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk, iterations=2)
    grid = cv2.dilate(cv2.add(hl, vl), np.ones((7, 7), np.uint8), iterations=3)
    for cnt in cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(cnt)
        if cv2.contourArea(cnt) > pw*ph*0.003 and w > pw*0.08 and h > ph*0.03:
            rects.append(Rect(x, y, w, h))
    inv2 = cv2.dilate(cv2.bitwise_not(binary), np.ones((3, 3), np.uint8), iterations=2)
    for cnt in cv2.findContours(inv2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(cnt) < pw*ph*0.003:
            continue
        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02*peri, True)
        if len(approx) < 4:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w > pw*0.08 and h > ph*0.03:
            rects.append(Rect(x, y, w, h))
    merged = _merge(rects, iou=0.3)
    merged.sort(key=lambda r: r.y)
    logger.debug(f"  {len(merged)} table region(s) after merge.")
    return merged


def _iou(a: Rect, b: Rect) -> float:
    ix = max(0, min(a.x+a.w, b.x+b.w) - max(a.x, b.x))
    iy = max(0, min(a.y+a.h, b.y+b.h) - max(a.y, b.y))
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
        for j in range(i+1, len(rects)):
            if not used[j] and _iou(r, rects[j]) > iou:
                grp.append(rects[j]); used[j] = True
        x0 = min(g.x for g in grp);         y0 = min(g.y for g in grp)
        x1 = max(g.x+g.w for g in grp);     y1 = max(g.y+g.h for g in grp)
        out.append(Rect(x0, y0, x1-x0, y1-y0))
        used[i] = True
    return out


# ---------------------------------------------------------------------------
# 4. Tesseract helpers
# ---------------------------------------------------------------------------
def _pt():
    try:
        import pytesseract
        return pytesseract
    except ImportError:
        sys.exit("ERROR: pip install pytesseract")


def _pil(img: np.ndarray):
    from PIL import Image
    if len(img.shape) == 2:
        return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _upscale(img: np.ndarray, min_h: int = 600) -> np.ndarray:
    h, w = img.shape[:2]
    if h < min_h:
        s   = min_h / h
        img = cv2.resize(img, (int(w*s), min_h), interpolation=cv2.INTER_CUBIC)
    k = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    return cv2.filter2D(img, -1, k)


def _gray_bin(img: np.ndarray) -> np.ndarray:
    """Convert to grayscale + Otsu threshold."""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def ocr_text(img: np.ndarray) -> str:
    """Dual-pass OCR: alphanumeric whitelist + full text."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 2)
    t1 = t2 = ""
    try:
        t1 = pytesseract.image_to_string(th, config=CFG_ALPHA)
    except Exception:
        pass
    try:
        t2 = pytesseract.image_to_string(th, config=CFG_FULL)
    except Exception:
        pass
    return t1 + "\n" + t2


def ocr_words(img: np.ndarray) -> List[WordBox]:
    pt     = _pt()
    orig_h = img.shape[0]
    img2   = _upscale(img)
    scale  = orig_h / img2.shape[0]
    pil    = _pil(img2)
    words: List[WordBox] = []
    try:
        data = pt.image_to_data(pil, config=CFG_WORD, output_type=pt.Output.DICT)
        for i in range(len(data["text"])):
            txt  = str(data["text"][i]).strip()
            conf = int(data["conf"][i])
            if not txt or conf < 10:
                continue
            words.append(WordBox(
                text=txt,
                x=int(data["left"][i]  * scale),
                y=int(data["top"][i]   * scale),
                w=int(data["width"][i] * scale),
                h=int(data["height"][i]* scale),
            ))
    except Exception as e:
        logger.debug(f"ocr_words failed: {e}")
    return words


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
    Attempt to correct an 8-char alphanumeric string into a valid serial.

    Layout: [0-2] = 3-letter prefix  (e.g. HMS / HON)
            [3-5] = 3 digits         (e.g. 058)
            [6]   = letter L
            [7]   = 1 digit          (e.g. 8)

    Handles ALL common OCR confusions at every position:
      - prefix:  digit mistaken for letter  (0->O, 5->S, 8->B …)
      - digits:  letter mistaken for digit  (O->0, S->5, B->8, Q->0, D->0 …)
      - L slot:  1/I/l/| mistaken for L
      - last digit: same letter->digit mapping
    """
    s = re.sub(r"[^A-Za-z0-9]", "", s).upper()
    if len(s) != 8:
        return None
    c = list(s)

    # ---- positions 0-2: must be letters ----
    for i in range(3):
        if c[i] in _D2L:          # digit that looks like a letter
            c[i] = _D2L[c[i]]
    prefix    = "".join(c[:3])
    corrected = _closest_prefix(prefix)
    if not corrected:
        return None
    c[0:3] = list(corrected)

    # ---- positions 3-5: must be digits ----
    for i in range(3, 6):
        ch = c[i]
        if ch in _L2D:
            c[i] = _L2D[ch]
        elif ch == "O":            # explicit fallback (safety net)
            c[i] = "0"
        if not c[i].isdigit():
            return None

    # ---- position 6: must be 'L' ----
    if c[6] != "L":
        if c[6] in ("1", "I", "l", "|", "i"):
            c[6] = "L"
        else:
            return None

    # ---- position 7: must be a digit ----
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
    Extract valid serial numbers from raw OCR text.

    Two complementary strategies:
    1. SLIDING-WINDOW over a compacted (all non-alnum stripped) version of the
       text.  This handles cases where OCR fuses the serial with surrounding
       characters, or splits it with spaces (e.g. "HMS 058L8" -> "HMS058L8").
    2. TOKEN-SPLIT: split on whitespace/punctuation and try each token plus
       all 8-char substrings.  Preserves the original fast path.
    """
    seen: set = set()
    out:  List[str] = []

    def _add(candidate: str) -> None:
        if len(candidate) != 8:
            return
        fixed = fix_serial(candidate)
        if fixed and fixed not in seen:
            seen.add(fixed)
            out.append(fixed)

    # --- Strategy 1: sliding window on compacted text ---
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())
    for i in range(len(compact) - 7):
        _add(compact[i:i+8])

    # --- Strategy 2: token-based ---
    for tok in re.split(r"[\s,;|/\\\n]+", text):
        raw = re.sub(r"[^A-Za-z0-9]", "", tok).upper()
        # try raw itself and all 8-char substrings
        for cand in [raw] + [raw[i:i+8] for i in range(max(0, len(raw)-7))]:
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
def page_has_kw(full_text: str, kw_list: List[str]) -> bool:
    t = re.sub(r"\s+", " ", full_text.lower().replace("\n", " ")).strip()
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
        ln_text = re.sub(r"\s+", " ", " ".join(w.text for w in ln).lower()).strip()
        for kw in kw_list:
            matched = (kw in ln_text) if " " in kw else bool(
                re.search(r"\b" + re.escape(kw) + r"\b", ln_text))
            if matched:
                positions.append(min(w.y for w in ln)); break
    return positions


# ---------------------------------------------------------------------------
# 7. Full-page classified serial extraction (fallback)
# ---------------------------------------------------------------------------
def classify_serials_on_page(words: List[WordBox], full_text: str,
                              img_h: int) -> Tuple[List[str], List[str]]:
    ext_ys = kw_y_positions(words, EXTRACT_KW)
    cmp_ys = kw_y_positions(words, COMPARE_KW)
    has_ext = (bool(ext_ys) or page_has_kw(full_text, EXTRACT_STRONG_KW)
               or page_has_kw(full_text, EXTRACT_KW))
    has_cmp = (bool(cmp_ys) or page_has_kw(full_text, COMPARE_STRONG_KW)
               or page_has_kw(full_text, COMPARE_KW))
    logger.debug(f"    KW positions: extraction={ext_ys} comparison={cmp_ys} "
                 f"| has_ext={has_ext} has_cmp={has_cmp}")

    ext_serials: List[str] = []; cmp_serials: List[str] = []
    unk_serials: List[str] = []
    seen:        set        = set()
    max_dist = img_h * 0.7

    for wb in words:
        raw = re.sub(r"[^A-Za-z0-9]", "", wb.text).upper()
        if not (7 <= len(raw) <= 9):
            continue
        serial = fix_serial(raw)
        if not serial or serial in seen:
            continue
        seen.add(serial)
        sy = wb.y

        def best_dist(ys):
            if not ys:
                return float("inf")
            above = [sy - y for y in ys if y <= sy]
            below = [y - sy for y in ys if y  > sy]
            cands = above + below
            return min(cands) if cands else float("inf")

        d_ext = best_dist(ext_ys)
        d_cmp = best_dist(cmp_ys)

        if d_cmp < max_dist and d_cmp < d_ext:
            cmp_serials.append(serial)
            logger.debug(f"    {serial} -> comparison (dist={d_cmp:.0f}px)")
        elif d_ext < max_dist and d_ext < d_cmp:
            ext_serials.append(serial)
            logger.debug(f"    {serial} -> extraction (dist={d_ext:.0f}px)")
        else:
            unk_serials.append(serial)
            logger.debug(f"    {serial} -> unknown (d_ext={d_ext:.0f} d_cmp={d_cmp:.0f})")

    if unk_serials:
        if has_ext and not has_cmp:
            ext_serials.extend(unk_serials)
            logger.info(f"    {len(unk_serials)} unknown -> extraction (sole table type)")
        elif has_cmp and not has_ext:
            cmp_serials.extend(unk_serials)
            logger.info(f"    {len(unk_serials)} unknown -> comparison (sole table type)")
        else:
            logger.warning(f"    {len(unk_serials)} serials unclassified: {unk_serials}")

    return ext_serials, cmp_serials


# ---------------------------------------------------------------------------
# 8. Table extraction
# ---------------------------------------------------------------------------
def _cell_texts(col_img: np.ndarray, col_bin: np.ndarray, dbg: str = "") -> List[str]:
    h, w = col_bin.shape[:2]
    if h < 10:
        return []
    inv = cv2.bitwise_not(col_bin)
    hk  = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w//2, 10), 1))
    hl  = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk, iterations=2)
    proj = np.sum(hl > 128, axis=1)
    thr  = w * 0.25
    rows = [y for y in range(h) if proj[y] > thr]
    ys: List[int] = []
    if rows:
        s = p = rows[0]
        for y in rows[1:]:
            if y - p > 5:
                ys.append((s+p)//2); s = y
            p = y
        ys.append((s+p)//2)
    bounds = sorted(set([0] + ys + [h]))
    texts: List[str] = []
    for i in range(len(bounds) - 1):
        y0, y1 = bounds[i], bounds[i+1]
        if y1 - y0 < 8:
            continue
        cell = col_img[y0:y1, :]
        cb   = col_bin[y0:y1, :]
        if np.sum(cb > 128) / max(cb.size, 1) > 0.97:
            continue
        if dbg:
            cv2.imwrite(f"{dbg}_cell{i:02d}.png", cell)
        texts.append(ocr_text(cell))
    return texts


def extract_from_table(img: np.ndarray, binary: np.ndarray,
                       hdr_text: str, ttype: str,
                       debug_prefix: str = "") -> List[str]:

    h, w   = img.shape[:2]
    hdr_h  = max(min(int(h * 0.25), 180), 30)
    body     = img[hdr_h:, :]
    body_bin = binary[hdr_h:, :]

    if debug_prefix:
        cv2.imwrite(f"{debug_prefix}_body.png", body)

    # ================================================================
    # EXTRACTION TABLE  — multi-pass OCR
    # ================================================================
    if ttype == "extraction":
        all_texts: List[str] = []

        # Pass 0: FULL table image (header + body combined)
        #   Catches serials printed in the very first data row when that row
        #   falls inside the 25 % header strip we normally skip.
        all_texts.append(ocr_text(img))

        # Pass 1: body only (below header strip)
        all_texts.append(ocr_text(body))

        # Pass 2: row-by-row scan of BODY using horizontal morphology
        th_body = _gray_bin(body)
        kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        detect  = cv2.morphologyEx(th_body, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(detect, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if ch < 15:
                continue
            row_img  = th_body[y:y+ch, :]
            row_text = pytesseract.image_to_string(row_img, config=CFG_ROW)
            all_texts.append(row_text)

        # Pass 3: cell-level OCR (horizontal divider detection)
        all_texts += _cell_texts(body, body_bin, debug_prefix)

        # Pass 4: PSM 11 sparse-text on the FULL table binary
        #   PSM 11 treats each character cluster independently — very good
        #   at finding isolated tokens that other passes miss.
        try:
            th_full     = _gray_bin(img)
            sparse_text = pytesseract.image_to_string(th_full, config=CFG_SPARSE)
            all_texts.append(sparse_text)
            logger.debug(f"[extraction-pass4-sparse] {sparse_text[:200]!r}")
        except Exception as e:
            logger.debug(f"[extraction-pass4] skipped: {e}")

        combined = "\n".join(all_texts)
        logger.debug(f"[extraction-combined] {combined[:500]!r}")

        serials = serials_from_text(combined)
        logger.debug(f"[extraction] OCR found: {serials}")
        return serials

    # ================================================================
    # COMPARISON TABLE  — row-wise scan (unchanged, already works 10/10)
    # ================================================================
    if ttype == "comparison":
        th = _gray_bin(body)
        kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        detect  = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(detect, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        serials: List[str] = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if ch < 25:
                continue
            row_img = th[y:y+ch, :]
            text    = pytesseract.image_to_string(row_img, config=CFG_ROW)
            serials.extend(serials_from_text(text))
        logger.debug(f"[comparison] row-wise OCR found: {serials}")
        return serials

    return []


# ---------------------------------------------------------------------------
# 9. Per-page processing
# ---------------------------------------------------------------------------
def process_page(page_img: np.ndarray, page_idx: int,
                 debug_prefix: str = "") -> Tuple[List[str], List[str]]:

    binary = to_binary(page_img)
    ph, pw = page_img.shape[:2]

    logger.info("    Running page-level word OCR ...")
    words     = ocr_words(page_img)
    full_text = " ".join(w.text for w in words)
    logger.debug(f"    Words detected: {len(words)}  Sample: {full_text[:200]!r}")

    ext_all: List[str] = []
    cmp_all: List[str] = []
    tables = detect_tables(binary, pw, ph)

    for ti, tbl in enumerate(tables):
        logger.info(f"  Table {ti+1}: {tbl}")
        timg = tbl.crop(page_img, pad=3)
        tbin = tbl.crop(binary, pad=3)
        tpfx = f"{debug_prefix}_t{ti}" if debug_prefix else ""

        th    = timg.shape[0]
        hdr_h = max(min(int(th * 0.25), 180), 30)
        hdr_img  = timg[:hdr_h, :]
        hdr_text = ocr_text(hdr_img)
        logger.debug(f"    Header OCR: {hdr_text[:200]!r}")

        # ---- classification ----
        ttype = None
        table_words = [w.text for w in words if tbl.y <= w.y <= tbl.y + tbl.h]
        table_text  = " ".join(table_words)

        if page_has_kw(table_text, COMPARE_STRONG_KW):
            ttype = "comparison"
        elif page_has_kw(table_text, EXTRACT_STRONG_KW):
            ttype = "extraction"

        if ttype is None:
            if page_has_kw(hdr_text, COMPARE_STRONG_KW):
                ttype = "comparison"
            elif page_has_kw(hdr_text, EXTRACT_STRONG_KW):
                ttype = "extraction"

        if ttype is None:
            if page_has_kw(full_text, COMPARE_STRONG_KW):
                ttype = "comparison"
            elif page_has_kw(full_text, EXTRACT_STRONG_KW):
                ttype = "extraction"
            elif page_has_kw(full_text, COMPARE_KW):
                ttype = "comparison"
            elif page_has_kw(full_text, EXTRACT_KW):
                ttype = "extraction"

        logger.info(f"    Classified as: {ttype or 'UNKNOWN'}")

        if ttype:
            serials = extract_from_table(timg, tbin, hdr_text, ttype, tpfx)
            logger.info(f"    -> {ttype}: {serials}")
            if ttype == "extraction":
                ext_all.extend(serials)
            else:
                cmp_all.extend(serials)

    # ---- page-level fallback (word-box classifier) ----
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
    def __init__(self, pdf: str, dpi: int = 400, debug: bool = False):
        self.pdf   = pdf
        self.dpi   = dpi
        self.debug = debug
        if debug:
            logging.getLogger().setLevel(logging.DEBUG)
        try:
            v = _pt().get_tesseract_version()
            logger.info(f"Tesseract {v} ready.")
        except Exception as e:
            sys.exit(f"Tesseract not available: {e}")

    def run(self) -> Result:
        pages   = pdf_to_images(self.pdf, self.dpi)
        ext_all: List[str] = []
        cmp_all: List[str] = []

        for pi, page_img in enumerate(pages):
            logger.info(f"=== Page {pi+1}/{len(pages)} ===")
            dbg = f"/tmp/serial_dbg_p{pi}" if self.debug else ""
            if dbg:
                cv2.imwrite(f"{dbg}_full.png", page_img)
            ep, cp = process_page(page_img, pi, dbg)
            logger.info(f"  Page result: extraction={ep} comparison={cp}")
            ext_all.extend(ep)
            cmp_all.extend(cp)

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
    logger.info(f"Report -> {path}")
    print(text)


# ---------------------------------------------------------------------------
# 12. CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Serial number OCR reconciliation pipeline.")
    ap.add_argument("--pdf",    required=True)
    ap.add_argument("--output", default="report.txt")
    ap.add_argument("--dpi",    type=int, default=400)
    ap.add_argument("--debug",  action="store_true")
    args = ap.parse_args()

    if not Path(args.pdf).exists():
        sys.exit(f"ERROR: File not found: {args.pdf}")

    pipe = Pipeline(pdf=args.pdf, dpi=args.dpi, debug=args.debug)
    res  = pipe.run()
    write_report(res, args.output)


if __name__ == "__main__":
    main()