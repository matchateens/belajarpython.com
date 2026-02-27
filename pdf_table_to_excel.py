"""
PDF Table to Excel Converter (Image-based / Scanned PDF)
=========================================================
Converts scanned PDF files containing tables into clean Excel files
using OCR (Optical Character Recognition).

Requirements:
    pip install pdf2image pytesseract opencv-python pillow openpyxl pandas numpy

Also requires:
    - Tesseract OCR installed on your system
      Linux:   sudo apt-get install tesseract-ocr
      macOS:   brew install tesseract
      Windows: https://github.com/UB-Mannheim/tesseract/wiki

    - Poppler (for pdf2image)
      Linux:   sudo apt-get install poppler-utils
      macOS:   brew install poppler
      Windows: https://github.com/oschwartz10612/poppler-windows/releases
"""

import os
import sys
import re
import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side
)
from openpyxl.utils import get_column_letter

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image pre-processing helpers
# ---------------------------------------------------------------------------

def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """
    Convert a PIL image to a cleaned-up grayscale numpy array
    suitable for Tesseract OCR.
    """
    img = np.array(pil_image)

    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img.copy()

    # Upscale small images for better OCR accuracy
    h, w = gray.shape
    if w < 1800:
        scale = 1800 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)

    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive threshold → clean black-and-white image
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 10
    )

    # Deskew
    binary = deskew(binary)

    return binary


def deskew(image: np.ndarray) -> np.ndarray:
    """Correct small rotation angles in a binary image."""
    coords = np.column_stack(np.where(image < 128))
    if len(coords) == 0:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.5:          # skip tiny corrections
        return image
    h, w = image.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


# ---------------------------------------------------------------------------
# Table detection helpers
# ---------------------------------------------------------------------------

def detect_table_region(image: np.ndarray):
    """
    Try to find the bounding box of the main table in the image.
    Returns (x, y, w, h) or None if not found.
    """
    # Detect horizontal and vertical lines
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))

    inv = cv2.bitwise_not(image)
    h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel_h)
    v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel_v)

    grid = cv2.add(h_lines, v_lines)
    contours, _ = cv2.findContours(
        grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    # Pick the largest contour
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    # Add a small margin
    margin = 10
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(image.shape[1] - x, w + 2 * margin)
    h = min(image.shape[0] - y, h + 2 * margin)
    return x, y, w, h


# ---------------------------------------------------------------------------
# OCR helpers
# ---------------------------------------------------------------------------

TESSERACT_CONFIG = (
    "--oem 3 "          # LSTM engine
    "--psm 6 "          # Assume a single uniform block of text
    "-c preserve_interword_spaces=1"
)


def ocr_image_to_dataframe(image: np.ndarray) -> pd.DataFrame:
    """
    Run Tesseract on the pre-processed image and return a DataFrame
    where each row corresponds to a table row and each column to a cell.
    """
    pil_img = Image.fromarray(image)

    # Get detailed OCR data
    data = pytesseract.image_to_data(
        pil_img,
        config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )

    # Build a list of (line_num, word_num, left, text) tuples
    words = []
    n = len(data["text"])
    for i in range(n):
        text = data["text"][i].strip()
        conf = int(data["conf"][i])
        if conf < 0 or text == "":
            continue
        words.append({
            "block_num": data["block_num"][i],
            "par_num":   data["par_num"][i],
            "line_num":  data["line_num"][i],
            "word_num":  data["word_num"][i],
            "left":      data["left"][i],
            "top":       data["top"][i],
            "width":     data["width"][i],
            "height":    data["height"][i],
            "text":      text,
        })

    if not words:
        log.warning("No text detected on this page.")
        return pd.DataFrame()

    df_words = pd.DataFrame(words)

    # Group words into lines using (block_num, par_num, line_num)
    line_groups = df_words.groupby(
        ["block_num", "par_num", "line_num"], sort=False
    )

    lines = []
    for _, grp in line_groups:
        grp_sorted = grp.sort_values("left")
        line_text = " ".join(grp_sorted["text"].tolist())
        avg_top = grp_sorted["top"].mean()
        lines.append({"top": avg_top, "text": line_text})

    lines_df = pd.DataFrame(lines).sort_values("top").reset_index(drop=True)

    # Split each line into columns using whitespace clustering
    rows = [split_line_into_columns(row["text"]) for _, row in lines_df.iterrows()]

    # Normalise column count
    max_cols = max(len(r) for r in rows) if rows else 0
    for r in rows:
        while len(r) < max_cols:
            r.append("")

    result_df = pd.DataFrame(rows)
    result_df = clean_dataframe(result_df)
    return result_df


def split_line_into_columns(line: str) -> list:
    """
    Split a line of text into columns.
    Uses 2+ consecutive spaces as a column separator.
    """
    # Replace 2+ spaces with a tab, then split on tab
    normalised = re.sub(r"  +", "\t", line.strip())
    parts = [p.strip() for p in normalised.split("\t")]
    return [p for p in parts if p != ""] or [""]


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Remove completely empty rows and columns."""
    df = df.replace("", np.nan)
    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")
    df = df.fillna("")
    df = df.reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Excel writing helpers
# ---------------------------------------------------------------------------

HEADER_FILL   = PatternFill("solid", fgColor="2F5496")
HEADER_FONT   = Font(bold=True, color="FFFFFF", size=11)
ODD_ROW_FILL  = PatternFill("solid", fgColor="DCE6F1")
EVEN_ROW_FILL = PatternFill("solid", fgColor="FFFFFF")
BORDER_SIDE   = Side(style="thin", color="B8CCE4")
CELL_BORDER   = Border(
    left=BORDER_SIDE, right=BORDER_SIDE,
    top=BORDER_SIDE,  bottom=BORDER_SIDE,
)
CENTER_ALIGN  = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT_ALIGN    = Alignment(horizontal="left",   vertical="center", wrap_text=True)


def write_dataframe_to_sheet(ws, df: pd.DataFrame, sheet_title: str):
    """Write a DataFrame to an openpyxl worksheet with nice formatting."""
    if df.empty:
        ws.append(["(No data detected on this page)"])
        return

    # --- Header row (use column indices as headers if no header row) ---
    headers = [f"Column {i+1}" for i in range(len(df.columns))]

    # Heuristic: if the first row looks like a header (mostly non-numeric),
    # promote it.
    first_row = df.iloc[0].tolist()
    numeric_count = sum(
        1 for v in first_row
        if re.match(r"^-?\d+([.,]\d+)?$", str(v).strip())
    )
    if numeric_count < len(first_row) / 2:
        headers = [str(v) for v in first_row]
        df = df.iloc[1:].reset_index(drop=True)

    # Write header
    ws.append(headers)
    header_row_idx = ws.max_row
    for col_idx, _ in enumerate(headers, start=1):
        cell = ws.cell(row=header_row_idx, column=col_idx)
        cell.fill   = HEADER_FILL
        cell.font   = HEADER_FONT
        cell.border = CELL_BORDER
        cell.alignment = CENTER_ALIGN

    # Write data rows
    for row_num, (_, row) in enumerate(df.iterrows(), start=1):
        ws.append(row.tolist())
        fill = ODD_ROW_FILL if row_num % 2 == 1 else EVEN_ROW_FILL
        excel_row = ws.max_row
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=excel_row, column=col_idx)
            cell.fill      = fill
            cell.border    = CELL_BORDER
            cell.alignment = LEFT_ALIGN

    # Auto-fit column widths
    for col_idx, col_cells in enumerate(ws.iter_cols(min_row=1), start=1):
        max_len = 0
        for cell in col_cells:
            try:
                cell_len = max(len(line) for line in str(cell.value).split("\n"))
            except Exception:
                cell_len = 0
            max_len = max(max_len, cell_len)
        adjusted = min(max_len + 4, 60)
        ws.column_dimensions[get_column_letter(col_idx)].width = adjusted

    # Freeze the header row
    ws.freeze_panes = ws.cell(row=2, column=1)

    # Add auto-filter
    ws.auto_filter.ref = ws.dimensions


# ---------------------------------------------------------------------------
# Main conversion function
# ---------------------------------------------------------------------------

def pdf_to_excel(
    pdf_path: str,
    output_path: str | None = None,
    dpi: int = 300,
    lang: str = "eng",
    pages: list[int] | None = None,
) -> str:
    """
    Convert a scanned PDF with tables to an Excel file.

    Parameters
    ----------
    pdf_path   : Path to the input PDF file.
    output_path: Path for the output Excel file. Defaults to same
                 directory as the PDF with .xlsx extension.
    dpi        : Resolution for PDF-to-image conversion (default 300).
    lang       : Tesseract language code(s), e.g. "eng", "ind", "eng+ind".
    pages      : List of 1-based page numbers to process. None = all pages.

    Returns
    -------
    Path to the generated Excel file.
    """
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if output_path is None:
        output_path = pdf_path.with_suffix(".xlsx")
    output_path = Path(output_path)

    log.info("Converting PDF → images  (DPI=%d) …", dpi)
    pil_images = convert_from_path(str(pdf_path), dpi=dpi)
    log.info("Total pages: %d", len(pil_images))

    # Filter pages if requested
    if pages:
        selected = []
        for p in pages:
            if 1 <= p <= len(pil_images):
                selected.append((p, pil_images[p - 1]))
            else:
                log.warning("Page %d out of range, skipping.", p)
    else:
        selected = list(enumerate(pil_images, start=1))

    wb = Workbook()
    wb.remove(wb.active)   # remove default empty sheet

    for page_num, pil_img in selected:
        log.info("Processing page %d …", page_num)

        # Pre-process
        processed = preprocess_image(pil_img)

        # Try to crop to table region
        region = detect_table_region(processed)
        if region:
            x, y, w, h = region
            log.info("  Table region detected: x=%d y=%d w=%d h=%d", x, y, w, h)
            cropped = processed[y:y+h, x:x+w]
        else:
            log.info("  No table region detected, using full page.")
            cropped = processed

        # OCR
        global TESSERACT_CONFIG
        TESSERACT_CONFIG = (
            f"--oem 3 --psm 6 -l {lang} "
            "-c preserve_interword_spaces=1"
        )
        df = ocr_image_to_dataframe(cropped)

        # Write to Excel sheet
        sheet_name = f"Page {page_num}"
        ws = wb.create_sheet(title=sheet_name)
        write_dataframe_to_sheet(ws, df, sheet_name)
        log.info("  → Sheet '%s' written (%d rows × %d cols)",
                 sheet_name, len(df), len(df.columns) if not df.empty else 0)

    wb.save(str(output_path))
    log.info("Excel file saved: %s", output_path)
    return str(output_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a scanned PDF with tables to a clean Excel file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pdf_table_to_excel.py invoice.pdf
  python pdf_table_to_excel.py report.pdf -o output.xlsx --dpi 400
  python pdf_table_to_excel.py data.pdf --lang ind --pages 1 3 5
        """,
    )
    parser.add_argument("pdf", help="Path to the input PDF file")
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output Excel file path (default: same name as PDF with .xlsx)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for PDF rendering (default: 300; higher = better OCR but slower)",
    )
    parser.add_argument(
        "--lang",
        default="eng",
        help=(
            "Tesseract language code(s). "
            "Use 'ind' for Indonesian, 'eng+ind' for both. "
            "(default: eng)"
        ),
    )
    parser.add_argument(
        "--pages",
        nargs="+",
        type=int,
        default=None,
        metavar="N",
        help="Specific page numbers to process (1-based). Default: all pages.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        result = pdf_to_excel(
            pdf_path=args.pdf,
            output_path=args.output,
            dpi=args.dpi,
            lang=args.lang,
            pages=args.pages,
        )
        print(f"\n✅  Done! Excel file saved to:\n   {result}")
    except FileNotFoundError as e:
        log.error(str(e))
        sys.exit(1)
    except Exception as e:
        log.exception("Unexpected error: %s", e)
        sys.exit(1)
