from pathlib import Path
from io import BytesIO
from urllib.parse import urljoin, urlparse
import argparse
import json
import re
import sys
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


# Paths
ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = ROOT / "data" / "processed" / "02_mit_exploration" / "mit_course_navigation_features.csv"
OUT_CSV = ROOT / "data" / "processed" / "04_html_extraction" / "mit_course_extracted_sources_long.csv"
OUT_SUMMARY = ROOT / "data" / "processed" / "04_html_extraction" / "mit_course_extraction_sources_summary.csv"


# Feature columns in mit_course_navigation_features.csv
FEATURES = {
    "syllabus": "syllabus_url",
    "calendar": "calendar_url",
    "readings": "readings_url",
    "lecture_notes": "lecture_notes_url",
    "lecture_slides": "lecture_slides_url",
}

COURSE_COLUMNS_TO_KEEP = [
    "course_id",
    "course_title",
    "course_url",
    "topics",
    "level",
    "description",
    "course_features",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; MITCourseExtractor/2.0; +https://ocw.mit.edu/)"
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def safe_print(message: str) -> None:
    """Print progress without letting console encoding issues stop extraction."""
    try:
        print(message, flush=True)
    except (OSError, UnicodeEncodeError):
        safe_message = str(message).encode(
            sys.stdout.encoding or "utf-8",
            errors="replace",
        ).decode(sys.stdout.encoding or "utf-8", errors="replace")
        print(safe_message, flush=True)


def sanitize_text_for_utf8(text: str) -> str:
    """Replace invalid Unicode surrogates so pandas can write UTF-8 CSVs."""
    return text.encode("utf-8", errors="replace").decode("utf-8", errors="replace")


# Cleaning / extraction helpers
def clean_text(text: str) -> str:
    """Normalize whitespace without adding source labels or URLs to the text."""
    if not text:
        return ""
    text = sanitize_text_for_utf8(text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_pdf_url(url: str) -> bool:
    parsed_path = urlparse(url).path.lower()
    return parsed_path.endswith(".pdf")


def fetch_url(url: str, timeout: int) -> tuple[bytes | None, str, str]:
    """Return (content_bytes, content_type, error)."""
    try:
        response = SESSION.get(url, timeout=timeout)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        return response.content, content_type, ""
    except Exception as exc:
        return None, "", f"{type(exc).__name__}: {exc}"


def extract_html_text_from_bytes(content: bytes) -> str:
    html = content.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    # Remove page chrome and non-content elements.
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        tag.decompose()

    # Prefer main content if present.
    main = soup.find("main")
    if main is not None:
        text = main.get_text(" ", strip=True)
    else:
        text = soup.get_text(" ", strip=True)

    return clean_text(text)


def find_pdf_links_from_html(content: bytes, base_url: str, max_pdfs: int) -> list[str]:
    html = content.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    pdf_urls = []
    seen = set()

    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"])
        if is_pdf_url(href) and href not in seen:
            seen.add(href)
            pdf_urls.append(href)

        if len(pdf_urls) >= max_pdfs:
            break

    return pdf_urls


def extract_pdf_text_from_bytes(content: bytes, max_pages: int) -> tuple[str, int, str]:
    """Return (pdf_text, pages_read, error)."""
    try:
        reader = PdfReader(BytesIO(content))
        pages_text = []
        pages_read = min(len(reader.pages), max_pages)

        for i in range(pages_read):
            page_text = reader.pages[i].extract_text() or ""
            pages_text.append(page_text)

        return clean_text(" ".join(pages_text)), pages_read, ""
    except Exception as exc:
        return "", 0, f"{type(exc).__name__}: {exc}"


def extract_feature(feature_url: str, timeout: int, max_pdfs: int, max_pdf_pages: int, extract_pdfs: bool) -> dict:
    """
    Extract HTML text and PDF text separately.

    No source labels are inserted into html_text or pdf_text.
    PDF text is kept in pdf_text only.
    HTML text is kept in html_text only.
    """
    result = {
        "html_text": "",
        "html_text_length": 0,
        "pdf_text": "",
        "pdf_text_length": 0,
        "pdf_count": 0,
        "pdf_urls": "",
        "pdf_details_json": "[]",
        "html_status": "not_started",
        "pdf_status": "not_started",
        "html_error": "",
        "pdf_error": "",
    }

    if not isinstance(feature_url, str) or not feature_url.strip():
        result["html_status"] = "missing_feature_url"
        result["pdf_status"] = "missing_feature_url"
        return result

    feature_url = feature_url.strip()
    content, content_type, error = fetch_url(feature_url, timeout=timeout)

    if content is None:
        result["html_status"] = "fetch_error"
        result["html_error"] = error
        result["pdf_status"] = "skipped_fetch_error"
        result["pdf_error"] = error
        return result

    # Case 1: the feature URL itself is a PDF.
    if "application/pdf" in content_type or is_pdf_url(feature_url):
        result["html_status"] = "feature_url_is_pdf"

        if extract_pdfs:
            pdf_text, pages_read, pdf_error = extract_pdf_text_from_bytes(content, max_pages=max_pdf_pages)
            result["pdf_text"] = pdf_text
            result["pdf_text_length"] = len(pdf_text)
            result["pdf_count"] = 1
            result["pdf_urls"] = feature_url
            result["pdf_details_json"] = json.dumps([
                {
                    "url": feature_url,
                    "status": "ok" if pdf_text else "empty_or_failed",
                    "text_length": len(pdf_text),
                    "pages_read": pages_read,
                    "error": pdf_error,
                }
            ], ensure_ascii=False)
            result["pdf_status"] = "ok_pdf" if pdf_text else "empty_pdf"
            result["pdf_error"] = pdf_error
        else:
            result["pdf_status"] = "skipped_no_pdfs"

        return result

    # Case 2: the feature URL is HTML.
    html_text = extract_html_text_from_bytes(content)
    result["html_text"] = html_text
    result["html_text_length"] = len(html_text)
    result["html_status"] = "ok_html" if html_text else "empty_html"

    if not extract_pdfs:
        result["pdf_status"] = "skipped_no_pdfs"
        return result

    pdf_urls = find_pdf_links_from_html(content, base_url=feature_url, max_pdfs=max_pdfs)
    result["pdf_count"] = len(pdf_urls)
    result["pdf_urls"] = " | ".join(pdf_urls)

    if not pdf_urls:
        result["pdf_status"] = "no_pdf_links"
        return result

    pdf_text_parts = []
    pdf_details = []
    pdf_errors = []

    for pdf_url in pdf_urls:
        pdf_content, pdf_content_type, pdf_fetch_error = fetch_url(pdf_url, timeout=timeout)

        if pdf_content is None:
            pdf_details.append({
                "url": pdf_url,
                "status": "fetch_error",
                "text_length": 0,
                "pages_read": 0,
                "error": pdf_fetch_error,
            })
            pdf_errors.append(pdf_fetch_error)
            continue

        pdf_text, pages_read, pdf_extract_error = extract_pdf_text_from_bytes(
            pdf_content,
            max_pages=max_pdf_pages,
        )

        if pdf_text:
            # Keep the PDF source only in pdf_details_json / pdf_urls, not inside pdf_text.
            pdf_text_parts.append(pdf_text)

        pdf_details.append({
            "url": pdf_url,
            "status": "ok" if pdf_text else "empty_or_failed",
            "text_length": len(pdf_text),
            "pages_read": pages_read,
            "error": pdf_extract_error,
        })

        if pdf_extract_error:
            pdf_errors.append(pdf_extract_error)

    pdf_text = clean_text("\n\n".join(pdf_text_parts))
    result["pdf_text"] = pdf_text
    result["pdf_text_length"] = len(pdf_text)
    result["pdf_details_json"] = json.dumps(pdf_details, ensure_ascii=False)
    result["pdf_error"] = " | ".join(pdf_errors[:5])

    if pdf_text:
        result["pdf_status"] = "ok_pdf_links"
    else:
        result["pdf_status"] = "pdf_links_but_no_text"

    return result


# Resume/checkpoint helpers
def make_key(course_id, feature_type) -> tuple[str, str]:
    return str(course_id), str(feature_type)


def load_existing_output(overwrite: bool) -> tuple[list[dict], set[tuple[str, str]]]:
    if overwrite or not OUT_CSV.exists():
        return [], set()

    existing = pd.read_csv(OUT_CSV)
    rows = existing.to_dict("records")

    done_keys = set()
    if "course_id" in existing.columns and "feature_type" in existing.columns:
        for _, row in existing.iterrows():
            done_keys.add(make_key(row["course_id"], row["feature_type"]))

    return rows, done_keys


def save_outputs(rows: list[dict]) -> None:
    out_df = pd.DataFrame(rows)
    for col in out_df.columns:
        out_df[col] = out_df[col].map(
            lambda value: sanitize_text_for_utf8(value) if isinstance(value, str) else value
        )
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8")

    if not out_df.empty:
        summary = (
            out_df
            .groupby(["feature_type", "html_status", "pdf_status"], dropna=False)
            .agg(
                rows=("course_id", "count"),
                avg_html_text_length=("html_text_length", "mean"),
                avg_pdf_text_length=("pdf_text_length", "mean"),
                total_html_text_length=("html_text_length", "sum"),
                total_pdf_text_length=("pdf_text_length", "sum"),
                total_pdf_count=("pdf_count", "sum"),
            )
            .reset_index()
            .sort_values(["feature_type", "rows"], ascending=[True, False])
        )
        summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8")


# Main
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract MIT course feature HTML and PDF text into separate columns."
    )
    parser.add_argument("--overwrite", action="store_true", help="Delete previous output and start from zero.")
    parser.add_argument("--no-pdfs", action="store_true", help="Skip PDF extraction and extract HTML only.")
    parser.add_argument("--timeout", type=int, default=25, help="Request timeout in seconds.")
    parser.add_argument("--sleep", type=float, default=0.3, help="Sleep time between feature requests.")
    parser.add_argument("--max-pdfs", type=int, default=8, help="Maximum number of PDFs to read per feature page.")
    parser.add_argument("--max-pdf-pages", type=int, default=8, help="Maximum pages to read per PDF.")
    args = parser.parse_args()

    extract_pdfs = not args.no_pdfs

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

    courses = pd.read_csv(INPUT_CSV)
    rows, done_keys = load_existing_output(overwrite=args.overwrite)

    safe_print(f"Input courses: {len(courses)}")
    safe_print(f"Existing rows: {len(rows)}")
    safe_print(f"Existing completed course-feature keys: {len(done_keys)}")
    safe_print(f"PDF extraction: {'ON' if extract_pdfs else 'OFF'}")
    safe_print(f"Output: {OUT_CSV}")

    total_feature_jobs = len(courses) * len(FEATURES)
    processed_jobs = len(done_keys)

    for course_index, (_, course) in enumerate(courses.iterrows(), start=1):
        course_id = course.get("course_id", "")
        course_title = course.get("course_title", "")

        course_rows_added = 0

        for feature_type, feature_url_col in FEATURES.items():
            key = make_key(course_id, feature_type)
            if key in done_keys:
                continue

            feature_url = course.get(feature_url_col, "")

            safe_print(
                f"[{course_index}/{len(courses)}] "
                f"{course_title} | {feature_type}"
            )

            extracted = extract_feature(
                feature_url=feature_url,
                timeout=args.timeout,
                max_pdfs=args.max_pdfs,
                max_pdf_pages=args.max_pdf_pages,
                extract_pdfs=extract_pdfs,
            )

            row = {}
            for col in COURSE_COLUMNS_TO_KEEP:
                row[col] = course.get(col, "")

            row.update({
                "feature_type": feature_type,
                "feature_url": feature_url if isinstance(feature_url, str) else "",
            })
            row.update(extracted)

            rows.append(row)
            done_keys.add(key)
            processed_jobs += 1
            course_rows_added += 1

            time.sleep(args.sleep)

        # Save after every course that added rows. This makes the script resumable.
        if course_rows_added > 0:
            save_outputs(rows)
            safe_print(f"Checkpoint saved. Completed {processed_jobs}/{total_feature_jobs} course-feature rows.")

    save_outputs(rows)
    safe_print("Done.")
    safe_print(f"Rows written: {len(rows)}")
    safe_print(f"Output CSV: {OUT_CSV}")
    safe_print(f"Summary CSV: {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
