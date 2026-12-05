"""This script contains code for preparing the lexis-nexis data downloaded from the database."""

# %%
import argparse
import datetime
import os
import re
import pandas as pd
from docx import Document
from pathlib import Path
from unidecode import unidecode

#%%
MONTH_MAP_IT = {
    "Gennaio": "January", "Febbraio": "February", "Marzo": "March",
    "Aprile": "April", "Maggio": "May", "Giugno": "June",
    "Luglio": "July", "Agosto": "August", "Settembre": "September",
    "Ottobre": "October", "Novembre": "November", "Dicembre": "December",
}

WEEKDAYS_IT = [
    "Lunedì", "Martedì", "Mercoledì",
    "Giovedì", "Venerdì", "Sabato", "Domenica"
]

def clean_lexis_date(raw):
    """Normalize English + Italian LexisNexis date formats."""
    if not raw or not isinstance(raw, str):
        return None

    # Remove weird spaces
    raw = raw.replace("\xa0", " ").replace("\u200b", "").strip()

    # Remove Italian weekday at end
    for wd in WEEKDAYS_IT:
        raw = re.sub(rf"\s*{wd}$", "", raw, flags=re.IGNORECASE).strip()

    # Replace Italian month with English equivalent
    for it, en in MONTH_MAP_IT.items():
        raw = re.sub(it, en, raw, flags=re.IGNORECASE)

    # Remove accents (Venerdì → Venerdi)
    raw = unidecode(raw)

    return raw.strip()

def robust_parse_date(date_str):
    if pd.isna(date_str):
        return pd.NaT

    # Normalize unicode
    s = (
        str(date_str)
        .replace("\xa0", " ")
        .replace("\u200b", "")
        .strip()
    )

    # Remove weekday if still present
    # "24 August 2024 Saturday" → "24 August 2024"
    s = re.sub(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)$", "", s, flags=re.IGNORECASE).strip()

    # Try direct pandas parse
    dt = pd.to_datetime(s, errors="ignore")

    if isinstance(dt, pd.Timestamp):
        return dt

    # Fallback: tell pandas dayfirst format
    try:
        return pd.to_datetime(s, dayfirst=True)
    except:
        return pd.NaT


def docx_to_txt(folder_path):
    # Check if the folder exists
    if not os.path.exists(folder_path):
        print(f"The folder '{folder_path}' does not exist.")
        return

    # Gather all .docx files in the folder
    docx_files = [f for f in os.listdir(folder_path) if f.endswith(".DOCX")]

    # Check if there are any .docx files in the folder
    if not docx_files:
        print("No .docx files found in the folder.")
        return

    # Loop through all .docx files and convert them to .txt
    for filename in docx_files:
        docx_path = os.path.join(folder_path, filename)
        txt_path = os.path.join(folder_path, f"{os.path.splitext(filename)[0]}.txt")

        # Read the .docx file
        doc = Document(docx_path)
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])

        # Write the text to a .txt file
        with open(txt_path, "w", encoding="utf-8") as txt_file:
            txt_file.write(text)

        print(f"Converted '{filename}' to '{os.path.basename(txt_path)}'.")

# Function to extract data from each file
def extract_article_data(filepath):
    filename = os.path.basename(filepath)

    with open(filepath, "r", encoding="utf-8") as file:
        return extract_legacy_lines(file, filename)


def extract_legacy_lines(raw_lines, filename):
    # Regex to detect Italian style dates like:
    # "19 Settembre 2024 Giovedì"
    italian_date_pattern = re.compile(
        r"^\d{1,2}\s+[A-Za-zÀ-ÿ]+\s+\d{4}(?:\s+[A-Za-zÀ-ÿ]+)?$"
    )

    # Remove blank lines
    lines = [line.strip() for line in raw_lines if line.strip()]

    # Initialize fields
    title = publisher = section = length = byline = highlight = None
    load_date_raw = None
    body = None

    # Regex patterns for metadata
    section_pattern = re.compile(r"^Section:\s*(.*)")
    length_pattern = re.compile(r"^Length:\s*(\d+)\s*words")
    byline_pattern = re.compile(r"^Byline:\s*(.*)")
    highlight_pattern = re.compile(r"^Highlight:\s*(.*)")
    load_date_pattern = re.compile(r"^Load-Date:\s*(.*)")

    # First lines: title + publisher
    if len(lines) > 0:
        title = lines[0]
    if len(lines) > 1:
        publisher = lines[1]

    body_started = False
    body_lines = []

    # Process the rest of the file
    for line in lines[2:]:
        # 1. Standard Lexis Nexis format: "Load-Date: June 15, 2023"
        if m := load_date_pattern.match(line):
            load_date_raw = m.group(1).strip()
            body_started = False
            continue

        # 2. Italian WebNews format: "19 Settembre 2024 Giovedì"
        if load_date_raw is None and italian_date_pattern.match(line):
            load_date_raw = line.strip()
            continue

        # Section
        if m := section_pattern.match(line):
            section = m.group(1)
            continue

        # Length
        if m := length_pattern.match(line):
            length = m.group(1)
            continue

        # Byline
        if m := byline_pattern.match(line):
            byline = m.group(1)
            continue

        # Highlight
        if m := highlight_pattern.match(line):
            highlight = m.group(1)
            continue

        # Start of article body
        if line == "Body":
            body_started = True
            continue

        # Collect body text
        if body_started:
            body_lines.append(line)

    # Finalize body
    body = " ".join(body_lines).strip() if body_lines else None

    # Clean the extracted date (Italian → English)
    load_date_clean = clean_lexis_date(load_date_raw)

    return {
        "filename": filename,
        "Title": title,
        "Publisher": publisher,
        "Section": section,
        "Word Count": length,
        "Byline": byline,
        "Highlight": highlight,
        "Body": body,
        "Load Date Raw": load_date_raw,
        "Load Date Clean": load_date_clean,
    }



ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FOLDER = ROOT / "data/lexis_nexis/new_data"
LEGACY_OUTPUT = "ln_articles_new.csv.gz"
CORRECTED_OUTPUT = "ln_articles_corrected.csv.gz"
LEGACY_COLUMNS = [
    "filename", "Title", "Publisher", "Section", "Word Count", "Byline",
    "Highlight", "Body", "Load Date",
]
CORRECTED_COLUMNS = LEGACY_COLUMNS + [
    "Load Date Raw", "Load Date Status", "Publication Date Candidate",
    "Publication Date Raw", "Publication Date Status",
]
AUDIT_COLUMNS = [
    "filename", "outcome", "issues", "error", "legacy_date_raw",
    "load_date_raw", "load_date_status", "publication_date_raw",
    "publication_date_status", "legacy_outcome", "comparison",
]

MONTHS_EN = {
    name.lower(): number for number, name in enumerate(
        ("January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"), 1
    )
}
HEADER_DATE = re.compile(
    r"^(?:\d{1,2}\s+[A-Za-zÀ-ÿ]+\s+\d{4}"
    r"|[A-Za-z]+\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{4}-\d{2}-\d{2})"
    r"(?:\s+[A-Za-zÀ-ÿ]+)?(?:\s+\d{1,2}:\d{2}\s*(?:AM|PM)?"
    r"(?:\s+[A-Za-z]+)?)?$", re.IGNORECASE
)
DATE_SUFFIX = re.compile(
    r"\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
    r"(?:\s+\d{1,2}:\d{2}\s*(?:AM|PM)?(?:\s+[A-Za-z]+)?)?$",
    re.IGNORECASE,
)


def parse_checked_date(raw):
    """Parse only recognized, unambiguous date formats."""
    if not raw:
        return pd.NaT, "missing"
    value = DATE_SUFFIX.sub("", clean_lexis_date(raw)).strip()
    try:
        if match := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value):
            year, month, day = map(int, match.groups())
        elif match := re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", value):
            first, second, year = map(int, match.groups())
            if first <= 12 and second <= 12 and first != second:
                return pd.NaT, "ambiguous"
            day, month = (second, first) if second > 12 else (first, second)
        elif match := re.fullmatch(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", value):
            day, month_name, year = match.groups()
            day, year = int(day), int(year)
            month = MONTHS_EN.get(month_name.lower())
        elif match := re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})", value):
            month_name, day, year = match.groups()
            day, year = int(day), int(year)
            month = MONTHS_EN.get(month_name.lower())
        else:
            return pd.NaT, "unsupported"
        if month is None:
            return pd.NaT, "unsupported"
        return pd.Timestamp(datetime.date(year, month, day)), "parsed"
    except (ValueError, OverflowError):
        return pd.NaT, "invalid"


def select_date(candidates):
    if not candidates:
        return None, pd.NaT, "missing"
    if len(candidates) > 1:
        return " | ".join(candidates), pd.NaT, "multiple"
    value, status = parse_checked_date(candidates[0])
    return candidates[0], value, status


def extract_corrected_lines(raw_lines, filename):
    """Extract observed header and footer structures without guessing body boundaries."""
    lines = [line.strip() for line in raw_lines if line.strip()]
    title = lines[0] if lines else None
    publisher = lines[1] if len(lines) > 1 else None
    header_start = 2
    if publisher == "WebNews - Italian" and len(lines) > 2:
        publisher = lines[2]
        header_start = 3

    body_index = next((i for i in range(header_start, len(lines))
                       if lines[i] == "Body"), len(lines))
    header = lines[header_start:body_index]
    body_lines = lines[body_index + 1:] if body_index < len(lines) else []
    load_dates = []
    if body_lines and body_lines[-1] == "End of Document":
        body_lines.pop()
        if body_lines and body_lines[-1].startswith("Load-Date:"):
            load_dates.append(body_lines.pop().split(":", 1)[1].strip())

    metadata = {"Section": None, "Word Count": None, "Byline": None, "Highlight": None}
    publication_dates = []
    patterns = (
        ("Section", re.compile(r"^Section:\s*(.*)")),
        ("Word Count", re.compile(r"^Length:\s*(\d+)\s*words")),
        ("Byline", re.compile(r"^Byline:\s*(.*)")),
        ("Highlight", re.compile(r"^Highlight:\s*(.*)")),
    )
    for line in header:
        if line.startswith("Load-Date:"):
            load_dates.append(line.split(":", 1)[1].strip())
        elif HEADER_DATE.fullmatch(line):
            publication_dates.append(line)
        else:
            for name, pattern in patterns:
                if match := pattern.match(line):
                    metadata[name] = match.group(1)
                    break

    load_raw, load_date, load_status = select_date(load_dates)
    publication_raw, publication_date, publication_status = select_date(publication_dates)
    return {
        "filename": filename, "Title": title, "Publisher": publisher,
        **metadata, "Body": " ".join(body_lines).strip() or None,
        "Load Date": load_date, "Load Date Raw": load_raw,
        "Load Date Status": load_status,
        "Publication Date Candidate": publication_date,
        "Publication Date Raw": publication_raw,
        "Publication Date Status": publication_status,
    }


def process_folder(folder_path, mode, audit_path=None):
    """Build the selected dataframe and, optionally, one audit row per input."""
    data = []
    audit = []
    filenames = [name for name in os.listdir(folder_path) if name.endswith(".txt")]
    if not filenames:
        raise ValueError(f"No .txt files found in '{folder_path}'.")

    for filename in filenames:
        try:
            with open(folder_path / filename, "r", encoding="utf-8") as file:
                lines = file.readlines()
        except (OSError, UnicodeError) as error:
            print(f"Error processing file {filename}: {error}")
            audit.append({"filename": filename, "outcome": "failed", "error": str(error)})
            continue

        legacy = extract_legacy_lines(lines, filename) if mode == "legacy" or audit_path else None
        corrected = extract_corrected_lines(lines, filename) if mode == "corrected" or audit_path else None
        issues = []
        legacy_date = robust_parse_date(legacy["Load Date Clean"]) if legacy else pd.NaT
        if mode == "legacy":
            included = pd.notna(legacy_date)
            if included:
                data.append({**{key: legacy[key] for key in LEGACY_COLUMNS[:-1]},
                             "Load Date": legacy_date})
            else:
                issues.append("legacy_missing_or_invalid_date")
            body = legacy["Body"]
        else:
            included = True
            data.append(corrected)
            body = corrected["Body"]
        if not body:
            issues.append("missing_body")
        selected = legacy if mode == "legacy" else corrected
        for field in ("Title", "Publisher"):
            if not selected[field]:
                issues.append(f"missing_{field.lower()}")
        if corrected:
            for label, key in (("load_date", "Load Date Status"),
                               ("publication_date", "Publication Date Status")):
                if corrected[key] != "parsed":
                    issues.append(f"{label}_{corrected[key]}")
        if audit_path:
            comparison = []
            for field in ("Title", "Publisher", "Body"):
                if legacy[field] != corrected[field]:
                    comparison.append(f"{field.lower()}_changed")
            corrected_date = corrected["Load Date"]
            if (pd.isna(legacy_date) != pd.isna(corrected_date)
                    or (pd.notna(legacy_date) and pd.notna(corrected_date)
                        and legacy_date != corrected_date)):
                comparison.append("load_date_changed")
            audit.append({
                "filename": filename, "outcome": "included" if included else "excluded",
                "issues": ";".join(issues),
                "legacy_date_raw": legacy["Load Date Raw"],
                "load_date_raw": corrected["Load Date Raw"],
                "load_date_status": corrected["Load Date Status"],
                "publication_date_raw": corrected["Publication Date Raw"],
                "publication_date_status": corrected["Publication Date Status"],
                "legacy_outcome": "included" if pd.notna(legacy_date) else "excluded",
                "comparison": ";".join(comparison),
            })

    if audit_path:
        pd.DataFrame(audit, columns=AUDIT_COLUMNS).to_csv(audit_path, index=False)
        print(f"Audit: {len(filenames)} input files, {len(data)} included, "
              f"{sum(row['outcome'] == 'excluded' for row in audit)} excluded, "
              f"{sum(row['outcome'] == 'failed' for row in audit)} failed.")
    columns = LEGACY_COLUMNS if mode == "legacy" else CORRECTED_COLUMNS
    return pd.DataFrame(data, columns=columns)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert LexisNexis text exports to a CSV.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--mode", choices=("legacy", "corrected"), default="legacy")
    parser.add_argument("--output", type=Path, help="Output gzip CSV path.")
    parser.add_argument("--audit", type=Path, help="Optional per-file audit CSV path.")
    args = parser.parse_args(argv)

    folder_path = args.input_dir
    output = args.output or folder_path / (LEGACY_OUTPUT if args.mode == "legacy" else CORRECTED_OUTPUT)
    if args.mode == "corrected" and output.resolve() == (folder_path / LEGACY_OUTPUT).resolve():
        parser.error("Corrected output must not overwrite the legacy output.")
    if args.audit and args.audit.resolve() == output.resolve():
        parser.error("Audit and output paths must be different.")
    if args.audit and args.audit.resolve() == (folder_path / LEGACY_OUTPUT).resolve():
        parser.error("Audit must not overwrite the legacy output.")
    if folder_path.exists():
        sources = {path.resolve() for path in folder_path.iterdir()
                   if path.is_file() and path.suffix.lower() in (".txt", ".docx")}
        if any(path and path.resolve() in sources for path in (output, args.audit)):
            parser.error("Output and audit paths must not overwrite source files.")
    for path in (output, args.audit):
        if path and path.parent.resolve() == folder_path.resolve() and path.suffix == ".txt":
            parser.error("Output and audit paths must not overwrite input text files.")
    os.makedirs(folder_path, exist_ok=True)
    df = process_folder(folder_path, args.mode, args.audit)
    df.to_csv(output, index=False, compression="gzip")
    print(f"Wrote {len(df)} records to '{output}'.")


if __name__ == "__main__":
    main()
