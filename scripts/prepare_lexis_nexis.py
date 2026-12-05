"""Read LexisNexis DOCX exports, flag parsing problems and audit the corpus.

Usage: python prepare_lexis_nexis.py /path/to/articles.zip
       python prepare_lexis_nexis.py /path/to/articles.zip --output-dir /path/to/processed
Dependencies: pandas, python-docx. Original files are never modified.
"""
import argparse
import hashlib
import re
import unicodedata
from datetime import date
from pathlib import Path, PurePosixPath
from io import BytesIO
from zipfile import ZipFile
from collections import Counter

import pandas as pd
from docx import Document


MONTHS = {name: i for i, names in enumerate((
    'january gennaio', 'february febbraio', 'march marzo',
    'april aprile', 'may maggio', 'june giugno', 'july luglio',
    'august agosto', 'september settembre', 'october ottobre',
    'november novembre', 'december dicembre'
), 1) for name in names.split()}
WEEKDAYS = ('monday|tuesday|wednesday|thursday|friday|saturday|sunday|'
            'lunedi|martedi|mercoledi|giovedi|venerdi|sabato|domenica')
# Recognize only full, date-shaped lines; do not infer dates from article prose.
DATE_CORE = (r'\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{4}|'
             r'\d{1,2}\s+[a-z]+\s+\d{4}|[a-z]+\s+\d{1,2},?\s+\d{4}')
DATE_PATTERN = re.compile(
    rf'^(?:(?:{WEEKDAYS})[,]?\s+)?(?P<core>{DATE_CORE})'
    rf'(?:[,]?\s+(?:{WEEKDAYS}))?'
    r'(?:[,]?\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?'
    r'(?:\s+[a-z]{2,5})?)?$', re.I)
HEADER_FIELDS = {'section': 'Section', 'length': 'Word Count',
                 'byline': 'Byline', 'highlight': 'Highlight', 'dateline': 'Dateline'}
FOOTER_LABELS = {'load-date', 'language', 'publication-type', 'journal-code', 'journal code',
                 'subject', 'industry', 'company', 'geographic', 'person',
                 'organization', 'copyright', 'classification'}
METRICS = ['Actual Word Count', 'Character Count',
           'Character Count No Whitespace', 'Body Line Count']


def normalize(text):
    """Normalize Unicode and whitespace for comparison, not for stored text."""
    return ' '.join(unicodedata.normalize('NFC', text).split())


def date_text(text):
    """Normalize accents only for date parsing (e.g. Giovedì)."""
    text = unicodedata.normalize('NFKD', text.replace('\u200b', ''))
    return ' '.join(''.join(c for c in text if not unicodedata.combining(c))
                    .casefold().split())


def parse_date(raw):
    """Parse recognized Italian/English dates; refuse ambiguous numeric dates."""
    match = DATE_PATTERN.fullmatch(date_text(raw))
    if not match:
        return pd.NaT, 'unsupported'
    core = match['core']
    try:
        if re.fullmatch(r'\d{4}-\d{2}-\d{2}', core):
            year, month, day = map(int, core.split('-'))
        elif re.fullmatch(r'\d{1,2}[/-]\d{1,2}[/-]\d{4}', core):
            a, b, year = map(int, re.split(r'[/-]', core))
            if 1 <= a <= 12 and 1 <= b <= 12 and a != b:
                return pd.NaT, 'ambiguous'
            day, month = (b, a) if b > 12 else (a, b)
        elif core[0].isdigit():
            day, name, year = core.split()
            day, month, year = int(day), MONTHS.get(name), int(year)
        else:
            name, day, year = core.replace(',', '').split()
            day, month, year = int(day), MONTHS.get(name), int(year)
        if month is None:
            return pd.NaT, 'unsupported'
        return pd.Timestamp(date(year, month, day)), 'parsed'
    except (ValueError, OverflowError):
        return pd.NaT, 'invalid'


def select_date(values):
    """Repeated equivalent dates are fine; conflicting candidates are not."""
    values = list(dict.fromkeys(v.strip() for v in values if v.strip()))
    if not values:
        return None, pd.NaT, 'missing'
    parsed = [parse_date(v) for v in values]
    raw = ' | '.join(values)
    if len(values) == 1:
        return raw, *parsed[0]
    if all(status == 'parsed' for _, status in parsed):
        if len({dt for dt, _ in parsed}) == 1:
            return raw, parsed[0][0], 'parsed'
    return raw, pd.NaT, 'conflicting_candidates'


def read_lines(data):
    """Read DOCX bytes in memory; flag structures not extracted."""
    doc = Document(BytesIO(data))
    issues = []
    if doc.tables:
        issues.append('docx_contains_tables')
    if doc.element.xpath('.//w:txbxContent | .//w:ins | .//w:del'):
        issues.append('docx_contains_textbox_or_tracked_changes')
    return [line for p in doc.paragraphs for line in p.text.splitlines()], issues


def label_value(line):
    label, sep, value = line.partition(':')
    return (label.strip().casefold(), value.strip()) if sep else ('', '')


def is_footer_field(line):
    return label_value(line)[0] in FOOTER_LABELS or line.casefold() == 'classification'


def parse_article(raw_lines):
    """Parse one article; quarantine ambiguous boundaries rather than guess."""
    lines = [line.strip() for line in raw_lines if line.strip()]
    result = {key: None for key in ['Title', 'Publisher', *HEADER_FIELDS.values(),
                                    'Body', 'Unparsed Header', 'Footer', 'Copyright', 'Edition']}
    issues, load_dates, pub_dates = [], [], []
    body_markers = [i for i, line in enumerate(lines) if line.casefold() == 'body']
    end_markers = [i for i, line in enumerate(lines) if line.casefold() == 'end of document']
    body_status = 'parsed'
    if (not body_markers and not end_markers
            and any(re.fullmatch(r'Documents \(\d+\)', line, re.I) for line in lines[:10])
            and any(line.casefold().startswith('search terms:') for line in lines[:10])):
        result['Body Status'] = 'non_article'
        return result, ['download_manifest']
    if len(body_markers) != 1 or len(end_markers) > 1:
        issues.append('missing_body_marker' if not body_markers else 'ambiguous_document_boundaries')
        body_status = 'missing' if not body_markers else 'review'
    if end_markers and (not body_markers or end_markers[0] != len(lines) - 1
                        or end_markers[0] < body_markers[0]):
        issues.append('unexpected_end_marker')
        body_status = 'review'
    if not end_markers:
        issues.append('missing_end_marker')
        if body_status == 'parsed':
            body_status = 'review'

    # Header metadata must occur before the first Body marker.
    header = lines[:body_markers[0]] if body_markers else lines
    if header:
        result['Title'] = header[0]
    start = 2
    if len(header) > 1:
        if header[1].casefold() == 'webnews - italian':
            start = 3
            if len(header) > 2 and not DATE_PATTERN.fullmatch(date_text(header[2])) and ':' not in header[2]:
                result['Publisher'] = header[2]
            else:
                start = 2
                issues.append('webnews_publisher_uncertain')
        elif DATE_PATTERN.fullmatch(date_text(header[1])) or label_value(header[1])[0] in (*HEADER_FIELDS, 'load-date', 'publication date', 'publication-date'):
            start = 1
        else:
            result['Publisher'] = header[1]
    unparsed = []
    for line in header[start:]:
        label, value = label_value(line)
        if label == 'load-date':
            load_dates.append(value)
        elif label in ('publication date', 'publication-date'):
            pub_dates.append(value)
        elif DATE_PATTERN.fullmatch(date_text(line)):
            pub_dates.append(line)
        elif re.match(r'^(?:©\s*)?copyright\b|^Distributed by Newscom, LLC All Rights Reserved$', line, re.I):
            result['Copyright'] = line
        elif re.fullmatch(r'.+\s+Edizione', line, re.I):
            result['Edition'] = line
        elif label in HEADER_FIELDS:
            key = HEADER_FIELDS[label]
            if result[key] is not None and result[key] != value:
                issues.append('repeated_' + label)
                unparsed.append(line)
                continue
            result[key] = value
        else:
            unparsed.append(line)
    result['Unparsed Header'] = '\n'.join(unparsed) or None
    if unparsed:
        issues.append('unparsed_header')

    # No body is assigned if there is evidence of multiple documents.
    if len(body_markers) == 1 and len(end_markers) <= 1 and 'unexpected_end_marker' not in issues:
        body = lines[body_markers[0] + 1: end_markers[0] if end_markers else len(lines)]
        # Require corroborating metadata before accepting a Classification boundary.
        markers = [i for i, line in enumerate(body) if line.casefold() == 'classification']
        footer = []
        if len(markers) == 1:
            i = markers[0]
            candidate = body[i:]
            labels = {label_value(line)[0] for line in candidate[1:]}
            if {'language', 'publication-type', 'load-date'} <= labels:
                body, footer = body[:i], candidate
            else:
                issues.append('unconfirmed_classification_footer')
                body_status = 'review'
        elif len(markers) > 1:
            issues.append('multiple_classification_markers')
            body_status = 'review'
        else:
            # Support simpler exports without a Classification block.
            while body and is_footer_field(body[-1]):
                footer.insert(0, body.pop())
            if not footer or not any(label_value(line)[0] == 'load-date' for line in footer):
                issues.append('unconfirmed_footer')
                body_status = 'review'
        for line in footer:
            label, value = label_value(line)
            if label == 'load-date':
                load_dates.append(value)
        result['Footer'] = '\n'.join(footer) or None
        if any(is_footer_field(line) for line in body):
            issues.append('possible_footer_inside_body')
            body_status = 'review'
        result['Body'] = '\n'.join(body) or None
        if not result['Body']:
            issues.append('empty_body')
            body_status = 'missing'

    for prefix, candidates in [('Load Date', load_dates), ('Publication Date', pub_dates)]:
        raw, value, status = select_date(candidates)
        result.update({prefix: value, prefix + ' Raw': raw, prefix + ' Status': status})
        if status != 'parsed':
            issues.append(prefix.lower().replace(' ', '_') + '_' + status)
    for key in ('Title', 'Publisher'):
        if not result[key]:
            issues.append('missing_' + key.lower())
    if result['Word Count'] is not None:
        match = re.fullmatch(r'([\d,]+)\s+words?', result['Word Count'], re.I)
        if match and re.fullmatch(r'\d+|\d{1,3}(?:,\d{3})+', match[1]):
            result['Word Count'] = int(match[1].replace(',', ''))
        else:
            issues.append('invalid_reported_word_count')
            result['Word Count'] = None
    result['Body Status'] = body_status
    return result, issues


def build_dataset(zip_path):
    """Read DOCX members directly, including repeated internal filenames."""
    zip_path = Path(zip_path).expanduser().resolve()
    records = []
    with ZipFile(zip_path) as archive:
        members = [m for m in archive.infolist()
                   if not m.is_dir()
                   and PurePosixPath(m.filename).suffix.lower() == '.docx'
                   and '__MACOSX' not in PurePosixPath(m.filename).parts
                   and not PurePosixPath(m.filename).name.startswith(('~$', '._'))]
        if not members:
            raise ValueError(f'No DOCX files found in {zip_path}')
        members.sort(key=lambda m: (m.filename, m.header_offset))
        totals = Counter(m.filename for m in members)
        seen = Counter()
        for member in members:
            relative = member.filename
            seen[relative] += 1
            occurrence = seen[relative]
            member_issues = ['duplicate_archive_path'] if totals[relative] > 1 else []
            record = {'filename': PurePosixPath(relative).name,
                      'Source Archive': zip_path.name, 'Source Path': relative,
                      'Archive Occurrence': occurrence,
                      'Article ID': hashlib.sha256(
                          f'{relative}\0{occurrence}'.encode()).hexdigest()}
            try:
                lines, read_issues = read_lines(archive.read(member))
                article, issues = parse_article(lines)
                record.update(article)
                issues = member_issues + read_issues + issues
                if read_issues and record['Body Status'] == 'parsed':
                    record['Body Status'] = 'review'
                body = record['Body']
                if body:
                    count = len(body.split())
                    record.update({'Actual Word Count': count, 'Character Count': len(body),
                                   'Character Count No Whitespace': sum(not c.isspace() for c in body),
                                   'Body Line Count': len(body.splitlines()),
                                   'Body Hash': hashlib.sha256(normalize(body).encode()).hexdigest()})
                    reported = record['Word Count']
                    if reported is not None and abs(count - reported) > max(10, .1 * reported):
                        issues.append('word_count_mismatch')
                        # Counting conventions differ; do not reject a structurally valid body.
                record['Issues'] = '; '.join(dict.fromkeys(issues))
            except Exception as exc:
                # Catch at the file boundary so a damaged input cannot stop the corpus.
                record.update({'Body Status': 'failed', 'Issues': '; '.join(member_issues + ['file_error']),
                               'Error': f'{type(exc).__name__}: {exc}'})
            records.append(record)
    df = pd.DataFrame(records)
    # Ensure columns exist even if all inputs failed or all bodies are empty.
    for col in ['Title', 'Publisher', 'Section', 'Word Count', 'Byline', 'Highlight',
                'Body', 'Body Hash', 'Unparsed Header', 'Footer', 'Error', *METRICS,
                'Load Date', 'Publication Date', 'Load Date Raw', 'Publication Date Raw',
                'Load Date Status', 'Publication Date Status']:
        if col not in df:
            df[col] = None
    for col in ['Publication Date', 'Load Date']:
        df[col] = pd.to_datetime(df[col], errors='coerce')
    for col in ['Word Count', *METRICS]:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('Int64')
    df['Word Count Difference'] = df['Actual Word Count'] - df['Word Count']

    # Candidate duplicates include review bodies, but not missing/failed bodies.
    candidate = df['Body Hash'].notna()
    df['Candidate Duplicate Body'] = False
    df.loc[candidate, 'Candidate Duplicate Body'] = df.loc[candidate].duplicated('Body Hash', keep=False)
    # Only structurally parsed bodies enter definitive duplicate flags.
    valid = df['Body Status'].eq('parsed') & df['Body Hash'].notna()
    df['Duplicate Body'] = False
    # Mark redundant copies within the eligible subset (not among review rows).
    df.loc[valid, 'Duplicate Body'] = df.loc[valid].duplicated('Body Hash', keep=False)
    df['Redundant Body'] = False
    df.loc[valid, 'Redundant Body'] = df.loc[valid].duplicated('Body Hash')
    # Same body + title + publisher + publication date = probable repeated record.
    keys = ['Title', 'Publisher', 'Publication Date', 'Body Hash']
    complete = valid & df[keys].notna().all(axis=1)
    df['Duplicate Article'] = False
    df['Redundant Article'] = False
    df.loc[complete, 'Duplicate Article'] = df.loc[complete].duplicated(keys, keep=False)
    df.loc[complete, 'Redundant Article'] = df.loc[complete].duplicated(keys)
    return df


def summarize(df):
    """Compute date coverage and body statistics without deleting any input."""
    valid = df.loc[df['Body Status'].eq('parsed')]
    unique = valid.loc[~valid['Redundant Body']]
    dates = valid['Publication Date']
    articles = df.loc[~df['Body Status'].eq('non_article')]
    summary = pd.Series({
        'Input files': len(df),
        'Download manifests (not articles)': df['Body Status'].eq('non_article').sum(),
        'Article candidates': len(articles),
        'Parsed bodies': len(valid),
        'Bodies requiring review': df['Body Status'].eq('review').sum(),
        'Missing bodies': df['Body Status'].eq('missing').sum(),
        'Failed files': df['Body Status'].eq('failed').sum(),
        'Publication start date': dates.min(), 'Publication end date': dates.max(),
        'Missing/unresolved publication dates (parsed bodies)': dates.isna().sum(),
        'Missing/unresolved publication dates (article candidates)': articles['Publication Date'].isna().sum(),
        'Load start date': df['Load Date'].min(), 'Load end date': df['Load Date'].max(),
        'Missing/unresolved load dates (article candidates)': articles['Load Date'].isna().sum(),
        'Candidate duplicate body records (including review)': df['Candidate Duplicate Body'].sum(),
        'Duplicate body records': df['Duplicate Body'].sum(),
        'Redundant body copies': df['Redundant Body'].sum(),
        'Duplicate article records': df['Duplicate Article'].sum(),
        'Redundant article copies': df['Redundant Article'].sum(),
        'Unique parsed bodies': len(unique),
        'Total parsed body words': valid['Actual Word Count'].sum(),
        'Total parsed body characters': valid['Character Count'].sum(),
        'Unique parsed body characters': unique['Character Count'].sum(),
        'Word count discrepancy warnings': df['Issues'].str.contains('word_count_mismatch', na=False).sum(),
        'Files with issues': df['Issues'].fillna('').ne('').sum(),
    }, name='Value')
    stats = valid[METRICS].describe(percentiles=[.05, .25, .5, .75, .95, .99]).T
    stats['total'] = valid[METRICS].sum()
    return summary, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip_path', type=Path, help='ZIP containing LexisNexis DOCX exports')
    parser.add_argument('--output-dir', type=Path, help='Defaults to <archive stem>_processed beside the ZIP')
    args = parser.parse_args()
    df = build_dataset(args.zip_path)
    summary, stats = summarize(df)
    output = args.output_dir or args.zip_path.with_name(args.zip_path.stem + '_processed')
    output.mkdir(parents=True, exist_ok=True)
    # Never overwrite the source archive, even if it has an unusual extension.
    for name in ('ln_articles.csv.gz', 'audit.csv', 'summary.csv', 'length_statistics.csv'):
        if (output / name).resolve() == args.zip_path.resolve():
            raise ValueError('Output would overwrite source ZIP')
    df.loc[~df['Body Status'].eq('non_article')].to_csv(
        output / 'ln_articles.csv.gz', index=False, compression='gzip')
    audit = df.loc[df['Issues'].ne('') | df['Candidate Duplicate Body'] | df['Duplicate Article']]
    audit.drop(columns=['Body'], errors='ignore').to_csv(output / 'audit.csv', index=False)
    summary.to_csv(output / 'summary.csv', header=True)
    stats.to_csv(output / 'length_statistics.csv')
    print(summary.to_string())
    print('\nLength statistics (parsed bodies only):\n', stats.round(2).to_string())
    print(f'\nSaved results to {output}')


if __name__ == '__main__':
    main()
