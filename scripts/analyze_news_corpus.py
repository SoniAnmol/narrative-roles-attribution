"""Audit and clean the original-language news corpus. No translation.

Usage: python scripts/analyze_news_corpus.py [--gnews PATH] [--near-duplicates]
Keep full audit and exclusions; export Italian, in-period, exact-deduplicated articles.
"""
from pathlib import Path
import argparse
import hashlib
import re
import unicodedata
from urllib.parse import urlsplit

import pandas as pd
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LN = ROOT / 'data/lexis_nexis/LN_new_processed/ln_articles.csv.gz'
DEFAULT_OUTPUT = ROOT / 'data/news_corpus/audit'

# %% Historical publisher names, used ONLY to recognize domain aliases
PUBLISHER_CATEGORY = {'la repubblica': 'national',
 'corriere della sera': 'national',
 'corriere': 'national',
 'la stampa': 'national',
 'il sole 24 ore': 'national',
 'ansa': 'national',
 'ansa notiziario generale in italiano': 'national',
 'ansa business news': 'national',
 'ansa financial news': 'national',
 'ansa english media service': 'national',
 'il fatto quotidiano': 'national',
 'il manifesto': 'national',
 'il foglio': 'national',
 'il giorno': 'national',
 'il tempo': 'national',
 'il messaggero': 'national',
 'il giornale': 'national',
 "il giornale d'italia": 'national',
 'italiaoggi': 'national',
 'milano finanza': 'national',
 'mffashion': 'national',
 'mf': 'national',
 'la nazione': 'national',
 'la gazzetta dello sport': 'national',
 'quotidiano nazionale': 'national',
 'internazionale': 'national',
 'avvenire': 'national',
 'pagella politica': 'digital',
 'il resto del carlino': 'regional',
 'veronasera': 'regional',
 'udinetoday': 'regional',
 'bolognatoday': 'regional',
 'ravennatoday': 'regional',
 'liguria oggi': 'regional',
 'ravenna e dintorni': 'regional',
 'ravennawebtv': 'regional',
 'il messaggero veneto': 'regional',
 'baritoday': 'regional',
 'padovaoggi': 'regional',
 'tvprato': 'regional',
 'gazzetta matin': 'regional',
 'lecceprima': 'regional',
 'forltoday': 'regional',
 'chietitoday': 'regional',
 'livornotoday': 'regional',
 'veneziatoday': 'regional',
 'triesteprima': 'regional',
 'piacenzasera': 'regional',
 'modenatoday': 'regional',
 'firenzetoday': 'regional',
 'toscanaoggi': 'regional',
 'emilia romagna news': 'regional',
 'la tribuna di treviso': 'regional',
 'lecconotizie': 'regional',
 'bergamonews': 'regional',
 'cesenatoday': 'regional',
 'la voce di rovigo': 'regional',
 'gazzetta di parma': 'regional',
 'il cittadino': 'regional',
 'il cittadino di monza e brianza': 'regional',
 'corriere fiorentino': 'regional',
 'corriere roma': 'regional',
 'corriere cesenate': 'regional',
 'corriere romagna': 'regional',
 'ilgazzettino': 'regional',
 'la nuova provincia asti': 'regional',
 'meteoweb': 'digital',
 'meteoit': 'digital',
 'ilmeteo': 'digital',
 'bmeteo': 'digital',
 'hdblog': 'digital',
 'geopop': 'digital',
 'fanpage': 'digital',
 'fanpageit': 'digital',
 'greenme': 'digital',
 'greenreport economia ecologica e sviluppo sostenibile': 'digital',
 'tassefiscocom': 'digital',
 'altreconomia': 'digital',
 'il post': 'digital',
 'open': 'digital',
 'infoaut': 'digital',
 'today': 'digital',
 'todayit': 'digital',
 'freedompress': 'digital',
 'idealista': 'digital',
 'meteosvizzera': 'digital',
 'eunews': 'digital',
 'europatoday': 'digital',
 'exibart': 'digital',
 'ability channel': 'digital',
 'lentepubblica': 'digital',
 'lavialibera': 'digital',
 'start magazine': 'digital',
 'dissapore': 'digital',
 'fruitbook magazine': 'digital',
 'notiziediprato': 'digital',
 'ricettasprint': 'digital',
 'formulapassion': 'digital',
 'facta': 'digital',
 'terzobinario': 'digital',
 'collettiva': 'digital',
 'ti consiglio': 'digital',
 'tempi': 'digital',
 'ohga': 'digital',
 'stylepiccoli': 'digital',
 'rolling stone italia': 'digital',
 'movieplayer': 'digital',
 'dmove': 'digital',
 'sicurauto': 'digital',
 'vaielettrico': 'digital',
 'globalist': 'digital',
 'nove da firenze': 'regional',
 'sky tg': 'tv_radio',
 'sky sport': 'tv_radio',
 'radio popolare': 'tv_radio',
 'radio colonna': 'tv_radio',
 'vatican news italiano': 'tv_radio',
 'tv sorrisi e canzoni': 'tv_radio',
 'teleambiente tv': 'tv_radio',
 'radio citt fujiko': 'tv_radio',
 'tempo italia': 'science_weather',
 'centro meteo emilia romagna': 'science_weather',
 'greenreport': 'science_weather',
 'ambiente sicurezza web': 'science_weather',
 'ambienteinforma': 'science_weather',
 'protezione civile': 'institutional',
 'protezione civile emilia romagna': 'institutional',
 'comune di livorno': 'institutional',
 'comune di cervia': 'institutional',
 'comune di castenaso': 'institutional',
 'comune di ozzano dellemilia': 'institutional',
 'roma capitale': 'institutional',
 'regione emiliaromagna': 'institutional',
 'regione emiliaromagna salute': 'institutional',
 'regione emiliaromagna energia': 'institutional',
 'regione emilia romagna': 'institutional',
 'rappresentanza in italia della commissione europea': 'institutional',
 'european space agency': 'institutional',
 'ministero della cultura': 'institutional',
 'scuola regione emilia romagna': 'institutional',
 'mobilit regione emilia romagna': 'institutional',
 'wwf italia': 'ngo_association',
 'save the children italia': 'ngo_association',
 'legambiente': 'ngo_association',
 'legambiente emiliaromagna': 'ngo_association',
 'caritas italiana': 'ngo_association',
 'comunione e liberazione': 'ngo_association',
 'associazione nazionale alpini': 'ngo_association',
 'consulenti del lavoro': 'ngo_association',
 'cgil': 'ngo_association',
 'federconsumatori': 'ngo_association',
 'libertas san marino': 'ngo_association',
 'diocesi di milano': 'ngo_association',
 'famiglia cristiana': 'ngo_association',
 'gruppo intesa sanpaolo': 'business_finance',
 'confindustria': 'business_finance',
 'quifinanza': 'business_finance',
 'firstonline': 'business_finance',
 'dm distribuzione moderna': 'business_finance',
 'simplybiz dedicato a chi opera nel mondo del credito': 'business_finance',
 'fashionmagazine': 'business_finance',
 'bmw group pressclub': 'business_finance',
 'ipsoa': 'business_finance',
 'fiscooggi': 'business_finance',
 'metro': 'other',
 'elle': 'other',
 'vita': 'other',
 'food': 'other',
 'motor valley': 'other',
 'ufficio stampa': 'other'}

# Explicit aliases only. Keep the original label for audit and preserve local titles.
ALIASES = {
    # Ambiguous standalone 'corriere' is not mapped.
    'corriere della ser': 'corriere della sera',
    'corriereadriaticoit': 'corriere adriatico',
    'il sole ore': 'il sole 24 ore', 'il sole 24ore': 'il sole 24 ore',
    'il fatto quotididano': 'il fatto quotidiano',
    'fanpageit': 'fanpage', 'todayit': 'today',
    'ansa notiziario generale in italiano': 'ansa',
    'ansa business news': 'ansa', 'ansa financial news': 'ansa',
    'ansa english media service': 'ansa', 'agenzia ansa': 'ansa',
}
# Exact domain aliases derived only from recognizable taxonomy labels.
DOMAIN_ALIASES = {'fanpage.it': 'fanpage', 'repubblica.it': 'la repubblica',
                  'corriere.it': 'corriere della sera', 'ilsole24ore.com': 'il sole 24 ore',
                  'ilfattoquotidiano.it': 'il fatto quotidiano', 'ansa.it': 'ansa',
                  'today.it': 'today', 'ilmeteo.it': 'ilmeteo'}


def clean_text(value):
    """Normalize whitespace and Unicode for comparison, never for stored body."""
    return ' '.join(unicodedata.normalize('NFC', value).split()) if isinstance(value, str) else ''


def normalize_publisher(value):
    name = clean_text(value).casefold()
    name = re.sub(r'\s*\(italy\)$', '', name).strip()
    if re.match(r'^https?://|^www\.', name):
        name = urlsplit(name if '://' in name else 'https://' + name).hostname or name
    name = name.removeprefix('www.')
    if name in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[name]
    # Strip a literal domain suffix only, never arbitrary trailing letters.
    if re.fullmatch(r'[\w.-]+\.(?:it|com|net|org)', name):
        stem = name.rsplit('.', 1)[0]
        if stem in PUBLISHER_CATEGORY or stem in ALIASES:
            name = stem
    return ALIASES.get(name, name) or None


# Evidence-backed seed classifications. The scope is that of the outlet/title,
# not the corporate headquarters or the location discussed in a news article.
AGCOM = 'https://www.agcom.it/comunicazione/comunicati-stampa/comunicato-stampa-del-26-luglio-2024'
MONRIF = 'https://www.monrif.it/societa-e-investimenti/editoria-e-pubblicita/'
ANSA = 'https://www.ansa.it/ansa_verified/info/chi_siamo.html'
SCOPE_COLUMNS = ['publisher', 'publisher_category', 'source_url', 'rationale']
SCOPE_SEED = [
    *((name, 'national', AGCOM, 'AGCOM identifies title among national general-interest dailies')
      for name in ('corriere della sera', 'la repubblica', 'la stampa', 'avvenire', 'il messaggero')),
    ('ansa', 'national', ANSA, 'Nationwide agency network; international operations also exist'),
    ('il resto del carlino', 'regional', MONRIF, 'Primary market Emilia-Romagna, Marche, southern Veneto'),
    ('la nazione', 'regional', MONRIF, 'Primary market Tuscany and Umbria'),
    ('il giorno', 'regional', MONRIF, 'Primary market Lombardy'),
    ('quotidiano nazionale', 'national', MONRIF, 'Common national news section of three regional titles'),
]


def publisher_scope_mapping(path=None):
    """Use cited seed entries plus optional reviewed, exact normalized labels.

    Blank/unclassified entries do not assign a binary category. For explicit
    national/regional assignments both a source URL and rationale are required.
    """
    mapping = pd.DataFrame(SCOPE_SEED, columns=SCOPE_COLUMNS).set_index('publisher')
    if path is not None:
        extra = pd.read_csv(path, dtype=str, keep_default_na=False)
        require_columns(extra, SCOPE_COLUMNS, path)
        extra = extra[SCOPE_COLUMNS].apply(lambda col: col.str.strip())
        extra['publisher'] = extra['publisher'].map(normalize_publisher)
        if extra['publisher'].isna().any() or extra['publisher'].duplicated().any():
            raise ValueError('Publisher scope mapping contains empty or duplicate normalized keys.')
        extra['publisher_category'] = extra['publisher_category'].str.lower().replace('', 'unclassified')
        if not extra['publisher_category'].isin(['national', 'regional', 'unclassified']).all():
            raise ValueError('Use national, regional or unclassified in publisher_category.')
        assigned = extra['publisher_category'].ne('unclassified')
        if ((~extra['source_url'].str.match(r'https?://\S+$') | extra['rationale'].eq('')) & assigned).any():
            raise ValueError('Each classified publisher requires a source URL and rationale.')
        extra = extra.set_index('publisher')
        mapping = pd.concat([mapping.drop(index=extra.index, errors='ignore'), extra])
    return mapping


def require_columns(df, columns, path):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing required columns {sorted(missing)}')


def load_sources(ln_path, gnews_path=None):
    """Preserve parser audit fields and read optional Google News exports."""
    ln = pd.read_csv(ln_path, keep_default_na=False)
    require_columns(ln, ['Article ID', 'Title', 'Publisher', 'Body', 'Publication Date',
                         'Body Status', 'Word Count'], ln_path)
    ln = ln.rename(columns={'Title':'title', 'Publisher':'publisher_raw', 'Body':'text',
                            'Publication Date':'date_raw', 'Article ID':'source_article_id'})
    ln['source'] = 'lexis-nexis'
    ln['date'] = pd.to_datetime(ln['date_raw'], format='%Y-%m-%d', errors='coerce')
    ln['parse_ok'] = ln['Body Status'].eq('parsed')
    ln['article_id'] = 'ln:' + ln['source_article_id'].astype(str)
    frames = [ln]
    if gnews_path is not None:
        gn = pd.read_csv(gnews_path, keep_default_na=False)
        require_columns(gn, ['title', 'published date', 'publisher_name', 'text'], gnews_path)
        gn = gn.rename(columns={'published date':'date_raw','publisher_name':'publisher_raw'})
        gn['source'] = 'gnews'
        timestamps = pd.to_datetime(gn['date_raw'], format='%a, %d %b %Y %H:%M:%S GMT',
                                    errors='coerce', utc=True)
        gn['date'] = timestamps.dt.tz_convert('Europe/Rome').dt.tz_localize(None).dt.normalize()
        gn['parse_ok'] = gn['text'].map(lambda x: bool(clean_text(x)))
        # Row number tracks the input export; include source file hash namespace.
        with Path(gnews_path).open('rb') as stream:
            namespace = hashlib.file_digest(stream, 'sha256').hexdigest()[:16]
        gn['article_id'] = [f'gn:{namespace}:{i}' for i in range(len(gn))]
        frames.append(gn)
    df = pd.concat(frames, ignore_index=True, sort=False)
    if df['article_id'].duplicated().any():
        raise ValueError('Non-unique source article IDs; inspect the source export.')
    return df


def detect_languages(texts):
    """Detect once per distinct normalized body; scores are model estimates."""
    from langdetect import DetectorFactory, detect_langs, LangDetectException
    DetectorFactory.seed = 0
    results = {}
    for key, text in tqdm(texts.items(), total=len(texts), desc='Detecting language'):
        # Bound very long inputs while sampling beginning, middle and end.
        if len(text) > 6000:
            mid = len(text) // 2
            text = ' '.join((text[:2000], text[mid-1000:mid+1000], text[-2000:]))
        try:
            best = detect_langs(text)[0]
            results[key] = (best.lang, float(best.prob))
        except LangDetectException:
            results[key] = ('undetermined', None)
    return results


def audit_corpus(df, start='2023-04-01', end='2024-06-01', language=True, scope_mapping=None):
    """Add QC columns without dropping rows. Dates are inclusive calendar days."""
    df = df.copy()
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end:
        raise ValueError('Start date must not be after end date.')
    normalized = df['text'].map(clean_text)
    df['word_count'] = normalized.str.split().str.len()
    df['character_count'] = df['text'].map(lambda x: len(x) if isinstance(x,str) else 0)
    df['body_hash'] = normalized.map(lambda t: hashlib.sha256(t.encode()).hexdigest() if t else None)
    df['publisher'] = df['publisher_raw'].map(normalize_publisher)
    if scope_mapping is None:
        scope_mapping = publisher_scope_mapping()
    df['publisher_category'] = df['publisher'].map(scope_mapping['publisher_category']).fillna('unclassified')
    df['missing_text'] = normalized.eq('')
    df['short_article'] = ~df['missing_text'] & df['word_count'].lt(30)
    df['missing_date'] = df['date'].isna()
    df['in_period'] = df['date'].between(start, end)
    df['missing_publisher'] = df['publisher'].isna()
    df['missing_title'] = df['title'].map(clean_text).eq('')
    df['eligible_body'] = df['parse_ok'] & ~df['missing_text']
    reported = pd.to_numeric(df['Word Count'], errors='coerce')
    df['reported_word_count'] = reported
    df['word_count_difference'] = df['word_count'].where(df['eligible_body']) - reported
    df['word_count_difference_pct'] = 100 * df['word_count_difference'] / reported.where(reported.gt(0))
    df['word_count_warning'] = df['word_count_difference'].abs().gt((reported * .1).clip(lower=10)) & reported.notna()
    # Exact body duplicates may represent legitimate cross-publisher republications.
    valid = df['eligible_body']
    complete = valid & ~df[['missing_title','missing_publisher','missing_date']].any(axis=1)
    title_key = df['title'].map(lambda x: clean_text(x).casefold())
    # Preserve exact source/edition labels for conservative article deduplication.
    article_keys = df[['title','publisher_raw','date','body_hash']]
    normalized_keys = pd.DataFrame({'title': title_key, 'publisher': df['publisher'],
                                    'date': df['date'], 'body_hash': df['body_hash']})
    # Prefer the LexisNexis record when exact records occur in both sources.
    ordered = df.assign(_priority=df['source'].ne('lexis-nexis')).sort_values(
        ['_priority','article_id'], kind='stable').index
    for label, keys, mask in [('body', df[['body_hash']], valid), ('article', article_keys, complete),
                               ('normalized_article_candidate', normalized_keys, complete)]:
        idx = ordered[mask.loc[ordered].to_numpy()]
        df[f'duplicate_{label}'] = False
        df[f'redundant_{label}'] = False
        df.loc[idx, f'duplicate_{label}'] = keys.loc[idx].duplicated(keep=False)
        df.loc[idx, f'redundant_{label}'] = keys.loc[idx].duplicated(keep='first')
    df['language'] = 'not_checked'
    df['language_confidence'] = float('nan')
    if language:
        unique = pd.DataFrame({'hash': df.loc[valid,'body_hash'], 'text': normalized[valid]}).drop_duplicates('hash')
        results = detect_languages(unique.set_index('hash')['text'].to_dict())
        df.loc[valid,'language'] = df.loc[valid,'body_hash'].map(lambda k: results[k][0])
        df.loc[valid,'language_confidence'] = df.loc[valid,'body_hash'].map(lambda k: results[k][1])
    df['language_review'] = df['language'].ne('not_checked') & (df['language'].ne('it') | df['language_confidence'].lt(.90))
    return df


def near_duplicate_candidates(df, threshold=.90, days=7):
    """Character TF-IDF cosine candidates, not semantic equivalence or deletion.

    Compare unique bodies within +/- days of any dated occurrence. Exact bodies
    are represented by hash; all occurrences remain in the corpus. Sparse blocks
    avoid allocating an N x N dense matrix.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    if not 0 < threshold <= 1 or days < 0:
        raise ValueError('Invalid similarity threshold or date window.')
    dated = df.loc[df['eligible_body'] & df['in_period'] & df['date'].notna(), ['body_hash','date','text']]
    unique = dated.drop_duplicates('body_hash').reset_index(drop=True)
    columns = ['body_hash_a','body_hash_b','cosine_similarity']
    if len(unique) < 2:
        return pd.DataFrame(columns=columns)
    texts = unique['text'].map(clean_text)
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3,5), min_df=1,
                                 max_features=200_000, dtype=np.float32)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        if 'empty vocabulary' in str(exc):
            return pd.DataFrame(columns=columns)
        raise
    index = {h:i for i,h in enumerate(unique['body_hash'])}
    dates = dated.assign(idx=dated['body_hash'].map(index)).groupby('date')['idx'].agg(lambda x: sorted(set(x))).sort_index()
    seen = {}
    delta = pd.Timedelta(days=days)
    for date, left in tqdm(dates.items(), total=len(dates), desc='Near-duplicate candidates'):
        right = sorted({i for group in dates.loc[date-delta:date+delta] for i in group})
        for offset in range(0,len(left),128):
            block = left[offset:offset+128]
            scores = (matrix[block] @ matrix[right].T).tocoo()
            for i,j,score in zip(scores.row,scores.col,scores.data):
                a,b = sorted((block[i],right[j]))
                if a != b and score >= threshold:
                    seen[(a,b)] = max(float(score),seen.get((a,b),0.0))
    rows = [(unique.at[a,'body_hash'],unique.at[b,'body_hash'],s) for (a,b),s in sorted(seen.items())]
    return pd.DataFrame(rows,columns=columns).sort_values('cosine_similarity',ascending=False)


def write_reports(df, output):
    """Summarize structurally valid bodies; preserve full corpus separately."""
    valid = df.loc[df['eligible_body']].copy()
    scope = valid.loc[valid['in_period']].copy()
    # Compute unique translation volume inside the window, not using global flags.
    unique = scope.drop_duplicates('body_hash')
    summary = pd.Series({'records':len(df),'eligible_bodies':len(valid),
        'publication_start':valid['date'].min(),'publication_end':valid['date'].max(),
        'missing_dates':int(df['missing_date'].sum()),'out_of_period_known_dates':int((~df['in_period'] & ~df['missing_date']).sum()),
        'eligible_bodies_in_period':len(scope),'short_articles':int(df['short_article'].sum()),
        'redundant_body_records_all_dates':int(df['redundant_body'].sum()),
        'redundant_article_records_all_dates':int(df['redundant_article'].sum()),
        'redundant_normalized_article_candidates':int(df['redundant_normalized_article_candidate'].sum()),
        'unclassified_publisher_records':int(df['publisher_category'].eq('unclassified').sum()),
        'word_count_warnings':int(df['word_count_warning'].sum()),
        'unique_bodies_in_period':len(unique),'characters_in_period':int(scope['character_count'].sum()),
        'unique_body_characters_in_period':int(unique['character_count'].sum())},name='value')
    summary.to_csv(output/'summary.csv',header=True)
    lengths = valid[['word_count','character_count']].describe(percentiles=[.05,.25,.5,.75,.95,.99]).T
    lengths['total'] = valid[['word_count','character_count']].sum()
    lengths.to_csv(output/'length_statistics.csv')
    publisher = valid.groupby(['publisher','publisher_category'],dropna=False).agg(
        articles=('article_id','size'),start_date=('date','min'),end_date=('date','max'),
        average_words=('word_count','mean'),reported_counts=('reported_word_count','count'),
        count_warnings=('word_count_warning','sum'),median_count_difference=('word_count_difference','median'),
        median_difference_pct=('word_count_difference_pct','median'),
        redundant_articles=('redundant_article','sum')).sort_values('articles',ascending=False)
    publisher['warning_pct_of_reported'] = 100*publisher['count_warnings']/publisher['reported_counts'].where(publisher['reported_counts'].gt(0))
    publisher.to_csv(output/'publisher_statistics.csv')
    # Compare counting conventions without changing the original body counts.
    reported = valid['reported_word_count']
    title_words = valid['title'].map(lambda x: len(clean_text(x).split()))
    regex_words = valid['text'].map(lambda x: len(re.findall(r'\b\w+\b', x)))
    comparison = []
    for method, counts in {'body_whitespace':valid['word_count'],
                           'body_regex_tokens':regex_words,
                           'body_and_title_whitespace':valid['word_count']+title_words}.items():
        difference = (counts-reported).dropna()
        warnings = difference.abs().gt((reported.loc[difference.index]*.1).clip(lower=10))
        comparison.append({'method':method,'reported_count_available':len(difference),
                           'median_difference':difference.median(),
                           'median_absolute_difference':difference.abs().median(),
                           'warnings':int(warnings.sum())})
    pd.DataFrame(comparison).to_csv(output/'word_count_comparison.csv',index=False)
    df.groupby(['publisher_raw','publisher','publisher_category'],dropna=False).size().rename('articles').to_csv(output/'publisher_mapping.csv')
    monthly = scope.assign(month=scope['date'].dt.to_period('M')).groupby(['month','source']).size().unstack(fill_value=0)
    if not monthly.empty:
        monthly = monthly.reindex(pd.period_range(monthly.index.min(),monthly.index.max(),freq='M'),fill_value=0)
    monthly.to_csv(output/'monthly_counts.csv')
    scope.assign(month=scope['date'].dt.to_period('M')).groupby(['publisher','month'],dropna=False).size().unstack(fill_value=0).to_csv(output/'publisher_month_counts.csv')
    valid.groupby(['language','source'],dropna=False).size().rename('articles').to_csv(output/'language_counts.csv')
    flags = ['missing_text','short_article','missing_date','missing_publisher','missing_title','word_count_warning','language_review','duplicate_body','duplicate_article','duplicate_normalized_article_candidate']
    audit = df.loc[df[flags].any(axis=1) | ~df['parse_ok'] | ~df['in_period'] | df['publisher_category'].eq('unclassified')].copy()
    audit.drop(columns=['text','Footer'],errors='ignore').to_csv(output/'review.csv.gz',index=False)
    df.to_csv(output/'news_corpus_audited.csv.gz',index=False)
    print(summary.to_string())


def clean_corpus(df):
    """Apply exclusive exclusions and recompute duplicate flags on survivors.

    Preserve syndicated bodies, short articles, unclassified outlets and all
    unvalidated near-duplicate candidates. Exact article identity requires
    title, raw publisher, date and normalized body hash to match.
    """
    df = df.copy()
    if df['language'].eq('not_checked').any() and df.loc[df['eligible_body'], 'language'].eq('not_checked').any():
        raise ValueError('Language detection is required to clean the corpus.')
    reason = pd.Series('', index=df.index, dtype='object')
    for mask, label in [
        (~df['eligible_body'], 'invalid_body'),
        (~df['in_period'], 'missing_or_out_of_period_date'),
        (df['language'].eq('undetermined') | df['language'].isna(), 'language_undetermined'),
        (df['language'].ne('it'), 'non_italian'),
    ]:
        reason.loc[reason.eq('') & mask] = label
    candidates = df.loc[reason.eq('')].copy()
    order = candidates.assign(_priority=candidates['source'].ne('lexis-nexis')).sort_values(
        ['_priority', 'article_id'], kind='stable').index
    complete = ~candidates[['missing_title', 'missing_publisher', 'missing_date']].any(axis=1)
    idx = order[complete.loc[order].to_numpy()]
    keys = ['title', 'publisher_raw', 'date', 'body_hash']
    redundant = candidates.loc[idx, keys].duplicated(keep='first')
    reason.loc[redundant[redundant].index] = 'exact_duplicate'
    excluded = df.loc[reason.ne('')].assign(exclusion_reason=reason[reason.ne('')])
    cleaned = df.loc[reason.eq('')].copy().reset_index(drop=True)
    # Audit flags describe the input; recalculate on the retained sample.
    order = cleaned.assign(_priority=cleaned['source'].ne('lexis-nexis')).sort_values(
        ['_priority', 'article_id'], kind='stable').index
    complete = ~cleaned[['missing_title','missing_publisher','missing_date']].any(axis=1)
    normalized = pd.DataFrame({'title':cleaned['title'].map(lambda x: clean_text(x).casefold()),
        'publisher':cleaned['publisher'], 'date':cleaned['date'], 'body_hash':cleaned['body_hash']})
    for label, keys_df, mask in [('body', cleaned[['body_hash']], pd.Series(True,index=cleaned.index)),
        ('article', cleaned[keys], complete), ('normalized_article_candidate', normalized, complete)]:
        idx = order[mask.loc[order].to_numpy(dtype=bool)]
        cleaned[f'duplicate_{label}'] = False
        cleaned[f'redundant_{label}'] = False
        cleaned.loc[idx,f'duplicate_{label}'] = keys_df.loc[idx].duplicated(keep=False)
        cleaned.loc[idx,f'redundant_{label}'] = keys_df.loc[idx].duplicated(keep='first')
    cleaned['article_index'] = np.arange(len(cleaned))
    unique = cleaned.loc[~cleaned['redundant_body']]
    summary = pd.Series({'Initial articles':len(df),
        **{f'Excluded: {label}':int(reason.eq(label).sum()) for label in
           ['invalid_body','missing_or_out_of_period_date','language_undetermined','non_italian','exact_duplicate']},
        'Final articles':len(cleaned), 'Unique article bodies':len(unique),
        'Publication start':cleaned['date'].min(), 'Publication end':cleaned['date'].max(),
        'Total words':int(cleaned['word_count'].sum()), 'Average words':cleaned['word_count'].mean(),
        'Total characters':int(cleaned['character_count'].sum()),
        'Average characters':cleaned['character_count'].mean(),
        'Unique body characters':int(unique['character_count'].sum()),
        'National articles':int(cleaned['publisher_category'].eq('national').sum()),
        'Regional articles':int(cleaned['publisher_category'].eq('regional').sum()),
        'Unclassified articles':int(cleaned['publisher_category'].eq('unclassified').sum())}, name='value')
    assert len(cleaned) + len(excluded) == len(df)
    return cleaned, excluded, summary


def write_cleaned_reports(cleaned, excluded, summary, output, cleaned_path, scope_mapping):
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cleaned_path,index=False,compression='gzip')
    excluded.to_csv(output/'excluded_articles.csv.gz',index=False)
    summary.to_csv(output/'cleaning_summary.csv',header=True)
    evidence = cleaned.groupby('publisher',dropna=False).size().rename('articles').reset_index()
    evidence = evidence.merge(scope_mapping.reset_index(),on='publisher',how='left',validate='many_to_one')
    evidence['publisher_category'] = evidence['publisher_category'].fillna('unclassified')
    evidence = evidence.sort_values('articles',ascending=False)
    evidence.to_csv(output/'publisher_scope_review.csv',index=False)
    print('\n--- CLEANED CORPUS ---')
    print(summary.to_string())
    print(f'Cleaned corpus: {cleaned_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lexis',type=Path,default=DEFAULT_LN)
    parser.add_argument('--gnews',type=Path,help='Optional Google News CSV or CSV.GZ')
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--start',default='2023-04-01')
    parser.add_argument('--end',default='2024-06-01')
    parser.add_argument('--skip-language',action='store_true',help='Audit only; no cleaned dataset is written.')
    parser.add_argument('--publisher-scope',type=Path,help='Optional source-backed publisher scope CSV.')
    parser.add_argument('--cleaned-output',type=Path,help='Cleaned .csv.gz path; defaults beside audit directory for the standard project layout.')
    parser.add_argument('--near-duplicates',action='store_true')
    parser.add_argument('--similarity',type=float,default=.90)
    parser.add_argument('--days',type=int,default=7)
    args = parser.parse_args()
    names = ('summary.csv','length_statistics.csv','publisher_statistics.csv','publisher_mapping.csv',
             'monthly_counts.csv','publisher_month_counts.csv','language_counts.csv','word_count_comparison.csv','review.csv.gz',
             'news_corpus_audited.csv.gz','near_duplicate_candidates.csv.gz','excluded_articles.csv.gz','cleaning_summary.csv','publisher_scope_review.csv')
    cleaned_path = args.cleaned_output or ((args.output_dir.parent if args.output_dir.resolve() == DEFAULT_OUTPUT.resolve() else args.output_dir) / 'news_corpus_cleaned.csv.gz')
    inputs = {p.resolve() for p in (args.lexis,args.gnews,args.publisher_scope) if p is not None}
    report_paths = {(args.output_dir/name).resolve() for name in names}
    if cleaned_path.resolve() in report_paths or not str(cleaned_path).endswith('.csv.gz'):
        parser.error('Cleaned output must be a distinct .csv.gz path.')
    if (report_paths | {cleaned_path.resolve()}) & inputs:
        parser.error('Output would overwrite an input file.')
    if args.near_duplicates and not (0 < args.similarity <= 1 and args.days >= 0):
        parser.error('Invalid similarity threshold or date window.')
    if not args.skip_language:
        try:
            import langdetect
        except ImportError:
            parser.error('Install langdetect with uv add langdetect, or use --skip-language.')
    if args.near_duplicates:
        try:
            import sklearn
        except ImportError:
            parser.error('Install scikit-learn with uv add scikit-learn.')
    mapping = publisher_scope_mapping(args.publisher_scope)
    df = audit_corpus(load_sources(args.lexis,args.gnews),args.start,args.end,not args.skip_language,mapping)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    write_reports(df,args.output_dir)
    if not args.skip_language:
        cleaned, excluded, summary = clean_corpus(df)
        write_cleaned_reports(cleaned,excluded,summary,args.output_dir,cleaned_path,mapping)
    else:
        cleaned = df
        print('Audit only: language detection skipped; any previous cleaned output is unchanged.')
    if args.near_duplicates:
        near_duplicate_candidates(cleaned,args.similarity,args.days).to_csv(args.output_dir/'near_duplicate_candidates.csv.gz',index=False)
    print(f'Outputs: {args.output_dir}')


if __name__ == '__main__':
    main()
