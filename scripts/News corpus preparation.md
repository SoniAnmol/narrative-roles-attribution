## News corpus preparation

The corpus is constructed in two stages:

1. `prepare_lexis_nexis.py` reads DOCX exports directly from a ZIP archive, extracts article bodies.

2. `analyze_news_corpus.py` combines LexisNexis and Google News records, validates dates and article bodies, normalizes publisher names, detects article language, identifies duplicates, classifies publishers, and exports the cleaned corpus and audit reports.

Only articles with valid bodies, publication dates within the specified study window, and Italian as their detected language are retained.

Exact article duplicates are defined by matching headlines, original publisher labels, publication dates, and article-body hashes. Where exact duplicates occur across sources, LexisNexis records are preferred. Identical bodies published by different outlets are retained as separate publication records but are flagged. Potential near duplicates are identified using cosine similarity of character-level TF-IDF vectors (3–5 character n-grams; threshold 0.90; publication-date window ±7 days).


### Classification of national and regional media outlets

Media outlets are classified according to their **primary geographical audience and circulation**, rather than the location of their corporate headquarters or the geographical focus of individual articles. Classification is performed at the publication or outlet level, not at the parent-company level.

The classification follows the distinction between national and local newspapers used by the Italian Communications Authority (AGCOM). For this study, the local category is operationalized as `regional`, encompassing publications primarily serving municipal, provincial, regional, or multi-regional audiences within Italy.

| `publisher_category` | Operational definition | Examples |
| --- | --- | --- |
| `national` | News outlets primarily serving a nationwide Italian audience. | Corriere della Sera, La Repubblica, ANSA, Il Sole 24 Ore |
| `regional` | News outlets primarily serving geographically bounded subnational audiences, including local and multi-regional outlets. | Il Resto del Carlino, La Nazione, Il Giorno, RavennaToday |
| `unclassified` | Outlets with insufficient or ambiguous evidence, or sources outside the Italian national–regional media distinction (e.g., international agencies and institutional communications). | SDA – Servizio di Base in Italiano, Regione Emilia-Romagna |

Headquarters are not used as the primary criterion because publishing groups can operate multiple titles with distinct geographical markets. For instance, Monrif publishes Il Resto del Carlino, La Nazione, and Il Giorno, which serve different subnational audiences, alongside the shared national news section Quotidiano Nazionale. 

**Evidence and classification procedure.** 

- AGCOM (2024). [*Osservatorio sulle comunicazioni n. 3/2024*](https://www.agcom.it/sites/default/files/documenti/osservatorio/AGCOM_Osservatorio%20n.3-2024.pdf#page=24), Section 2.8, p. 22 (printed page). Section 2.6 also provides evidence for nationwide television news channels.
- Regione Emilia-Romagna (2024). [*Piano di comunicazione 2024*](https://www.regione.emilia-romagna.it/comunicazione/piano-di-comunicazione/piano_comunicazione_2024_web-1.pdf/@@download/file/piano_comunicazione_2024_WEb%201.pdf), pp. 30–33 (printed pages), for regional media landscape evidence.
- Reuters Institute for the Study of Journalism (2024). [*Digital News Report 2024: Italy*](https://reutersinstitute.politics.ox.ac.uk/digital-news-report/2024/italy), for national news audience evidence, including digital-native outlets.
- Monrif. [*Editoria e pubblicità*](https://www.monrif.it/societa-e-investimenti/editoria-e-pubblicita/), for the geographical markets of its newspaper titles.



| Category | Publisher labels | Articles | Share of articles |
| --- | ---: | ---: | ---: |
| National | 29 | 4,982 | 48.11% |
| Regional | 27 | 4,437 | 42.85% |
| Unclassified | 350 | 936 | 9.04% |
| **Total** | **406** | **10,355** | **100.00%** |


