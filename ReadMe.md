# narrative-roles-attribution

This repository contains materials related to the paper **“Narrating the Deluge: Media and Residents Diverge in their Extreme Weather Event Narratives”** by Tina Comes, Giulia Piccillo, Anmol Soni, and Tania Treibich.

## Overview

The study investigates how the May 2023 floods in Emilia-Romagna, Italy, shaped climate change discourse. It compares **media framing** and **public attribution** through narrative character roles (heroes, villains, and victims) to examine asymmetries between news coverage and survey responses. The working draft is available upon request.

## Methods

- Newspaper corpus analysis using articles retrieved from LexisNexis and Google News.
- Narrative character-role attribution using subject–verb–object (SVO) extraction and supervised classification.
- Survey analysis of residents in Emilia-Romagna, including respondents from flood-affected and unaffected communes.
- Comparison of narratives across national and regional media outlets.


## Contents

```text
narrative-roles-attribution/
├── config/
│   └── publisher_scope.csv        # source-backed publisher classification
├── data/                          # research data (not tracked)
│   ├── actor_directory/           # annotated and clustered actor groups
│   ├── gnews/                     # Google News articles
│   ├── lexis_nexis/               # LexisNexis articles and extraction outputs
│   ├── model_performance/         # role classification performance
│   ├── news_corpus/               # cleaned corpus and audit reports
│   ├── predictions/               # model predictions
│   ├── survey_data/               # Qualtrics survey responses
│   └── training_data/             # annotated training data
├── figures/                       # main result figures
│   └── descriptive/               # corpus descriptive figures
├── models/                        # offline models (not tracked)
│   ├── classifier/                # trained RoBERTa and XGBoost models
│   └── roberta-sentiment/          # sentiment analysis model
├── scripts/
│   ├── gnews_article_scraper.py     # retrieve Google News articles
│   ├── prepare_lexis_nexis.py       # extract LexisNexis articles
│   ├── analyze_news_corpus.py       # audit and clean the combined corpus
│   ├── named_entity_recognition.py # extract entities for actor clustering
│   ├── extract_svos.py             # extract subject–verb–object triplets
│   ├── sample_for_annotation.py    # sample sentences for annotation
│   ├── model_training.py           # train character-role classifier
│   ├── predict_corpus.py           # attribute roles across the corpus
│   └── results.py                  # analyze and visualize results
├── .python-version
├── pyproject.toml
├── uv.lock
└── ReadMe.md
```

The downstream analysis scripts are retained from the existing workflow; a separate translation stage is planned between corpus preparation and narrative extraction. Their compatibility with the revised corpus and Python environment has not yet been established.

The `data/` and `models/` directories are not included in the Git repository. Licensed article text and survey microdata are not redistributed. The publisher classification table and dependency configuration are intended to be version-controlled to support methodological reproducibility.

## Key findings

- Media coverage emphasized immediate impacts and institutional responses.
- Residents, particularly those in flood-affected communes, more frequently attributed the floods to climate change.
- Attribution of the floods to climate change was associated with pro-environmental behavioral shifts.

![Evolution of narrative character roles over time](figures/roles_trends_evolution.gif)
