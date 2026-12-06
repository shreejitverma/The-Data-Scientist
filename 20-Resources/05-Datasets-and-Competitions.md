---
type: reference
status: solid
sources: []
---

# Datasets and Competitions

Where to find data for practice, portfolio projects and benchmarks, and where to compete.
Each entry says what the source is good for; every link was checked to resolve.
Before using any dataset in public work, read its license and its datasheet if it has one.

> [!warning] Practice data is not real data
> Curated datasets are clean, labeled and stationary; the hard parts of real projects (defining the target, joining sources, missing labels, drift) are missing.
> For a portfolio, prefer a raw public source you have to wrangle yourself over another Titanic notebook.

## General repositories and search

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/): the classic collection of small tabular datasets with documented targets.
- [OpenML](https://www.openml.org/): thousands of datasets with standard tasks, splits and benchmark results, scriptable from Python.
- [Kaggle Datasets](https://www.kaggle.com/datasets): the largest community catalog; quality varies, so check provenance.
- [Hugging Face Datasets](https://huggingface.co/datasets): text, vision, audio and tabular datasets loadable in one line, with dataset cards.
- [Google Dataset Search](https://datasetsearch.research.google.com/): a search engine over dataset metadata across the web.
- [Registry of Open Data on AWS](https://registry.opendata.aws/) and [BigQuery public datasets](https://cloud.google.com/bigquery/public-data): large datasets you can query in place.
- [Awesome Public Datasets](https://github.com/awesomedata/awesome-public-datasets): a long topic-indexed list maintained on GitHub.
- [Zenodo](https://zenodo.org/) and [Harvard Dataverse](https://dataverse.harvard.edu/): research data deposited with papers (both refuse some automated checks but are canonical archives).

## Government, economic and social data

- [Data.gov](https://www.data.gov/) and its [catalog](https://catalog.data.gov/dataset): US federal open data.
- [data.census.gov](https://data.census.gov/): US Census and American Community Survey tables.
- [Eurostat database](https://ec.europa.eu/eurostat/data/database) and [data.europa.eu](https://data.europa.eu/en): European statistics and open data.
- [Our World in Data](https://ourworldindata.org/): cleaned, documented global indicators with sources.
- [Gapminder data](https://www.gapminder.org/data/): long-run country indicators, good for EDA and visualization practice.
- [ICPSR](https://www.icpsr.umich.edu/): social science survey data with codebooks.
- [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) and [NYC Open Data](https://opendata.cityofnewyork.us/): large real-world Parquet files for performance and geospatial practice.
- [FiveThirtyEight data](https://github.com/fivethirtyeight/data): the data behind published data journalism.

## Built-in datasets for teaching and tests

- [scikit-learn datasets](https://scikit-learn.org/stable/datasets.html): toy datasets, real-world fetchers (California housing, 20 newsgroups, covertype) and synthetic generators; the notes in this vault use these.
- [seaborn-data](https://github.com/mwaskom/seaborn-data): small datasets (tips, penguins, flights, diamonds) behind `seaborn.load_dataset`.
- [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/): a friendly replacement for iris.

## Tabular classics for portfolio work

- [Adult (census income)](https://archive.ics.uci.edu/dataset/2/adult): binary classification with fairness-relevant attributes.
- [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing): campaign response, imbalanced, with a leakage trap in call duration.
- [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) and [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): transaction logs for RFM, cohorts, CLV and market-basket analysis.
- [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): churn modeling with contract and tenure features.
- [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 0.17 percent positives, the standard PR-AUC exercise.
- [Brazilian E-Commerce (Olist)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): a relational schema of orders, reviews and sellers, good for joins and product analytics.
- [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk): multi-table credit risk with heavy feature engineering.
- [House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) and [Titanic](https://www.kaggle.com/competitions/titanic): first-competition sandboxes.

## Time series and forecasting

- [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) and [Uncertainty](https://www.kaggle.com/competitions/m5-forecasting-uncertainty): Walmart hierarchical daily sales, the reference retail benchmark.
- [M4 competition](https://mofc.unic.ac.cy/m4/) and [M5 competition](https://mofc.unic.ac.cy/m5-competition/) pages, with [M4 methods](https://github.com/Mcompetitions/M4-methods) and [M5 methods](https://github.com/Mcompetitions/M5-methods) code.
- [Monash Forecasting Repository](https://forecastingdata.org/): about 30 curated forecasting datasets with baseline results.
- [Favorita grocery sales](https://www.kaggle.com/c/favorita-grocery-sales-forecasting), [Rossmann store sales](https://www.kaggle.com/competitions/rossmann-store-sales) and [Store Sales (getting started)](https://www.kaggle.com/c/store-sales-time-series-forecasting): retail demand with promotions and holidays.
- [UEA and UCR time series classification archive](https://www.timeseriesclassification.com/): benchmark datasets for time-series classification.
- FRED (Federal Reserve Economic Data, St. Louis Fed) is the standard source for macroeconomic series; its site did not answer automated checks at the time of writing, so search for it directly.

## NLP and search

- [IMDB movie reviews (Maas et al)](https://ai.stanford.edu/~amaas/data/sentiment/) and on [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb): binary sentiment classification.
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news): four-class topic classification.
- [GLUE](https://gluebenchmark.com/) and [SuperGLUE](https://super.gluebenchmark.com/): sentence-level understanding benchmarks.
- [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/): extractive question answering.
- [MS MARCO](https://microsoft.github.io/msmarco/) and [BEIR](https://github.com/beir-cellar/beir): passage ranking and zero-shot retrieval evaluation.
- [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) and [Yelp Open Dataset](https://www.yelp.com/dataset): large review corpora for sentiment, recommendation and text mining.
- [Common Crawl](https://commoncrawl.org/): the raw web crawl behind most pretraining corpora.

## Computer vision

- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): a drop-in harder replacement for MNIST.
- [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html): small natural images, the standard CNN sandbox.
- [COCO](https://cocodataset.org/): detection, segmentation and captioning with the standard mAP protocol.
- [Open Images](https://storage.googleapis.com/openimages/web/index.html): millions of images with boxes and masks.
- [Cityscapes](https://www.cityscapes-dataset.com/): urban scene semantic segmentation.
- MNIST and ImageNet remain the historical benchmarks; both are available through `torchvision.datasets`, and their home pages did not answer automated checks at the time of writing.

## Recommenders, graphs and other domains

- [MovieLens](https://grouplens.org/datasets/movielens/): explicit ratings at several sizes, the recommender teaching dataset.
- [Criteo Display Advertising Challenge](https://www.kaggle.com/c/criteo-display-ad-challenge): click-through prediction at scale.
- [SNAP](https://snap.stanford.edu/data/): large real-world networks.
- [Open Graph Benchmark](https://ogb.stanford.edu/): standardized graph ML tasks with leaderboards.
- [PhysioNet](https://physionet.org/): clinical and physiological data, some with credentialed access.

## Competitions and practice platforms

- [Kaggle Competitions](https://www.kaggle.com/competitions): the main venue; winning write-ups in the discussion forums are a free applied-ML education.
- [DrivenData](https://www.drivendata.org/): social-impact competitions.
- [AIcrowd](https://www.aicrowd.com/) and [CodaLab](https://codalab.lisn.upsaclay.fr/): research and academic challenges.
- [TidyTuesday](https://github.com/rfordatascience/tidytuesday): a new dataset every week for EDA and visualization practice.
- [Makeover Monday](https://www.makeovermonday.co.uk/): weekly chart-redesign practice.

## Finding papers that use a dataset

- [Hugging Face Papers](https://huggingface.co/papers), [arXiv](https://arxiv.org/), [OpenReview](https://openreview.net/), [Semantic Scholar](https://www.semanticscholar.org/) and [Google Scholar](https://scholar.google.com/): find benchmark results and the paper that introduced a dataset.
  Papers with Code now redirects to Hugging Face Papers.

## Covered in other vaults

- Market and financial datasets are listed in [The-Quant-Prep datasets and tools](https://github.com/shreejitverma/The-Quant-Prep/blob/main/15-Resources/Datasets-and-Tools.md).
