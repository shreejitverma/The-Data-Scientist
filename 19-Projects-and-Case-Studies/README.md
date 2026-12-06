---
type: moc
status: solid
sources: []
---

# Projects and Case Studies

This section is where the rest of the vault gets used: a project checklist that links every stage to the note that teaches it, three case studies computed end to end in code, and a guide to turning projects into a portfolio.
It also catalogs the most useful hands-on labs in the archive, organized by the syllabus section they support, so you can practice each topic on real notebooks.

## How to study this section

Read the checklist first, because the case studies follow its stages.
Then work through the case study closest to your target track: churn for ML, the A/B test for product, forecasting for analyst and ML.
Run each case study's script, then change one assumption (a cost, a horizon, an effect size) and predict the result before you rerun it.
Read the portfolio note last, when you are ready to build your own projects.
On a first pass, skip the archive catalog and come back to it when a topic needs practice.

```mermaid
flowchart LR
    A[01 End-to-End Project Checklist] --> B[02 Churn Prediction]
    A --> C[03 A/B Test Analysis]
    A --> D[04 Demand Forecasting]
    B --> E[05 Building a Portfolio]
    C --> E
    D --> E
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [End-to-End Project Checklist](01-End-to-End-Project-Checklist.md) | concept | core | solid | 2 | [The Data Science Lifecycle](../01-Foundations-and-Workflow/02-The-Data-Science-Lifecycle.md), [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md) |
| 02 | [Case Study: Churn Prediction](02-Case-Study-Churn-Prediction.md) | case-study | core | solid | 4 | [Problem Framing and Success Metrics](../01-Foundations-and-Workflow/03-Problem-Framing-and-Success-Metrics.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md), [Data Leakage](../08-Machine-Learning-Foundations/04-Data-Leakage.md), [Gradient Boosting: XGBoost, LightGBM and CatBoost](../09-Supervised-Learning/08-Gradient-Boosting-XGBoost-LightGBM-and-CatBoost.md) |
| 03 | [Case Study: A/B Test Analysis](03-Case-Study-AB-Test-Analysis.md) | case-study | core | solid | 4 | [A/B Testing Fundamentals and Design](../07-Experimentation-and-Causal-Inference/01-AB-Testing-Fundamentals-and-Design.md), [Variance Reduction: CUPED and Stratification](../07-Experimentation-and-Causal-Inference/04-Variance-Reduction-CUPED-and-Stratification.md), [Experiment Pitfalls: SRM, Peeking, Novelty and Interference](../07-Experimentation-and-Causal-Inference/05-Experiment-Pitfalls-SRM-Peeking-Novelty-and-Interference.md) |
| 04 | [Case Study: Demand Forecasting](04-Case-Study-Demand-Forecasting.md) | case-study | core | solid | 4 | [Decomposition and Exponential Smoothing](../14-Time-Series-and-Forecasting/02-Decomposition-and-Exponential-Smoothing.md), [Forecasting with Machine Learning](../14-Time-Series-and-Forecasting/04-Forecasting-with-Machine-Learning.md), [Forecast Evaluation and Backtesting](../14-Time-Series-and-Forecasting/05-Forecast-Evaluation-and-Backtesting.md) |
| 05 | [Building a Data Science Portfolio](05-Building-a-Data-Science-Portfolio.md) | concept | foundation | solid | 2 | [End-to-End Project Checklist](01-End-to-End-Project-Checklist.md), [Reproducible Data Science Projects](../01-Foundations-and-Workflow/05-Reproducible-Data-Science-Projects.md) |

5 notes, about 16 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Distinguished-Engineer: Project Portfolio](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/07-Project-Portfolio/README.md) - software and systems project ideas that complement a data portfolio.
- [The-Distinguished-Engineer: Resume guide](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/06-Interview-Prep/02-Resume/resume_guide.md) - writing the resume bullets that point to your projects.
- [The-Distinguished-Engineer: Development Practices](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/10-Development-Practices/README.md) - testing, code review and CI for project code.
- [The-Quant-Prep: Hypothesis Testing and Multiple Comparisons](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/03-Hypothesis-Testing-and-Multiple-Comparisons.md) - the testing theory behind the A/B case study.
- [The-Quant-Prep: Time-Series Cross-Validation](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/02-Time-Series-Cross-Validation-Purging-Embargo.md) - purging and embargo, the finance-grade version of rolling-origin evaluation.
- [The-Data-Engineer](https://github.com/shreejitverma/The-Data-Engineer) - pipelines and warehouses for projects that outgrow a single machine.

## Labs

The archive holds the pre-2026 course notebooks, scripts and datasets.
Below are the most useful labs for each syllabus section, one line each.

### Projects and case studies

- [Archive churn table](../90-Archive/Legacy/data/churn.csv) - the 3,333-customer telecom dataset used by the churn case study.
- [DataCamp guided projects](../90-Archive/19-Projects/DataCamp-Projects) - six short complete projects: Nobel winners, handwashing, credit approvals, app market, Scala history, Super Bowl.
- [Unique Things](../90-Archive/19-Projects/Unique-Things) - about fifty small projects on self-collected data (YouTube, FRED, flights, chess cheating, Elden Ring), good models for original portfolio work.
- [School Budgeting case study](../90-Archive/08-Machine-Learning/Case-Study-School-Budgeting-with-Machine-Learning-in-Python) - a multi-label text and tabular classification project from raw data to an expert-level model.
- [Data Science With Python](../90-Archive/08-Machine-Learning/Data-Science-With-Python) - 15 paired lessons and projects ending in a capstone, the full workflow in small steps.
- [Kaggle Titanic](../90-Archive/08-Machine-Learning/Kaggle) - the classic first competition notebook, useful for comparing your workflow with a well-known baseline.

### 01 Foundations and Workflow

- [Data Scientist Roadmap](../90-Archive/18-Career/Data-Scientist-Roadmap) - a ten-part topic map from fundamentals and statistics to big data and toolbox.
- [Data Scientist Career Path](../90-Archive/18-Career/Data-Scientist-Career-Path) - a Codecademy-style 14-module path from Python to SQL interview prep.

### 02 Math for Data Science

- [Linear Algebra](../90-Archive/02-Math/Linear-Algebra) - a single notebook on vectors, matrices and decompositions with NumPy.
- [Maths for Machine Learning](../90-Archive/02-Math/Maths-For-Machine-Learning) - short notebooks on logarithms, the normal and log-normal distributions, percentiles, cosine similarity and the modified z-score.
- [Understanding Deep Learning companion](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/udlbook) - notebooks and slides for Prince's *Understanding Deep Learning*, strong on the math of networks.

### 03 Python Data Stack

- [NumPy](../90-Archive/03-Python/Numpy) - the *Python Data Science Handbook* chapter 2 notebooks: ufuncs, broadcasting, masks, fancy indexing.
- [pandas](../90-Archive/03-Python/Pandas) - handbook chapter 3 notebooks plus 21 short topic folders (groupby, merge, pivot, melt, time series, SQL).
- [Data Manipulation with pandas](../90-Archive/03-Python/Data-Manipulation-with-pandas) - scripts for slicing, aggregating and transforming DataFrames.
- [Joining Data with pandas](../90-Archive/03-Python/Joining-Data-with-pandas) - slides on merge types, filtering joins and `merge_asof`.
- [Analyzing Police Activity with pandas](../90-Archive/03-Python/Analyzing-Police-Activity-with-pandas) - a full pandas analysis of traffic stops and weather.
- [Writing Efficient Python Code](../90-Archive/03-Python/Writing-Efficient-Python-Code) - slides and data on profiling and vectorizing.
- [R courses](../90-Archive/03-R) - intermediate R, importing data, efficient and parallel R.

### 04 Data Acquisition and Wrangling

- [Cleaning Data in Python](../90-Archive/04-Data-Wrangling/Cleaning-Data-in-Python) - scripts for common data problems, text and categorical cleanup, and record linkage.
- [Working with Dates and Times](../90-Archive/04-Data-Wrangling/Working-with-Dates-and-Times-in-Python) - date arithmetic, time zones and daylight saving in Python and pandas.
- [Regular expressions](../90-Archive/04-Data-Wrangling/RegEx) - a regex notebook with worked patterns.
- [Importing data](../90-Archive/04-Data-Wrangling/Introduction-to-Importing-Data-in-Python) and [from the web and APIs](../90-Archive/04-Data-Wrangling/Intermediate-Importing-Data-in-Python) - flat files, Excel, SQL, HTTP requests and JSON APIs.
- [Introduction to Databases in Python](../90-Archive/04-Data-Wrangling/Introduction-to-Databases-in-Python) - SQLAlchemy slides and data.
- [Outlier detection](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/FeatureEngineering) - percentile, z-score and IQR outlier removal notebooks.

### 05 EDA and Visualization

- [Matplotlib](../90-Archive/05-EDA-and-Visualization/MatPlotLib) - handbook chapter 4 notebooks plus short topic folders (bar, histogram, legends, subplots).
- [Data Visualization](../90-Archive/05-EDA-and-Visualization/Data-Visualization) - Matplotlib, Seaborn and Plotly notebook collections.
- [Exploratory Data Analysis in Python](../90-Archive/05-EDA-and-Visualization/Exploratory-Data-Analysis-in-Python) - read, clean and validate, distributions, relationships and multivariate thinking.
- [Intermediate Seaborn](../90-Archive/05-EDA-and-Visualization/Intermediate-Data-Visualization-with-Seaborn) - data-aware grids, customization and additional plot types.
- [Churn EDA](../90-Archive/05-EDA-and-Visualization/Data-Analysis) - a churn notebook and measurement script to compare with the churn case study.

### 06 Statistics for Data Science

- [Statistical Thinking in Python, Part 1](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-1) - graphical and quantitative EDA and discrete and continuous distributions by simulation.
- [Statistical Thinking in Python, Part 2](../90-Archive/06-Statistics/Statistical-Thinking-in-Python-Part-2) - parameter estimation, bootstrap intervals and permutation-based hypothesis tests.
- [Think Stats in SciPy](../90-Archive/06-Statistics/SciPy) - effect sizes, hypothesis testing and sampling on the NSFG pregnancy data.

### 07 Experimentation and Causal Inference

- [Hypothesis testing module](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing) - testing sample statistics, testing associations and experimental design.
- [Multi-armed bandit](../90-Archive/14-Time-Series/Time-Series-Analysis/Multi%20Arm%20Bandit.ipynb) - epsilon-greedy and UCB strategies compared by simulation.

### 08 Machine Learning Foundations

- [Train-test split](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/6_train_test_split), [k-fold CV](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/12_KFold_Cross_Validation) and [grid search](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/15_gridsearch) - short codebasics notebooks with exercises.
- [One-hot encoding](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/5_one_hot_encoding) and [saving models](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/4_save_model) - encoding categoricals and persisting with pickle and joblib.
- [scikit-learn validation](../90-Archive/08-Machine-Learning/Scikit-Learn) - handbook notebooks on validation curves, learning curves and model selection.
- [Supervised Learning with scikit-learn](../90-Archive/08-Machine-Learning/Supervised-Learning-with-Scikit-Learn) - classification, regression, fine-tuning, preprocessing and pipelines.
- [Precision and recall](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/12_precision_recall) and [imbalanced data](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/14_imbalanced) - metric and resampling notebooks.

### 09 Supervised Learning

- [Machine Learning codebasics](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics) - one folder per algorithm (linear and logistic regression, trees, SVM, random forest, naive Bayes, kNN, bagging, regularization) with exercises.
- [Tree-Based Models](../90-Archive/08-Machine-Learning/Machine-Learning-with-Tree-Based-Models-in-Python) - CART, bias-variance, bagging, random forests, boosting and tuning.
- [Machine Learning With Python](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python) - lesson and project notebook pairs from kNN and SVM to neural networks and NLP.

### 10 Unsupervised Learning

- [Unsupervised Learning in Python](../90-Archive/08-Machine-Learning/Unsupervised-Learning-in-Python) - clustering, hierarchical clustering and t-SNE, PCA and NMF.
- [Cluster Analysis in Python](../90-Archive/08-Machine-Learning/Cluster-Analysis-in-Python) - hierarchical and k-means clustering with SciPy and real-world examples.
- [k-means](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/13_kmeans) and [PCA](../90-Archive/08-Machine-Learning/Machine-Learning-Codebasics/18_PCA) - short codebasics notebooks.

### 11 Deep Learning

- [Deep Learning codebasics](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics) - per-topic folders: activations, loss, gradient descent, a network from scratch, dropout, CNNs, augmentation, transfer learning.
- [Neural network from scratch](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/7_nn_from_scratch) - forward and backward passes by hand.
- [PyTorch lesson](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python/09%20-%20Lesson%20-%20PyTorch.ipynb) - tensors, autograd and a training loop.

### 12 Natural Language Processing

- [NLP cheat sheet](../90-Archive/12-NLP/NLP) - a large notebook covering preprocessing, vectorization, embeddings and transformers, plus a tokenizers notebook.
- [Word embeddings](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/22_word_embedding) - training embeddings with Keras.
- [Text categorization](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python/12%20-%20Lesson%20-%20Text%20Categorization.ipynb) and [Word2Vec project](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python/14%20-%20Project%20-%20Word2Vec.ipynb) - classic NLP notebooks.

### 13 Computer Vision

- [OpenCV course](../90-Archive/13-Computer-Vision/opencv) - basics, transforms, color spaces, thresholds, edges, face detection and a Simpsons classifier capstone.
- [CNN on CIFAR-10](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/16_cnn_cifar10_small_image_classification), [augmentation](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/17_data_augmentation) and [transfer learning](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/18_transfer_learning) - image classification in Keras.

### 14 Time Series and Forecasting

- [Time Series Analysis](../90-Archive/14-Time-Series/Time-Series-Analysis) - notebooks on preprocessing, ADF tests, AR, MA, ARMA, SARIMA, VAR, GARCH, STL and anomaly detection.
- [Forecasting with XGBoost](../90-Archive/14-Time-Series/Time-Series-Analysis/time-series-forecasting-with-xgboost-pt2.ipynb) - lag features and cross-validation on hourly energy data.
- [Grocery sales example](../90-Archive/14-Time-Series/Time-Series-Analysis/examples/grocery_sales) - orange-juice sales forecast with AutoARIMA, LightGBM and a dilated CNN, from data preparation to tuning, in Python and R.

### 15 Applied Domains

- [Python for Finance: Risk and Return](../90-Archive/15-Finance/Python-For-Finance-Risk-And-Return) - volatility, Sharpe ratio, Monte Carlo efficient frontier, beta and CAPM.
- [Python for Financial Analysis](../90-Archive/15-Finance/Python-For-Financial-Analysis) - buy-and-hold, portfolios and backtesting simple strategies.
- [Financial Data Analysis With Python](../90-Archive/15-Finance/Financial-Data-Analysis-With-Python) - a longer course on market data analysis.
- [Reinforcement learning lesson](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python/04%20-%20Lesson%20-%20Reinforcement%20Learning.ipynb) and [information retrieval lesson](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python/13%20-%20Lesson%20-%20Information%20Retrieval%20%28IR%29.ipynb) - starting points for RL and search ranking.

### 17 ML in Production and big data

- [Spark](../90-Archive/17-Big-Data-and-Cloud/Spark), [MapReduce](../90-Archive/17-Big-Data-and-Cloud/MapReduce) and [AWS](../90-Archive/17-Big-Data-and-Cloud/AWS) - notebooks on PySpark and HDFS, MapReduce with mrjob, and AWS basics.

### 18 Interview Playbook

- [SQL for interview prep](../90-Archive/18-Career/Data-Scientist-Career-Path/14.%20SQL%20for%20Interview%20Prep) - aggregates, multi-table queries, window functions and interview-style questions.

### 20 Resources

- [Data Science Resources](../90-Archive/20-Resources/Data-Science-Resources) and [the 2023 link collection](../90-Archive/Legacy/README-2023-link-collection.md) - the raw link lists that [20-Resources](../20-Resources/README.md) curates.
