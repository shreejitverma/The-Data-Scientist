---
type: reference
status: solid
sources: []
---

# Books

The books worth owning or bookmarking, grouped by the section of this vault they support.
Each entry says why it earns its place; a link appears only where the authors host a free official edition or a companion site, and every link was checked to resolve.
Start with the first book in a section; the rest are for depth.

> [!tip] If you read only five
> *An Introduction to Statistical Learning*, *Python for Data Analysis*, *Trustworthy Online Controlled Experiments*, *Forecasting: Principles and Practice* and *Designing Machine Learning Systems* cover most of what a working data scientist is asked to do.

## 01 Foundations and workflow

- Provost and Fawcett, *Data Science for Business* (O'Reilly 2013): the best book on framing problems and judging models by expected value.
- Peng and Matsui, *The Art of Data Science* ([free online](https://bookdown.org/rdpeng/artofdatascience/)): the epicycles of analysis, written by working statisticians.
- Wickham, Cetinkaya-Rundel and Grolemund, *R for Data Science* 2nd ed ([free online](https://r4ds.hadley.nz/)): the whole import-tidy-transform-visualize-model loop, useful even if you work in Python.
- Rafael Irizarry, *Introduction to Data Science* ([free online](https://rafalab.dfci.harvard.edu/dsbook-part-1/)): case-driven statistics and wrangling from a Harvard course.

## 02 Math for data science

- Deisenroth, Faisal and Ong, *Mathematics for Machine Learning* (Cambridge 2020, [free online](https://mml-book.github.io/)): linear algebra, calculus, probability and optimization exactly as ML uses them.
- Gilbert Strang, *Introduction to Linear Algebra* ([book site](https://math.mit.edu/~gs/linearalgebra/)): the clearest route to the four subspaces and the SVD.
- Boyd and Vandenberghe, *Convex Optimization* (Cambridge 2004, [free online](https://web.stanford.edu/~boyd/cvxbook/)): the reference for convexity, duality and why many ML losses are easy.
- Blitzstein and Hwang, *Introduction to Probability* 2nd ed ([book site](http://probabilitybook.net/)): the Harvard Stat 110 text, full of story proofs.
- David MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge 2003, [free online](https://www.inference.org.uk/itila/book.html)): entropy and coding with a learning-machine viewpoint.

## 03 Python data stack

- Wes McKinney, *Python for Data Analysis* 3rd ed (O'Reilly 2022, [free online](https://wesmckinney.com/book/)): pandas explained by its creator.
- Jake VanderPlas, *Python Data Science Handbook* ([free online](https://jakevdp.github.io/PythonDataScienceHandbook/)): NumPy, pandas, Matplotlib and scikit-learn in one compact tour.
- Gorelick and Ozsvald, *High Performance Python* 2nd ed (O'Reilly 2020): profiling first, then vectorization, compilation and parallelism.
- Matt Harrison, *Effective Pandas* (2021): idiomatic method chaining and dtype discipline.

## 04 Data acquisition and wrangling

- Kuhn and Johnson, *Feature Engineering and Selection* (CRC 2019, [free online](https://www.feat.engineering/)): the practical book on encoding, transforming and selecting predictors, with missing data chapters.
- Stef van Buuren, *Flexible Imputation of Missing Data* 2nd ed (CRC 2018, [free online](https://stefvanbuuren.name/fimd/)): missing-data mechanisms and multiple imputation by the author of MICE.
- Peter Christen, *Data Matching* (Springer 2012): record linkage and deduplication, from blocking to Fellegi-Sunter.

## 05 EDA and visualization

- Claus Wilke, *Fundamentals of Data Visualization* (O'Reilly 2019, [free online](https://clauswilke.com/dataviz/)): how to choose a chart and get color, proportion and uncertainty right.
- Kieran Healy, *Data Visualization: A Practical Introduction* (Princeton 2018, [free online](https://socviz.co/)): grammar-of-graphics thinking with worked code.
- Edward Tufte, *The Visual Display of Quantitative Information* 2nd ed ([publisher](https://www.edwardtufte.com/book/the-visual-display-of-quantitative-information/)): data-ink, chartjunk and graphical integrity.
- Cole Nussbaumer Knaflic, *Storytelling with Data* (Wiley 2015, [book site](https://www.storytellingwithdata.com/books)): turning an analysis into a message for a business audience.
- John Tukey, *Exploratory Data Analysis* (Addison-Wesley 1977): the origin of EDA as a discipline.
- Rohan Alexander, *Telling Stories with Data* ([free online](https://tellingstorieswithdata.com/)): reproducible workflow from data gathering to a written report.

## 06 Statistics for data science

- Bruce, Bruce and Gedeck, *Practical Statistics for Data Scientists* 2nd ed (O'Reilly 2020, [code](https://github.com/gedeck/practical-statistics-for-data-scientists)): the statistics a data scientist actually uses, in Python and R.
- Adhikari, DeNero and Wagner, *Computational and Inferential Thinking* ([free online](https://www.inferentialthinking.com/)): simulation-first inference from Berkeley's Data 8.
- Diez, Cetinkaya-Rundel and Barr, *OpenIntro Statistics* ([free online](https://www.openintro.org/book/os/)): a rigorous free introductory text.
- Allen Downey, *Think Stats* 3rd ed ([free online](https://greenteapress.com/wp/think-stats-3e/)) and *Think Bayes* 2nd ed ([free online](https://allendowney.github.io/ThinkBayes2/)): statistics and Bayes through Python code.
- Gelman, Hill and Vehtari, *Regression and Other Stories* (Cambridge 2020, [examples](https://avehtari.github.io/ROS-Examples/)): applied regression with simulation and honest uncertainty.
- Richard McElreath, *Statistical Rethinking* 2nd ed (CRC 2020, [book site](https://xcelab.net/rm/)): the most readable route into Bayesian modeling and causal thinking.
- Gelman et al, *Bayesian Data Analysis* 3rd ed ([free PDF](https://sites.stat.columbia.edu/gelman/book/)): the reference for the applied Bayesian workflow.
- Johnson, Ott and Dogucu, *Bayes Rules!* ([free online](https://www.bayesrulesbook.com/)): a gentle Bayesian introduction.
- Cameron Davidson-Pilon, *Bayesian Methods for Hackers* ([free online](https://camdavidsonpilon.github.io/Probabilistic-Programming-and-Bayesian-Methods-for-Hackers/)): probabilistic programming by example.
- Efron and Hastie, *Computer Age Statistical Inference* (Cambridge 2016, [free online](https://hastie.su.domains/CASI/)): how bootstrap, empirical Bayes and modern methods relate to classical inference.
- Frank Harrell, *Regression Modeling Strategies* 2nd ed (Springer 2015): model building, splines, validation and the case against stepwise selection.
- Alan Agresti, *Categorical Data Analysis* 3rd ed (Wiley 2013): contingency tables and GLMs for counts and proportions.
- Larry Wasserman, *All of Statistics* (Springer 2004): a dense one-volume tour of mathematical statistics.

## 07 Experimentation and causal inference

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (Cambridge 2020, [book site](https://experimentguide.com/)): the A/B testing handbook from Microsoft, Google and LinkedIn practice.
- Hernán and Robins, *Causal Inference: What If* (CRC 2020, [free online](https://miguelhernan.org/whatifbook)): potential outcomes, g-methods and target-trial emulation.
- Scott Cunningham, *Causal Inference: The Mixtape* (Yale 2021, [free online](https://mixtape.scunning.com/)): DAGs, matching, DiD, RD, IV and synthetic control with code.
- Nick Huntington-Klein, *The Effect* (CRC 2021, [free online](https://theeffectbook.net/)): research design for causal questions, very readable.
- Matheus Facure, *Causal Inference for the Brave and True* ([free online](https://matheusfacure.github.io/python-causality-handbook/)): causal methods in Python, including CATE and uplift.
- Angrist and Pischke, *Mostly Harmless Econometrics* (Princeton 2009, [book site](https://www.mostlyharmlesseconometrics.com/)): regression, IV, DiD and RD as an empiricist's toolkit.
- Pearl, Glymour and Jewell, *Causal Inference in Statistics: A Primer* (Wiley 2016): the shortest serious introduction to DAGs and do-calculus.
- Imbens and Rubin, *Causal Inference for Statistics, Social, and Biomedical Sciences* (Cambridge 2015): the potential-outcomes reference.
- Lattimore and Szepesvári, *Bandit Algorithms* (Cambridge 2020, [free PDF](https://tor-lattimore.com/downloads/book/book.pdf)): the theory behind UCB and Thompson sampling.

## 08 Machine learning foundations

- James, Witten, Hastie, Tibshirani and Taylor, *An Introduction to Statistical Learning with Applications in Python* (Springer 2023, [free online](https://www.statlearning.com/)): the first ML book to read.
- Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* 2nd ed (Springer 2009, [free online](https://hastie.su.domains/ElemStatLearn/)): the graduate companion to ISL.
- Kevin Murphy, *Probabilistic Machine Learning: An Introduction* (MIT 2022, [free online](https://probml.github.io/pml-book/book1.html)): modern, probabilistic, comprehensive.
- Christopher Bishop, *Pattern Recognition and Machine Learning* (Springer 2006, [free PDF](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/)): the Bayesian classic.
- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow* 3rd ed (O'Reilly 2022, [code](https://github.com/ageron/handson-ml3)): the most practical end-to-end ML book.
- Raschka, Liu and Mirjalili, *Machine Learning with PyTorch and Scikit-Learn* (Packt 2022, [code](https://github.com/rasbt/machine-learning-book)): from scikit-learn pipelines to PyTorch.
- Kuhn and Johnson, *Applied Predictive Modeling* (Springer 2013): resampling, tuning and the craft of predictive modeling.
- Christoph Molnar, *Interpretable Machine Learning* ([free online](https://christophm.github.io/interpretable-ml-book/)): permutation importance, PDP, SHAP and LIME with their failure modes.

## 09 and 10 Supervised and unsupervised learning

- Hastie, Tibshirani and Wainwright, *Statistical Learning with Sparsity* ([free online](https://web.stanford.edu/~hastie/StatLearnSparsity/)): the lasso and its relatives in depth.
- Kuhn and Silge, *Tidy Modeling with R* ([free online](https://www.tmwr.org/)): a clean, principled modeling workflow that transfers to scikit-learn.
- ISL, ESL and Murphy above cover trees, boosting, SVMs, clustering, mixtures and PCA; read the matching chapter alongside each note.

## 11 Deep learning

- Simon Prince, *Understanding Deep Learning* (MIT 2023, [free online](https://udlbook.github.io/udlbook/)): the clearest modern textbook, from backprop to diffusion.
- Zhang, Lipton, Li and Smola, *Dive into Deep Learning* ([free online](https://d2l.ai/)): every idea with runnable PyTorch code.
- Goodfellow, Bengio and Courville, *Deep Learning* (MIT 2016, [free online](https://www.deeplearningbook.org/)): the foundational reference.
- Bishop and Bishop, *Deep Learning: Foundations and Concepts* (Springer 2024, [book site](https://www.bishopbook.com/)): a rigorous probabilistic treatment.
- Michael Nielsen, *Neural Networks and Deep Learning* ([free online](http://neuralnetworksanddeeplearning.com/)): the best first explanation of backpropagation.
- Howard and Gugger, *Deep Learning for Coders with fastai and PyTorch* (O'Reilly 2020, [free notebooks](https://github.com/fastai/fastbook)): top-down, practical training recipes.
- François Chollet, *Deep Learning with Python* ([publisher](https://www.manning.com/books/deep-learning-with-python-third-edition)): intuition-first Keras introduction.

## 12 Natural language processing

- Jurafsky and Martin, *Speech and Language Processing* 3rd ed draft ([free online](https://web.stanford.edu/~jurafsky/slp3/)): the NLP textbook, kept current.
- Tunstall, von Werra and Wolf, *Natural Language Processing with Transformers* (O'Reilly 2022, [notebooks](https://github.com/nlp-with-transformers/notebooks)): Hugging Face in practice.
- Manning, Raghavan and Schütze, *Introduction to Information Retrieval* (Cambridge 2008): TF-IDF, BM25 and retrieval evaluation.
- Silge and Robinson, *Text Mining with R* ([free online](https://www.tidytextmining.com/)): tidy text analysis, sentiment and topic models.
- Sebastian Raschka, *Build a Large Language Model (From Scratch)* (Manning 2024, [code](https://github.com/rasbt/LLMs-from-scratch)): a GPT built and fine-tuned step by step.

## 13 Computer vision

- Richard Szeliski, *Computer Vision: Algorithms and Applications* 2nd ed (Springer 2022, [free online](https://szeliski.org/Book/)): the classical and modern vision reference.
- Prince and the d2l chapters above cover CNNs, detection and segmentation at the level the notes need.

## 14 Time series and forecasting

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice* 3rd ed ([free online](https://otexts.com/fpp3/)): the forecasting workflow, ETS, ARIMA and evaluation.
- Box, Jenkins, Reinsel and Ljung, *Time Series Analysis: Forecasting and Control* 5th ed (Wiley 2015): the original Box-Jenkins method.
- Aileen Nielsen, *Practical Time Series Analysis* (O'Reilly 2019): data handling, feature engineering and ML for time series in Python.

## 15 Applied domains

- Charu Aggarwal, *Recommender Systems: The Textbook* (Springer 2016): collaborative filtering, matrix factorization and evaluation.
- Easley and Kleinberg, *Networks, Crowds, and Markets* (Cambridge 2010, [free online](https://www.cs.cornell.edu/home/kleinber/networks-book/)): graph structure, centrality and network effects.
- Sutton and Barto, *Reinforcement Learning: An Introduction* 2nd ed (MIT 2018, [free online](http://incompleteideas.net/book/the-book-2nd.html)): the RL textbook.
- Lovelace, Nowosad and Muenchow, *Geocomputation with R* and Dorman et al, *Geocomputation with Python* ([free online](https://geocompx.org/)): projections, spatial joins and spatial data science.

## 16 Product analytics

- Croll and Yoskovitz, *Lean Analytics* (O'Reilly 2013): one metric that matters and stage-appropriate metrics.
- Kohavi, Tang and Xu (section 07) is also the best book on metric design for products.

## 17 ML in production

- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly 2022, [book site](https://huyenchip.com/books/)): data, features, deployment, monitoring and drift for practitioners.
- Andriy Burkov, *Machine Learning Engineering* (2020, [book site](https://www.mlebook.com/)): the end-to-end engineering of ML projects.
- Lakshmanan, Robinson and Munn, *Machine Learning Design Patterns* (O'Reilly 2020): named solutions to recurring ML problems.
- Barocas, Hardt and Narayanan, *Fairness and Machine Learning* (MIT 2023, [free online](https://fairmlbook.org/)): fairness criteria, their incompatibilities and their limits.
- Dwork and Roth, *The Algorithmic Foundations of Differential Privacy* (2014): the reference for the Laplace mechanism and privacy budgets.

## 18 Interview playbook

- Chip Huyen, *Introduction to Machine Learning Interviews* ([free online](https://huyenchip.com/ml-interviews-book/)): the ML interview process and a large question bank.
- Singh and Huo, *Ace the Data Science Interview* (2021, [book site](https://www.acethedatascienceinterview.com/)): probability, statistics, SQL, ML and product questions with solutions.
- Aminian and Xu, *Machine Learning System Design Interview* (ByteByteGo 2023): worked ML system design cases.

## Covered in other vaults

- Quant finance, probability puzzles and stochastic calculus books live in [The-Quant-Prep books list](https://github.com/shreejitverma/The-Quant-Prep/blob/main/15-Resources/Books.md).
- Software engineering, system design and LLM engineering books live in [The-Distinguished-Engineer](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/README.md).
