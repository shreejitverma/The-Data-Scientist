---
type: reference
status: solid
sources: []
---

# Papers Every Data Scientist Should Read

The papers behind the methods this vault teaches, grouped by topic, one line on why each matters.
Titles link to arXiv, the publisher's DOI or the official proceedings page; every link was checked to resolve to the right paper.
Read the abstract, the main figure and the experiments first; read the proofs only when you need them.

> [!tip] Start here
> Breiman's "Two Cultures", Kohavi et al on controlled experiments, Sculley et al on technical debt, Kaufman et al on leakage and Wickham on tidy data change how you work in a week.

## The discipline

- Breiman (2001), [Statistical Modeling: The Two Cultures](https://doi.org/10.1214/ss/1009213726), *Statistical Science*: prediction versus inference, and why both matter.
- Donoho (2017), [50 Years of Data Science](https://doi.org/10.1080/10618600.2017.1384734), *JCGS*: what data science is and how it grew out of statistics.
- Wickham (2014), [Tidy Data](https://www.jstatsoft.org/article/view/v059i10), *Journal of Statistical Software*: one observation per row, one variable per column, and why that simplifies everything.
- Wilson et al (2017), [Good enough practices in scientific computing](https://doi.org/10.1371/journal.pcbi.1005510), *PLOS Computational Biology*: the minimum reproducibility habits for any analysis.
- Sandve et al (2013), [Ten Simple Rules for Reproducible Computational Research](https://doi.org/10.1371/journal.pcbi.1003285), *PLOS Computational Biology*: a checklist for reproducible results.
- Ioannidis (2005), [Why Most Published Research Findings Are False](https://doi.org/10.1371/journal.pmed.0020124), *PLOS Medicine*: low power plus many tests plus flexibility yields false findings.
- Simmons, Nelson and Simonsohn (2011), [False-Positive Psychology](https://doi.org/10.1177/0956797611417632), *Psychological Science*: how researcher degrees of freedom manufacture significance.

## Statistics and inference

- Efron (1979), [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552), *Annals of Statistics*: the bootstrap.
- Benjamini and Hochberg (1995), [Controlling the False Discovery Rate](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x), *JRSS B*: the FDR procedure for many simultaneous tests.
- Wasserstein and Lazar (2016), [The ASA Statement on p-Values](https://doi.org/10.1080/00031305.2016.1154108), *The American Statistician*: what a p-value does and does not mean.
- Lakens (2013), [Calculating and reporting effect sizes](https://doi.org/10.3389/fpsyg.2013.00863), *Frontiers in Psychology*: a practical primer on Cohen's d and friends.
- Nelder and Wedderburn (1972), [Generalized Linear Models](https://doi.org/10.2307/2344614), *JRSS A*: one framework for logistic, Poisson and gamma regression.
- Bates, Mächler, Bolker and Walker (2015), [Fitting Linear Mixed-Effects Models Using lme4](https://doi.org/10.18637/jss.v067.i01), *Journal of Statistical Software*: the reference implementation and exposition of mixed models.
- Gelman (2006), [Prior distributions for variance parameters in hierarchical models](https://doi.org/10.1214/06-BA117A), *Bayesian Analysis*: weakly informative priors in practice.
- Gelman et al (2020), [Bayesian Workflow](https://arxiv.org/abs/2011.01808): the iterative build-check-revise loop for Bayesian models.
- Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021), [Rank-normalization, folding, and localization: an improved R-hat](https://arxiv.org/abs/1903.08008), *Bayesian Analysis*: the convergence diagnostic modern samplers report.
- Kaplan and Meier (1958), [Nonparametric Estimation from Incomplete Observations](https://doi.org/10.1080/01621459.1958.10501452), *JASA*: the survival curve estimator.
- Cox (1972), [Regression Models and Life-Tables](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x), *JRSS B*: proportional hazards regression.
- Dempster, Laird and Rubin (1977), [Maximum Likelihood from Incomplete Data via the EM Algorithm](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x), *JRSS B*: EM, behind mixtures and imputation.

## Data quality, missing data and wrangling

- Rubin (1976), [Inference and Missing Data](https://doi.org/10.1093/biomet/63.3.581), *Biometrika*: the MCAR, MAR and MNAR framework.
- van Buuren and Groothuis-Oudshoorn (2011), [mice: Multivariate Imputation by Chained Equations in R](https://doi.org/10.18637/jss.v045.i03), *Journal of Statistical Software*: chained-equations imputation explained by its authors.
- Fellegi and Sunter (1969), [A Theory for Record Linkage](https://doi.org/10.1080/01621459.1969.10501049), *JASA*: probabilistic entity resolution.
- Kaufman, Rosset, Perlich and Stitelman (2012), [Leakage in Data Mining](https://doi.org/10.1145/2382577.2382579), *ACM TKDD*: how leakage happens and how to detect it.

## Visualization

- Cleveland and McGill (1984), [Graphical Perception](https://doi.org/10.1080/01621459.1984.10478080), *JASA*: the experimental ranking of visual encodings.
- Anscombe (1973), [Graphs in Statistical Analysis](https://doi.org/10.1080/00031305.1973.10478966), *The American Statistician*: the quartet that shows why you must plot.
- Wickham (2010), [A Layered Grammar of Graphics](https://doi.org/10.1198/jcgs.2009.07098), *JCGS*: the theory behind ggplot2 and its Python descendants.
- Freedman and Diaconis (1981), [On the histogram as a density estimator](https://doi.org/10.1007/BF01025868), *Z. Wahrscheinlichkeitstheorie*: the bin-width rule.

## Experimentation

- Kohavi, Longbotham, Sommerfield and Henne (2009), [Controlled experiments on the web: survey and practical guide](https://doi.org/10.1007/s10618-008-0114-1), *Data Mining and Knowledge Discovery*: the founding A/B testing paper.
- Deng, Xu, Kohavi and Walker (2013), [Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data](https://doi.org/10.1145/2433396.2433413), *WSDM*: CUPED.
- Xu et al (2015), [From Infrastructure to Culture: A/B Testing Challenges in Large Scale Social Networks](https://doi.org/10.1145/2783258.2788602), *KDD*: how LinkedIn built experimentation at scale.
- Fabijan et al (2019), [Diagnosing Sample Ratio Mismatch in Online Controlled Experiments](https://doi.org/10.1145/3292500.3330722), *KDD*: SRM taxonomy and checks.
- Johari, Pekelis and Walsh (2015), [Always Valid Inference: Bringing Sequential Analysis to A/B Testing](https://arxiv.org/abs/1512.04922): why peeking breaks p-values and how mSPRT fixes it.
- Auer, Cesa-Bianchi and Fischer (2002), [Finite-time Analysis of the Multiarmed Bandit Problem](https://doi.org/10.1023/A:1013689704352), *Machine Learning*: UCB1.
- Russo, Van Roy, Kazerouni, Osband and Wen (2018), [A Tutorial on Thompson Sampling](https://arxiv.org/abs/1707.02038): the bandit algorithm most teams ship.

## Causal inference

- Rubin (1974), [Estimating causal effects of treatments in randomized and nonrandomized studies](https://doi.org/10.1037/h0037350), *Journal of Educational Psychology*: the potential-outcomes framework.
- Holland (1986), [Statistics and Causal Inference](https://doi.org/10.1080/01621459.1986.10478354), *JASA*: "no causation without manipulation".
- Pearl (1995), [Causal diagrams for empirical research](https://doi.org/10.1093/biomet/82.4.669), *Biometrika*: DAGs and the back-door criterion.
- Rosenbaum and Rubin (1983), [The central role of the propensity score in observational studies for causal effects](https://doi.org/10.1093/biomet/70.1.41), *Biometrika*: the propensity score.
- Robins, Rotnitzky and Zhao (1994), [Estimation of Regression Coefficients When Some Regressors Are Not Always Observed](https://doi.org/10.1080/01621459.1994.10476818), *JASA*: the origin of doubly robust estimation.
- Austin (2011), [An Introduction to Propensity Score Methods for Reducing the Effects of Confounding in Observational Studies](https://doi.org/10.1080/00273171.2011.568786), *Multivariate Behavioral Research*: the practical tutorial, including balance diagnostics.
- Angrist, Imbens and Rubin (1996), [Identification of Causal Effects Using Instrumental Variables](https://doi.org/10.1080/01621459.1996.10476902), *JASA*: IV and the LATE.
- Imbens and Lemieux (2008), [Regression discontinuity designs: A guide to practice](https://doi.org/10.1016/j.jeconom.2007.05.001), *Journal of Econometrics*: RD in practice.
- Abadie, Diamond and Hainmueller (2010), [Synthetic Control Methods for Comparative Case Studies](https://doi.org/10.1198/jasa.2009.ap08746), *JASA*: synthetic control.
- Goodman-Bacon (2021), [Difference-in-differences with variation in treatment timing](https://doi.org/10.1016/j.jeconom.2021.03.014), *Journal of Econometrics*: why two-way fixed effects fails under staggered adoption.
- Callaway and Sant'Anna (2021), [Difference-in-Differences with Multiple Time Periods](https://arxiv.org/abs/1803.09015), *Journal of Econometrics*: the fix for staggered DiD.
- Chernozhukov et al (2018), [Double/Debiased Machine Learning for Treatment and Structural Parameters](https://arxiv.org/abs/1608.00060), *Econometrics Journal*: ML nuisance models without biased effects.
- Wager and Athey (2018), [Estimation and Inference of Heterogeneous Treatment Effects using Random Forests](https://arxiv.org/abs/1510.04342), *JASA*: causal forests.
- Künzel, Sekhon, Bickel and Yu (2019), [Meta-learners for Estimating Heterogeneous Treatment Effects using Machine Learning](https://arxiv.org/abs/1706.03461), *PNAS*: S, T and X learners.

## Machine learning foundations and evaluation

- Tibshirani (1996), [Regression Shrinkage and Selection via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x), *JRSS B*: L1 regularization.
- Cawley and Talbot (2010), [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/papers/v11/cawley10a.html), *JMLR*: why you need nested cross-validation.
- Bergstra and Bengio (2012), [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html), *JMLR*: random beats grid when few hyperparameters matter.
- Snoek, Larochelle and Adams (2012), [Practical Bayesian Optimization of Machine Learning Algorithms](https://arxiv.org/abs/1206.2944), *NeurIPS*: GP-based tuning.
- Li, Jamieson, DeSalvo, Rostamizadeh and Talwalkar (2018), [Hyperband](https://arxiv.org/abs/1603.06560), *JMLR*: bandit-based early stopping for tuning.
- Akiba et al (2019), [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902), *KDD*: define-by-run search spaces and pruning.
- Chawla, Bowyer, Hall and Kegelmeyer (2002), [SMOTE: Synthetic Minority Over-sampling Technique](https://arxiv.org/abs/1106.1813), *JAIR*: the oversampling method everyone cites.
- Fawcett (2006), [An introduction to ROC analysis](https://doi.org/10.1016/j.patrec.2005.10.010), *Pattern Recognition Letters*: the ROC reference.
- Saito and Rehmsmeier (2015), [The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets](https://doi.org/10.1371/journal.pone.0118432), *PLOS ONE*: PR curves for rare events.
- Niculescu-Mizil and Caruana (2005), [Predicting Good Probabilities with Supervised Learning](https://doi.org/10.1145/1102351.1102430), *ICML*: which models are calibrated and how Platt and isotonic fix the rest.
- Guo, Pleiss, Sun and Weinberger (2017), [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599), *ICML*: deep nets are overconfident; temperature scaling helps.
- Belkin, Hsu, Ma and Mandal (2019), [Reconciling modern machine learning practice and the bias-variance trade-off](https://arxiv.org/abs/1812.11118), *PNAS*: double descent.
- Zhang, Bengio, Hardt, Recht and Vinyals (2017), [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530), *ICLR*: networks can memorize random labels.

## Interpretability

- Ribeiro, Singh and Guestrin (2016), ["Why Should I Trust You?": Explaining the Predictions of Any Classifier](https://arxiv.org/abs/1602.04938), *KDD*: LIME.
- Lundberg and Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874), *NeurIPS*: SHAP.

## Supervised learning

- Breiman (1996), [Bagging Predictors](https://doi.org/10.1007/BF00058655), *Machine Learning*: bootstrap aggregation.
- Breiman (2001), [Random Forests](https://doi.org/10.1023/A:1010933404324), *Machine Learning*: the default strong baseline for tabular data.
- Friedman (2001), [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451), *Annals of Statistics*: gradient boosting.
- Friedman (2002), [Stochastic Gradient Boosting](https://doi.org/10.1016/S0167-9473%2801%2900065-2), *Computational Statistics and Data Analysis*: row subsampling in boosting.
- Wolpert (1992), [Stacked Generalization](https://doi.org/10.1016/S0893-6080%2805%2980023-1), *Neural Networks*: stacking.
- Chen and Guestrin (2016), [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754), *KDD*: regularized boosting engineered for scale.
- Ke et al (2017), [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), *NeurIPS*: histogram splits, GOSS and leaf-wise growth.
- Prokhorenkova, Gusev, Vorobev, Dorogush and Gulin (2018), [CatBoost: unbiased boosting with categorical features](https://arxiv.org/abs/1706.09516), *NeurIPS*: ordered boosting and target statistics.
- Grinsztajn, Oyallon and Varoquaux (2022), [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815), *NeurIPS Datasets and Benchmarks*: the evidence for GBDTs on tabular data.
- Shwartz-Ziv and Armon (2022), [Tabular Data: Deep Learning is Not All You Need](https://arxiv.org/abs/2106.03253), *Information Fusion*: the same conclusion from another benchmark.

## Unsupervised learning

- van der Maaten and Hinton (2008), [Visualizing Data using t-SNE](https://jmlr.org/papers/v9/vandermaaten08a.html), *JMLR*: t-SNE.
- McInnes, Healy and Melville (2018), [UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction](https://arxiv.org/abs/1802.03426): UMAP.
- Lee and Seung (1999), [Learning the parts of objects by non-negative matrix factorization](https://doi.org/10.1038/44565), *Nature*: NMF.
- Liu, Ting and Zhou (2008), [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17), *ICDM*: anomaly detection by random partitioning.
- Breunig, Kriegel, Ng and Sander (2000), [LOF: Identifying Density-Based Local Outliers](https://doi.org/10.1145/335191.335388), *SIGMOD*: local outlier factor.
- Schölkopf et al (2001), [Estimating the Support of a High-Dimensional Distribution](https://doi.org/10.1162/089976601750264965), *Neural Computation*: the one-class SVM.
- Han, Pei and Yin (2000), [Mining Frequent Patterns without Candidate Generation](https://doi.org/10.1145/335191.335372), *SIGMOD*: FP-growth.
- Ester, Kriegel, Sander and Xu (1996), "A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise", *KDD*: DBSCAN.
- Arthur and Vassilvitskii (2007), "k-means++: The Advantages of Careful Seeding", *SODA*: the default k-means initialization.

## Deep learning

- LeCun, Bottou, Bengio and Haffner (1998), [Gradient-Based Learning Applied to Document Recognition](https://doi.org/10.1109/5.726791), *Proceedings of the IEEE*: convolutional networks and LeNet.
- Hochreiter and Schmidhuber (1997), [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735), *Neural Computation*: the LSTM.
- Glorot and Bengio (2010), [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html), *AISTATS*: Xavier initialization.
- He, Zhang, Ren and Sun (2015), [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852), *ICCV*: He initialization and PReLU.
- Kingma and Ba (2015), [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980), *ICLR*: the default optimizer.
- Loshchilov and Hutter (2019), [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), *ICLR*: AdamW.
- Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov (2014), [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html), *JMLR*: dropout.
- Ioffe and Szegedy (2015), [Batch Normalization](https://arxiv.org/abs/1502.03167), *ICML*: batch norm.
- Ba, Kiros and Hinton (2016), [Layer Normalization](https://arxiv.org/abs/1607.06450): the normalization transformers use.
- Smith (2017), [Cyclical Learning Rates for Training Neural Networks](https://arxiv.org/abs/1506.01186), *WACV*: the learning-rate range test.
- Loshchilov and Hutter (2017), [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983), *ICLR*: cosine schedules.
- He, Zhang, Ren and Sun (2016), [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), *CVPR*: residual connections.
- Vaswani et al (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), *NeurIPS*: the transformer.
- Yosinski, Clune, Bengio and Lipson (2014), [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792), *NeurIPS*: the evidence behind transfer learning.
- Hu et al (2022), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), *ICLR*: parameter-efficient fine-tuning.
- Kingma and Welling (2014), [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), *ICLR*: the VAE and the reparameterization trick.
- Goodfellow et al (2014), [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661), *NeurIPS*: GANs.
- Radford, Metz and Chintala (2016), [Unsupervised Representation Learning with Deep Convolutional GANs](https://arxiv.org/abs/1511.06434), *ICLR*: DCGAN.
- Arjovsky, Chintala and Bottou (2017), [Wasserstein GAN](https://arxiv.org/abs/1701.07875), *ICML*: a more stable GAN objective.
- Heusel et al (2017), [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium](https://arxiv.org/abs/1706.08500), *NeurIPS*: introduces FID.
- Ho, Jain and Abbeel (2020), [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), *NeurIPS*: DDPM.
- Ho and Salimans (2022), [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598): guidance without a separate classifier.
- Rombach, Blattmann, Lorenz, Esser and Ommer (2022), [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752), *CVPR*: latent diffusion.

## NLP

- Mikolov, Chen, Corrado and Dean (2013), [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781): word2vec.
- Mikolov et al (2013), [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546), *NeurIPS*: negative sampling.
- Pennington, Socher and Manning (2014), [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/), *EMNLP*: GloVe.
- Bojanowski, Grave, Joulin and Mikolov (2017), [Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606), *TACL*: fastText.
- Bolukbasi et al (2016), [Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings](https://arxiv.org/abs/1607.06520), *NeurIPS*: bias in embeddings.
- Blei, Ng and Jordan (2003), [Latent Dirichlet Allocation](https://jmlr.org/papers/v3/blei03a.html), *JMLR*: LDA topic models.
- Sennrich, Haddow and Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909), *ACL*: BPE tokenization.
- Howard and Ruder (2018), [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146), *ACL*: ULMFiT and discriminative learning rates.
- Devlin, Chang, Lee and Toutanova (2019), [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805), *NAACL*: the encoder that defined NLP fine-tuning.
- Reimers and Gurevych (2019), [Sentence-BERT](https://arxiv.org/abs/1908.10084), *EMNLP*: sentence embeddings for semantic search.
- Brown et al (2020), [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), *NeurIPS*: GPT-3 and in-context learning.
- Gilardi, Alizadeh and Kubli (2023), [ChatGPT Outperforms Crowd-Workers for Text-Annotation Tasks](https://arxiv.org/abs/2303.15056), *PNAS*: LLMs as annotators.
- Zheng et al (2023), [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685), *NeurIPS*: when and how LLM judges agree with people.
- Järvelin and Kekäläinen (2002), [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418), *ACM TOIS*: nDCG.

## Computer vision

- Ronneberger, Fischer and Brox (2015), [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), *MICCAI*: U-Net.
- Ren, He, Girshick and Sun (2015), [Faster R-CNN](https://arxiv.org/abs/1506.01497), *NeurIPS*: two-stage detection with region proposals.
- Redmon, Divvala, Girshick and Farhadi (2016), [You Only Look Once](https://arxiv.org/abs/1506.02640), *CVPR*: one-stage detection.
- He, Gkioxari, Dollár and Girshick (2017), [Mask R-CNN](https://arxiv.org/abs/1703.06870), *ICCV*: instance segmentation.
- Dosovitskiy et al (2021), [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929), *ICLR*: the Vision Transformer.
- Radford et al (2021), [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020), *ICML*: CLIP.
- Kirillov et al (2023), [Segment Anything](https://arxiv.org/abs/2304.02643), *ICCV*: promptable segmentation.

## Time series and forecasting

- Dickey and Fuller (1979), [Distribution of the Estimators for Autoregressive Time Series with a Unit Root](https://doi.org/10.1080/01621459.1979.10482531), *JASA*: the unit-root test.
- Hyndman, Koehler, Snyder and Grose (2002), [A state space framework for automatic forecasting using exponential smoothing methods](https://doi.org/10.1016/S0169-2070%2801%2900110-8), *International Journal of Forecasting*: ETS.
- Hyndman and Koehler (2006), [Another look at measures of forecast accuracy](https://doi.org/10.1016/j.ijforecast.2006.03.001), *International Journal of Forecasting*: MASE and the problems with MAPE.
- Taylor and Letham (2018), [Forecasting at Scale](https://doi.org/10.1080/00031305.2017.1380080), *The American Statistician*: Prophet.
- Makridakis, Spiliotis and Assimakopoulos (2020), [The M4 Competition: 100,000 time series and 61 forecasting methods](https://doi.org/10.1016/j.ijforecast.2019.04.014), *International Journal of Forecasting*: what actually wins.
- Wickramasuriya, Athanasopoulos and Hyndman (2019), [Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization](https://doi.org/10.1080/01621459.2018.1448825), *JASA*: MinT.
- Killick, Fearnhead and Eckley (2012), [Optimal detection of changepoints with a linear computational cost](https://arxiv.org/abs/1101.1438), *JASA*: PELT.
- Salinas, Flunkert, Gasthaus and Januschowski (2020), [DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks](https://arxiv.org/abs/1704.04110), *International Journal of Forecasting*: global probabilistic RNN forecasting.
- Oreshkin, Carpov, Chapados and Bengio (2020), [N-BEATS](https://arxiv.org/abs/1905.10437), *ICLR*: a pure deep-learning forecaster that won on M4 data.
- Lim, Arık, Loeff and Pfister (2021), [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363), *International Journal of Forecasting*: TFT.
- Nie, Nguyen, Sinthong and Kalagnanam (2023), [A Time Series is Worth 64 Words](https://arxiv.org/abs/2211.14730), *ICLR*: PatchTST.
- Das, Kong, Sen and Zhou (2024), [A decoder-only foundation model for time-series forecasting](https://arxiv.org/abs/2310.10688), *ICML*: TimesFM.
- Ansari et al (2024), [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815): tokenized time series with a language model.
- Angelopoulos and Bates (2021), [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511): conformal intervals for any model.

## Applied domains

- Koren, Bell and Volinsky (2009), [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263), *IEEE Computer*: the Netflix Prize approach.
- Hu, Koren and Volinsky (2008), [Collaborative Filtering for Implicit Feedback Datasets](https://doi.org/10.1109/ICDM.2008.22), *ICDM*: implicit ALS.
- Covington, Adams and Sargin (2016), [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190), *RecSys*: candidate generation plus ranking.
- Kipf and Welling (2017), [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), *ICLR*: the GCN layer.
- Hamilton, Ying and Leskovec (2017), [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216), *NeurIPS*: GraphSAGE.
- Veličković et al (2018), [Graph Attention Networks](https://arxiv.org/abs/1710.10903), *ICLR*: GAT.
- Mnih et al (2015), [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236), *Nature*: DQN.
- Christiano et al (2017), [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741), *NeurIPS*: the reward-model idea behind RLHF.
- Moran (1950), [Notes on Continuous Stochastic Phenomena](https://doi.org/10.1093/biomet/37.1-2.17), *Biometrika*: Moran's I.
- Fader, Hardie and Lee (2005), ["Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model](https://doi.org/10.1287/mksc.1040.0098), *Marketing Science*: BG/NBD for customer lifetime value.

## ML in production, fairness and privacy

- Sculley et al (2015), [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html), *NeurIPS*: why ML systems rot.
- Breck, Cai, Nielsen, Salib and Sculley (2017), [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://doi.org/10.1109/BigData.2017.8258038), *IEEE Big Data*: the testing checklist.
- Amershi et al (2019), [Software Engineering for Machine Learning: A Case Study](https://doi.org/10.1109/ICSE-SEIP.2019.00042), *ICSE-SEIP*: how Microsoft teams build ML.
- Paleyes, Urma and Lawrence (2022), [Challenges in Deploying Machine Learning: a Survey of Case Studies](https://arxiv.org/abs/2011.09926), *ACM Computing Surveys*: where deployments fail.
- Shankar, Garcia, Hellerstein and Parameswaran (2022), [Operationalizing Machine Learning: An Interview Study](https://arxiv.org/abs/2209.09125): MLOps as practitioners actually do it.
- Gama et al (2014), [A Survey on Concept Drift Adaptation](https://doi.org/10.1145/2523813), *ACM Computing Surveys*: drift types and detectors.
- Rabanser, Günnemann and Lipton (2019), [Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift](https://arxiv.org/abs/1810.11953), *NeurIPS*: which shift tests work.
- Lipton, Wang and Smola (2018), [Detecting and Correcting for Label Shift with Black Box Predictors](https://arxiv.org/abs/1802.03916), *ICML*: label shift.
- Mitchell et al (2019), [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993), *FAT\* 2019*: documenting models.
- Gebru et al (2021), [Datasheets for Datasets](https://arxiv.org/abs/1803.09010), *Communications of the ACM*: documenting data.
- Hardt, Price and Srebro (2016), [Equality of Opportunity in Supervised Learning](https://arxiv.org/abs/1610.02413), *NeurIPS*: equalized odds.
- Kleinberg, Mullainathan and Raghavan (2017), [Inherent Trade-Offs in the Fair Determination of Risk Scores](https://arxiv.org/abs/1609.05807), *ITCS*: the impossibility result.
- Buolamwini and Gebru (2018), [Gender Shades](https://proceedings.mlr.press/v81/buolamwini18a.html), *FAT\**: intersectional accuracy disparities in commercial classifiers.
- Obermeyer, Powers, Vogeli and Mullainathan (2019), [Dissecting racial bias in an algorithm used to manage the health of populations](https://doi.org/10.1126/science.aax2342), *Science*: label choice as a source of bias.
- Mehrabi et al (2021), [A Survey on Bias and Fairness in Machine Learning](https://arxiv.org/abs/1908.09635), *ACM Computing Surveys*: a map of the fairness literature.
- Sweeney (2002), [k-Anonymity: A Model for Protecting Privacy](https://doi.org/10.1142/S0218488502001648), *IJUFKS*: k-anonymity.
- Narayanan and Shmatikov (2008), [How To Break Anonymity of the Netflix Prize Dataset](https://arxiv.org/abs/cs/0610105), published as "Robust De-anonymization of Large Sparse Datasets" at *IEEE S&P*: re-identifying the Netflix Prize data.
- Dwork, McSherry, Nissim and Smith (2006), [Calibrating Noise to Sensitivity in Private Data Analysis](https://doi.org/10.1007/11681878_14), *TCC*: differential privacy and the Laplace mechanism.
- McMahan et al (2017), [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629), *AISTATS*: federated averaging.

## Covered in other vaults

- Finance-specific ML papers (meta-labeling, purged CV, factor models) are in [The-Quant-Prep papers list](https://github.com/shreejitverma/The-Quant-Prep/blob/main/15-Resources/Papers.md).
- LLM, RAG and agent papers (scaling laws, RAG, chain-of-thought, InstructGPT) are owned by [The-Distinguished-Engineer Agentic AI](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/README.md).
