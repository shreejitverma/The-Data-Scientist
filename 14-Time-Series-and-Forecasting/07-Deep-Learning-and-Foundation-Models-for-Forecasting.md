---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [forecasting-with-machine-learning, attention-and-transformers, probabilistic-and-hierarchical-forecasting]
est_hours: 4
sources: [Salinas Flunkert Gasthaus and Januschowski - DeepAR - Probabilistic forecasting with autoregressive recurrent networks - International Journal of Forecasting 2020, Oreshkin Carpov Chapados and Bengio - N-BEATS - Neural basis expansion analysis for interpretable time series forecasting - ICLR 2020, Lim Arik Loeff and Pfister - Temporal Fusion Transformers for interpretable multi-horizon time series forecasting - International Journal of Forecasting 2021, Nie Nguyen Sinthong and Kalagnanam - A time series is worth 64 words - Long-term forecasting with transformers - ICLR 2023, Zeng Chen Zhang and Xu - Are transformers effective for time series forecasting - AAAI 2023, Ansari et al - Chronos - Learning the language of time series - TMLR 2024, Das Kong Sen and Zhou - A decoder-only foundation model for time-series forecasting - ICML 2024, Makridakis Spiliotis and Assimakopoulos - Statistical and machine learning forecasting methods - Concerns and ways forward - PLOS ONE 2018]
---

# Deep Learning and Foundation Models for Forecasting

Neural forecasters learn one model across thousands of series, output whole forecast distributions and ingest rich covariates; foundation models go further and forecast series they have never seen.
They win in some regimes and lose to a well-tuned ETS or gradient-boosted model in others, and the skill is knowing which regime you are in.

## TL;DR

- **DeepAR** is an autoregressive RNN that outputs a distribution per step and is trained globally across many series; **N-BEATS** is a deep MLP on a lookback window with forecast and backcast outputs; **TFT** is an attention model built for many known and observed covariates; **PatchTST** feeds a transformer patches of the series instead of single points.
- Every successful design **scales each series** (mean or standardization) so one network fits series of any magnitude, and most are **global** models.
- **Foundation models** (Chronos, TimesFM, Moirai and others) are pretrained on large corpora of real and synthetic series and forecast new series **zero-shot**; Chronos tokenizes scaled values into bins and treats forecasting as language modeling.
- Deep and foundation models help most with many related series, long histories, rich covariates and cold starts; on small, single, or strongly seasonal series, ETS, ARIMA and gradient boosting are hard to beat.
- A pretrained or global model only transfers to series that resemble its training data: a model that learned weekly cycles fails on a 12-period cycle it never saw, and its intervals fail with it.

## Learning objectives

- Describe the architectures of DeepAR, N-BEATS, TFT and PatchTST and the problem each was designed for.
- Explain scaling, global training, distributional output heads and patching.
- Explain how time-series foundation models tokenize and forecast zero-shot.
- Decide when a deep or foundation model is worth trying instead of ETS or gradient boosting, and how to evaluate it fairly.

## Core concepts

### The landscape

| Model | Core idea | Output | Strengths | Reference |
| :--- | :--- | :--- | :--- | :--- |
| DeepAR | LSTM, autoregressive, global, scaled inputs | Parametric distribution per step (Gaussian, negative binomial) | Many related series, count data, probabilistic | Salinas et al. 2020 |
| N-BEATS | Stacks of MLP blocks; each predicts a backcast (removed from input) and a forecast (summed) | Point (extensions give quantiles) | Pure univariate accuracy; interpretable trend and seasonal stacks | Oreshkin et al. 2020 |
| TFT | Variable selection, LSTM encoder, multi-head attention, gating | Quantiles | Many static, known-future and observed covariates; interpretability | Lim et al. 2021 |
| PatchTST | Transformer over patches, channel-independent | Point | Long lookbacks and long horizons | Nie et al. 2023 |
| DLinear | One linear layer on trend and remainder | Point | A strong, cheap baseline that beat several transformers on long-horizon benchmarks | Zeng et al. 2023 |

The DLinear result is a useful corrective: on the standard long-horizon benchmarks, a linear model beat several published transformer forecasters, so a deep model must always be compared with simple baselines on your data.

### Design ideas that matter

**Scaling.**
Series in one dataset differ by orders of magnitude; dividing each window by its mean (DeepAR, Chronos) or standardizing it lets one network learn shapes, not sizes, and multiplying back restores the level.

**Global training.**
Windows from all series are pooled, so the network learns shared patterns (seasonality, promotion responses) from far more data than any single series has, as in [Forecasting with Machine Learning](04-Forecasting-with-Machine-Learning.md).

**Distributional heads.**
Instead of a point, output distribution parameters and train with the negative log-likelihood, for example

$$
\mathcal{L} = \sum_{h=1}^{H} \left[\frac{(y_{t+h} - \mu_h)^2}{2\sigma_h^2} + \log \sigma_h\right],
$$

or a negative binomial for counts, or a set of quantiles trained with the pinball loss ([Probabilistic Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md)).

**Patching.**
Attention cost grows with the square of the number of tokens.
PatchTST pads the end of a lookback of $L$ points with $S$ copies of its last value and groups it into patches of length $P$ with stride $S$, giving $\lfloor (L-P)/S \rfloor + 2$ tokens; each token carries local shape, and the transformer models how shapes relate across the window.
The attention mechanics are in [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md).

**Recurrent versus direct decoding.**
DeepAR samples one step at a time and feeds samples back (recursive, coherent sample paths); N-BEATS, TFT and PatchTST emit the whole horizon at once (direct).

### Foundation models

A time-series foundation model is pretrained once on a large, diverse corpus and then used without task-specific training:

- **Chronos** (Ansari et al. 2024) scales each context by its mean absolute value, quantizes the scaled values into uniform bins, and trains a T5 language model to predict the next token; sampling tokens gives probabilistic forecasts.
- **TimesFM** (Das et al. 2024) is a decoder-only transformer over input patches that outputs longer output patches, pretrained on a large corpus including web search trends and synthetic data.
- Others follow similar patterns: Moirai (multi-frequency, any-variate), Lag-Llama (lags as features, decoder-only), TimeGPT (a commercial API).

What they offer: decent forecasts with zero training, useful for cold starts, thousands of heterogeneous series, and fast baselines.
What they do not: knowledge of your covariates (most are univariate or have limited covariate support), guarantees for patterns absent from pretraining, and calibrated intervals by default.
Fine-tuning on your data, when supported, usually helps.

```python
# Not executed: the chronos-forecasting package is not installed in this repo, and its API changes
# between releases; check the project's README before use.
import torch
from chronos import BaseChronosPipeline

pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu")
quantiles, mean = pipe.predict_quantiles(
    context=torch.tensor(history), prediction_length=14, quantile_levels=[0.1, 0.5, 0.9]
)
```

### When to reach for deep or foundation models

```mermaid
flowchart TD
    A[New forecasting problem] --> B{Many related series, hundreds or more?}
    B -- no --> C[ETS, ARIMA, Theta; GBM if covariates matter]
    B -- yes --> D{Rich covariates: prices, promotions, events, static attributes?}
    D -- yes --> E[Global GBM first; then TFT or DeepAR-style models if GBM plateaus]
    D -- no --> F{Little or no history per series, cold starts?}
    F -- yes --> G[Foundation model zero-shot as a baseline; fine-tune if possible]
    F -- no --> H[Global GBM and N-BEATS or PatchTST; compare]
    C --> I[Rolling-origin backtest against seasonal naive for every candidate]
    E --> I
    G --> I
    H --> I
```

Makridakis, Spiliotis and Assimakopoulos (2018) found that on the M3 monthly series, simple statistical methods beat the machine-learning methods they tested; the M4 and M5 competitions later showed hybrids and global models winning on larger collections ([Forecasting with Machine Learning](04-Forecasting-with-Machine-Learning.md)).
The lesson is regime dependence, not that one family always wins.

## Worked examples

All numbers below are computed in [code/deep_learning_and_foundation_models_for_forecasting.py](code/deep_learning_and_foundation_models_for_forecasting.py).
MASE here divides by each series' in-sample one-step naive MAE, so values below the seasonal-naive row are improvements.

### Example 1: a global neural forecaster and the limits of transfer

An N-BEATS-flavored MLP (two hidden layers of 256 units, 87,580 parameters) reads a mean-scaled lookback of 56 days and outputs a Gaussian mean and standard deviation for each of the next 14 days.
It is trained with the Gaussian negative log-likelihood on 6,900 windows from 300 series with weekly seasonality, random levels, trends, amplitudes and phases.
Training uses only the first 226 days of each series, so the last 14 days, which the first row scores, are never a training target.
Float32 training drifts slightly across platforms, so the network's MASE and coverage are about the values shown, within 0.015; seasonal naive is exact.

| Test set | MASE, network | MASE, seasonal naive | 80% interval coverage |
| :--- | ---: | ---: | ---: |
| Training series, unseen future window | 0.49 | 0.61 | 0.83 |
| 200 new series, same family (weekly cycle) | 0.43 | 0.54 | 0.82 |
| 200 new series, 12-step cycle | 1.88 | 0.87 | 0.31 |

- On the training series and on brand-new series of the same family, the network beats seasonal naive by about a fifth and its 80 percent intervals cover about 82 to 83 percent: global training plus scaling transfers to unseen series.
  This is the zero-shot idea behind foundation models, in miniature.
- On series with a cycle it never saw, it is more than twice as bad as seasonal naive and its intervals cover only about 31 percent.
  The network is confidently wrong, and nothing in its output warns you.

Always backtest a pretrained or global model on your own series, and keep the seasonal-naive comparison in the report.

### Example 2: how foundation models tokenize

A 512-point series around 500 is scaled by its mean absolute value and quantized Chronos-style into 4,094 uniform bins on $[-15, 15]$ (bin width 0.00733 in scaled units).
Mapping tokens back to values loses at most 0.53 percent of any value: quantization is not the bottleneck.

PatchTST-style patching of the same 512-point lookback with patch length 16 and stride 8 (plus 8 padded points at the end) gives $\lfloor (512-16)/8 \rfloor + 2 = 64$ tokens.
Attention then compares 4,096 token pairs instead of 262,144, a 64-fold reduction.

## Pitfalls

- **Skipping the baselines.**
  Deep models routinely lose to seasonal naive, ETS or a global GBM on small datasets; compare on the same rolling-origin backtest ([Forecast Evaluation](05-Forecast-Evaluation-and-Backtesting.md)).
- **No per-series scaling.**
  Without it the loss is dominated by the largest series and training is unstable.
- **Trusting zero-shot forecasts on unusual series.**
  Pretraining covers common frequencies and patterns; check calibration and accuracy on your data, especially for unusual seasonal periods, intermittent demand and structural breaks.
- **Leakage through normalization or covariates.**
  Scale using the lookback only, never the forecast window; use only covariates known at the origin.
- **Comparing models trained on different amounts of data.**
  A global model trained on all series versus a local ETS per series is a fair production comparison, but report it as such.
- **Ignoring cost.**
  Training, tuning and serving a neural forecaster costs far more than ETS; the accuracy gain must pay for it.
- **Treating published benchmark gains as transferable.**
  Results on ETTh, Electricity and Traffic benchmarks do not predict performance on retail demand or product metrics.

## Flashcards

#flashcards/ds/ts

What does DeepAR output, and how is it trained?
?
A probability distribution for each future step (for example Gaussian or negative binomial parameters), trained globally across many series by maximizing the likelihood, with autoregressive sampling at prediction time.

What is distinctive about the N-BEATS architecture?
?
Stacks of fully connected blocks that each output a backcast, subtracted from the input, and a partial forecast, summed into the final forecast.

What problem is the Temporal Fusion Transformer designed for?
?
Multi-horizon forecasting with many static, known-future and observed covariates, with variable selection and attention for interpretability.

Why does PatchTST use patches instead of single time points as tokens?
?
Patches carry local shape and cut the token count, so attention cost falls quadratically: 512 points with patch 16 and stride 8 become 64 tokens.

How does Chronos turn a series into tokens?
?
It divides the context by its mean absolute value and quantizes the scaled values into uniform bins, then trains a language model on the token sequences.

Why does every global neural forecaster scale each series?
?
So one network learns shapes rather than magnitudes across series of very different size, and training is stable.

When are deep or foundation models most likely to beat ETS or gradient boosting?
?
With many related series, long histories, rich covariates, or cold-start series with little history; rarely on a few short series.

What did the DLinear paper show?
?
A one-layer linear model beat several published transformer forecasters on standard long-horizon benchmarks, so strong simple baselines are essential.

What is the main risk of zero-shot forecasting?
?
Series unlike the pretraining data get confident but wrong forecasts and badly calibrated intervals, with no warning in the output.

## Connections

- Before this: [Forecasting with Machine Learning](04-Forecasting-with-Machine-Learning.md), [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md) and [Probabilistic and Hierarchical Forecasting](06-Probabilistic-and-Hierarchical-Forecasting.md).
- Related: [Recurrent Networks, LSTM and GRU](../11-Deep-Learning/06-Recurrent-Networks-LSTM-and-GRU.md), [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md) and [Transfer Learning and Fine-Tuning](../11-Deep-Learning/08-Transfer-Learning-and-Fine-Tuning.md).
- Next: [Forecast Evaluation and Backtesting](05-Forecast-Evaluation-and-Backtesting.md) to compare these models honestly.
- In The-Quant-Prep: [Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md) for sequence models on financial data, where low signal-to-noise changes the picture.
- In The-Distinguished-Engineer: [Agentic AI and LLM foundations](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/README.md) for the language-model machinery that Chronos-style models reuse.
- Labs: [Stock Forecasting](../90-Archive/14-Time-Series/Time-Series-Analysis/Stock%20Forecasting.ipynb) and the [hourly energy consumption data](../90-Archive/14-Time-Series/Time-Series-Analysis/hourly-energy-consumption) for a many-series neural forecasting exercise.

## Further reading

- Salinas, Flunkert, Gasthaus and Januschowski, "DeepAR: Probabilistic forecasting with autoregressive recurrent networks", *International Journal of Forecasting* 36 (2020).
- Oreshkin, Carpov, Chapados and Bengio, "N-BEATS: Neural basis expansion analysis for interpretable time series forecasting", ICLR (2020).
- Lim, Arik, Loeff and Pfister, "Temporal Fusion Transformers for interpretable multi-horizon time series forecasting", *International Journal of Forecasting* 37 (2021).
- Nie, Nguyen, Sinthong and Kalagnanam, "A time series is worth 64 words: Long-term forecasting with transformers", ICLR (2023).
- Zeng, Chen, Zhang and Xu, "Are transformers effective for time series forecasting?", AAAI (2023).
- Ansari et al., "Chronos: Learning the language of time series", *Transactions on Machine Learning Research* (2024).
- Das, Kong, Sen and Zhou, "A decoder-only foundation model for time-series forecasting", ICML (2024).
- Makridakis, Spiliotis and Assimakopoulos, "Statistical and machine learning forecasting methods: Concerns and ways forward", *PLOS ONE* (2018).
