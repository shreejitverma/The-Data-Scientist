---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [autoencoders-and-variational-autoencoders, generative-adversarial-networks]
est_hours: 5
sources: [Sohl-Dickstein et al. - Deep unsupervised learning using nonequilibrium thermodynamics - ICML 2015, Ho Jain and Abbeel - Denoising diffusion probabilistic models - NeurIPS 2020, Song and Ermon - Generative modeling by estimating gradients of the data distribution - NeurIPS 2019, Song et al. - Score-based generative modeling through stochastic differential equations - ICLR 2021, Song Meng and Ermon - Denoising diffusion implicit models - ICLR 2021, Nichol and Dhariwal - Improved denoising diffusion probabilistic models - ICML 2021, Dhariwal and Nichol - Diffusion models beat GANs on image synthesis - NeurIPS 2021, Ho and Salimans - Classifier-free diffusion guidance - 2022, Rombach et al. - High-resolution image synthesis with latent diffusion models - CVPR 2022, Kotelnikov et al. - TabDDPM - ICML 2023, Prince - Understanding Deep Learning (MIT Press 2023) ch 18]
---

# Diffusion Models

A diffusion model learns to generate data by learning to undo noise.
A fixed forward process gradually corrupts data into pure Gaussian noise; a neural network is trained to reverse one small step at a time, and sampling runs that reversal from noise to data.
The training objective is a plain regression, which is why diffusion models train stably where GANs struggle.

## TL;DR

- Forward process: $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon$ with $\epsilon \sim \mathcal N(0, I)$ and $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$; with the DDPM linear schedule over 1,000 steps, $\bar\alpha_{1000} = 4.04 \times 10^{-5}$, so $x_T$ is essentially pure noise.
- Training: sample $x_0$, $t$ and $\epsilon$, form $x_t$ in closed form, and regress a network $\epsilon_\theta(x_t, t)$ onto $\epsilon$ with squared error; predicting the noise is equivalent to estimating the score $\nabla_x \log p_t(x)$.
- Sampling (DDPM): start from $x_T \sim \mathcal N(0, I)$ and repeatedly subtract the predicted noise and add a little fresh noise, $T$ network evaluations per sample; DDIM and other samplers cut that to tens of steps.
- Classifier-free guidance trains one network with and without the condition and samples with $\tilde\epsilon = (1 + w)\,\epsilon_\theta(x_t, c) - w\,\epsilon_\theta(x_t, \varnothing)$, trading diversity for fidelity to the condition.
- Latent diffusion runs the whole process in the compressed latent space of an autoencoder, which is how text-to-image models such as Stable Diffusion are affordable.

## Learning objectives

- Write the forward noising process and derive its closed-form marginal $q(x_t \mid x_0)$.
- Explain the noise-prediction training objective and its connection to denoising score matching.
- Implement DDPM training and ancestral sampling for a toy dataset.
- Explain classifier and classifier-free guidance and the effect of the guidance weight.
- Describe latent diffusion and the cost structure of diffusion sampling.
- Judge when diffusion is a sensible choice for data-science problems such as synthetic tabular data or imputation.

## Core concepts

### The forward process

Pick a variance schedule $\beta_1, \dots, \beta_T$ (small, increasing) and corrupt data one step at a time:

$$
q(x_t \mid x_{t-1}) = \mathcal N\left(\sqrt{1 - \beta_t}\, x_{t-1},\; \beta_t I\right).
$$

Shrinking by $\sqrt{1-\beta_t}$ while adding variance $\beta_t$ keeps the total variance near 1.
Because a composition of Gaussian steps is Gaussian, any step can be reached directly from the data.
With $\alpha_t = 1 - \beta_t$ and $\bar\alpha_t = \prod_{s=1}^t \alpha_s$:

$$
q(x_t \mid x_0) = \mathcal N\left(\sqrt{\bar\alpha_t}\, x_0,\; (1 - \bar\alpha_t) I\right), \qquad x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon .
$$

The derivation is an induction: if $x_{t-1} = \sqrt{\bar\alpha_{t-1}}x_0 + \sqrt{1 - \bar\alpha_{t-1}}\,\epsilon'$, then $x_t = \sqrt{\alpha_t}x_{t-1} + \sqrt{\beta_t}\,\epsilon''$ has mean $\sqrt{\bar\alpha_t}x_0$ and noise variance $\alpha_t(1 - \bar\alpha_{t-1}) + \beta_t = 1 - \bar\alpha_t$.
The signal-to-noise ratio $\bar\alpha_t / (1 - \bar\alpha_t)$ falls from very large to nearly zero across the schedule.
The cosine schedule of Nichol and Dhariwal (2021) spends more steps at intermediate noise levels than the linear one.

### The reverse process and the training objective

Reversing a small Gaussian step is approximately Gaussian, so the model is

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal N\left(\mu_\theta(x_t, t),\; \sigma_t^2 I\right).
$$

Ho et al. (2020) parameterize the mean through a noise predictor $\epsilon_\theta$:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\right),
$$

and show that a reweighted variational bound reduces to the "simple" loss

$$
L_{\text{simple}} = \mathbb{E}_{x_0,\, t,\, \epsilon}\left[\left\lVert \epsilon - \epsilon_\theta\left(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon,\; t\right)\right\rVert^2\right].
$$

Training is therefore: draw a data point, a random step and a noise vector; corrupt the data in one shot; predict the noise.
No adversary, no sampling during training, and a loss you can read.

> [!tip] Intuition
> At every noise level the network answers one question: "which part of this noisy point is noise?"
> Subtracting a bit of the answer moves the point toward regions of high data density, and repeating that from pure noise walks it all the way onto the data.

**Score view.**
Predicting the noise is equivalent to estimating the score of the noised data distribution, $\nabla_x \log q_t(x) \approx -\epsilon_\theta(x, t)/\sqrt{1 - \bar\alpha_t}$, the direction that most increases density.
Song and Ermon (2019) and Song et al. (2021) develop diffusion as score-based generative modeling, where sampling solves a reverse-time stochastic differential equation; DDPM is one discretization of it.

### Sampling

```mermaid
flowchart LR
    N["x_T ~ N(0, I)"] --> S1["predict eps with the network at step T"]
    S1 --> U1["x_(T-1) = mean(x_T, eps) + sigma_T z"]
    U1 --> D["... T steps ..."]
    D --> S0["step 1: predict eps"]
    S0 --> X0["x_0: a sample"]
```

DDPM ancestral sampling uses $\sigma_t^2 = \beta_t$ and runs all $T$ steps, each a full network evaluation.
That is the cost of diffusion: hundreds to a thousand forward passes per sample against one for a GAN.
DDIM (Song, Meng and Ermon 2021) reuses the same trained network with a deterministic sampler that skips steps, typically giving good samples in 20 to 50 steps, and distillation methods cut it further.

### Guidance

Conditional generation adds an input $c$ (a class, a text embedding) to the denoiser, $\epsilon_\theta(x_t, t, c)$.
Guidance strengthens the condition at sampling time:

- **Classifier guidance** (Dhariwal and Nichol 2021) adds the gradient of a separately trained noisy-image classifier, $\nabla_x \log p(c \mid x_t)$, to the score.
- **Classifier-free guidance** (Ho and Salimans 2022) drops the condition at random during training (replacing it with a null token), so one network learns both $\epsilon_\theta(x_t, c)$ and $\epsilon_\theta(x_t, \varnothing)$, and samples with

$$
\tilde\epsilon = (1 + w)\, \epsilon_\theta(x_t, c) - w\, \epsilon_\theta(x_t, \varnothing).
$$

Larger $w$ extrapolates away from the unconditional prediction, giving samples that match the condition more strongly but with less diversity.
Text-to-image systems typically use guidance weights well above 1.

### Latent diffusion

Running diffusion on full-resolution pixels is expensive.
Latent diffusion (Rombach et al. 2022) first trains an autoencoder (see [Autoencoders and VAEs](09-Autoencoders-and-Variational-Autoencoders.md)) that compresses an image by a factor of about 8 in each spatial dimension, then runs diffusion in that latent space and decodes the result.
The denoiser is a U-Net (a convolutional encoder-decoder with skip connections, [CNNs](05-Convolutional-Neural-Networks.md)) or a transformer, with cross-attention to the text embedding ([Attention and Transformers](07-Attention-and-Transformers.md)).

```python
# Not executed here (Hugging Face diffusers is not installed in this vault's environment).
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("<model id>").to("cuda")
image = pipe("a bar chart drawn in watercolor", guidance_scale=7.5, num_inference_steps=30).images[
    0
]
```

### Diffusion versus the other generative models

| Model | Training | Sampling cost | Sample quality and diversity | Likelihood |
| :--- | :--- | :--- | :--- | :--- |
| VAE | Stable, ELBO | One pass | Diverse but blurry | Lower bound |
| GAN | Unstable adversarial game | One pass | Sharp; prone to mode collapse | None |
| Diffusion | Stable regression on noise | Tens to thousands of passes | Sharp and diverse | Bound, via the variational view |

For data-science problems beyond images, diffusion has been applied to synthetic tabular data (TabDDPM, Kotelnikov et al. 2023), probabilistic time-series forecasting and imputation of missing values; evaluate it against simpler baselines with the same utility and privacy checks as GAN output ([Generative Adversarial Networks](10-Generative-Adversarial-Networks.md)).

## Worked examples

All numbers below are computed in [code/diffusion_models.py](code/diffusion_models.py).

### Example 1: the linear schedule and the closed form

The DDPM schedule ($T = 1000$, $\beta$ from $10^{-4}$ to 0.02):

| Step $t$ | $\bar\alpha_t$ | Signal scale $\sqrt{\bar\alpha_t}$ | SNR $\bar\alpha_t/(1-\bar\alpha_t)$ |
| :--- | :--- | :--- | :--- |
| 1 | 0.9999 | 1.000 | 9999 |
| 250 | 0.524 | 0.724 | 1.10 |
| 500 | 0.0786 | 0.280 | 0.085 |
| 1000 | $4.04 \times 10^{-5}$ | 0.006 | $4.0 \times 10^{-5}$ |

Iterating the one-step chain 500 times on 200,000 copies of $x_0 = 2$ gives mean 0.556 and variance 0.924; the closed form predicts $2\sqrt{\bar\alpha_{500}} = 0.561$ and $1 - \bar\alpha_{500} = 0.921$.
That agreement is what lets training jump straight to any step.

### Example 2: a class-conditional DDPM on two moons

The toy uses $T = 100$ steps with $\beta$ from $10^{-4}$ to 0.1 (so $\bar\alpha_T = 0.0056$), a 3-layer MLP denoiser of width 128 taking $x_t$, a sinusoidal embedding of $t$ and a class embedding, label dropout of 20 percent for classifier-free guidance, and 6,000 Adam steps on 20,000 two-moons points.

Quality is measured against 5,000 fresh real points:

| Samples (2,000) | Mean distance to nearest real point | Fraction within 0.1 of a real point |
| :--- | :--- | :--- |
| Pure Gaussian noise | 0.241 | 0.399 |
| DDPM, unconditional | about 0.06 | about 0.80 |

Conditioning on the upper moon (class 0) with different guidance weights (trained-model values, quoted to two decimals or as the bound the example asserts):

| Guidance $w$ | On the requested moon | Mean distance | Within 0.1 |
| :--- | :--- | :--- | :--- |
| 0 (plain conditional) | 1.00 | about 0.02 | above 0.98 |
| 1 | 1.00 | about 0.01 | above 0.985 |
| 4 | 1.00 | about 0.01 | above 0.985 |

The trained model turns noise into points that sit on the moons: the mean distance to the data falls from 0.241 for raw noise to about 0.06, and the share of points within 0.1 of a real point doubles.
Conditioning helps even more than guidance: the conditional model always lands on the requested moon, and its samples are tighter than the unconditional ones, partly because the unconditional mode was trained only on the 20 percent of examples whose label was dropped.
Guidance at $w = 1$ or $w = 4$ keeps more than 98.5 percent of samples within 0.1, so on this toy it has little left to improve; on real images too much guidance costs diversity, the fidelity-diversity trade-off that makes practitioners sweep $w$.

![Forward noising of two-moons data and samples from the trained DDPM](assets/diffusion-two-moons.png)

The left panels show the forward process destroying the structure; the right panel shows the reverse process rebuilding it from pure noise, colored by the requested class.

## Pitfalls

- **Timestep conditioning missing or weak.**
  The network must know the noise level; a denoiser without a good time embedding produces mush.
- **Schedule and step count changed between training and sampling.**
  The sampler must use the same $\beta$ schedule the model was trained with (or a sampler designed for subsampled steps, such as DDIM).
- **Judging quality from the training loss.**
  At high noise $x_t$ is almost pure $\epsilon$, so predicting $\epsilon$ is easy and the per-step loss is near zero; the loss is largest at low noise, where noise is hard to tell from fine detail in the data.
  The average is therefore dominated by the irreducible error of the low-noise steps and says little about sample quality; evaluate samples (FID, coverage, downstream utility).
- **Guidance weight too high.**
  Fidelity to the condition rises but diversity collapses and samples become oversaturated; sweep $w$ and look.
- **Forgetting the sampling cost.**
  A thousand network evaluations per sample can dominate a pipeline; budget for it, or use DDIM-style samplers and distillation.
- **Assuming synthetic data is private or unbiased.**
  Diffusion models can memorize training examples and reproduce dataset biases; check nearest-neighbor distances and subgroup coverage.

## Flashcards

#flashcards/ds/dl

Write the closed form of the forward diffusion process.
?
$q(x_t \mid x_0) = \mathcal N(\sqrt{\bar\alpha_t}x_0, (1-\bar\alpha_t)I)$, i.e. $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ with $\bar\alpha_t = \prod_{s\le t}(1-\beta_s)$.

What is the DDPM "simple" training loss?
?
$\mathbb{E}\lVert \epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon, t)\rVert^2$: predict the noise that was added, with squared error.

How is noise prediction related to the score?
?
$\nabla_x \log q_t(x) \approx -\epsilon_\theta(x, t)/\sqrt{1-\bar\alpha_t}$: the predicted noise points away from high-density regions, so subtracting it climbs the density.

Why do diffusion models train more stably than GANs?
?
The objective is a fixed regression target (the added noise) at random noise levels, with no adversary and no moving target.

What is the main computational drawback of diffusion models?
?
Sampling needs many sequential network evaluations (up to the number of steps $T$), versus one for a GAN or VAE.

Write the classifier-free guidance formula.
?
$\tilde\epsilon = (1+w)\epsilon_\theta(x_t, c) - w\epsilon_\theta(x_t, \varnothing)$, using one network trained with the condition randomly dropped.

What does increasing the guidance weight do?
?
Samples match the condition more strongly at the cost of diversity, and very large weights produce oversaturated or distorted samples.

What is latent diffusion?
?
Running the diffusion process in the latent space of a pretrained autoencoder instead of pixel space, which cuts compute enormously; the basis of Stable Diffusion.

What does DDIM change?
?
It uses the same trained network with a deterministic, step-skipping sampler, giving good samples in tens of steps instead of hundreds.

## Connections

- Before this: [Autoencoders and Variational Autoencoders](09-Autoencoders-and-Variational-Autoencoders.md) for the ELBO and latent spaces, and [Generative Adversarial Networks](10-Generative-Adversarial-Networks.md) for evaluation with FID.
- Architecture pieces: [CNNs](05-Convolutional-Neural-Networks.md) for the U-Net and [Attention and Transformers](07-Attention-and-Transformers.md) for text conditioning.
- Applications: [Probabilistic and Hierarchical Forecasting](../14-Time-Series-and-Forecasting/06-Probabilistic-and-Hierarchical-Forecasting.md), [Missing Data Mechanisms and Imputation](../04-Data-Acquisition-and-Wrangling/05-Missing-Data-Mechanisms-and-Imputation.md) and [Vision Transformers and Multimodal Models](../13-Computer-Vision/06-Vision-Transformers-and-Multimodal-Models.md).
- In The-Quant-Prep: [Stochastic Differential Equations](https://github.com/shreejitverma/The-Quant-Prep/blob/main/04-Stochastic-Calculus/03-Stochastic-Differential-Equations.md) for the continuous-time view of the forward and reverse processes, and [Feynman-Kac and Pricing PDEs](https://github.com/shreejitverma/The-Quant-Prep/blob/main/04-Stochastic-Calculus/06-Feynman-Kac-and-Pricing-PDEs.md) for the same diffusion mathematics in finance.
- In The-Distinguished-Engineer: [Multimodality](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_07_Multimodality.md) for image generation in LLM applications.
- Labs: [deep dream](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/deep-dream), an early example of generating images by iteratively editing the input with network gradients.

## Further reading

- Ho, Jain and Abbeel, "Denoising diffusion probabilistic models", NeurIPS (2020).
- Simon Prince, *Understanding Deep Learning* (MIT Press 2023), chapter 18: the clearest textbook derivation, free online.
- Sohl-Dickstein, Weiss, Maheswaranathan and Ganguli, "Deep unsupervised learning using nonequilibrium thermodynamics", ICML (2015): the original idea.
- Song and Ermon, "Generative modeling by estimating gradients of the data distribution", NeurIPS (2019); Song et al., "Score-based generative modeling through stochastic differential equations", ICLR (2021).
- Song, Meng and Ermon, "Denoising diffusion implicit models", ICLR (2021); Nichol and Dhariwal, "Improved denoising diffusion probabilistic models", ICML (2021).
- Dhariwal and Nichol, "Diffusion models beat GANs on image synthesis", NeurIPS (2021); Ho and Salimans, "Classifier-free diffusion guidance" (2022).
- Rombach, Blattmann, Lorenz, Esser and Ommer, "High-resolution image synthesis with latent diffusion models", CVPR (2022).
- Kotelnikov, Baranchuk, Rubachev and Babenko, "TabDDPM: modelling tabular data with diffusion models", ICML (2023).
