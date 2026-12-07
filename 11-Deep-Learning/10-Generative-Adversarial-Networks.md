---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [autoencoders-and-variational-autoencoders, information-theory-for-ml]
est_hours: 4
sources: [Goodfellow et al. - Generative adversarial nets - NeurIPS 2014, Radford Metz and Chintala - Unsupervised representation learning with deep convolutional GANs - ICLR 2016, Arjovsky Chintala and Bottou - Wasserstein GAN - ICML 2017, Gulrajani et al. - Improved training of Wasserstein GANs - NeurIPS 2017, Heusel et al. - GANs trained by a two time-scale update rule converge to a local Nash equilibrium - NeurIPS 2017, Karras Laine and Aila - A style-based generator architecture for GANs - CVPR 2019, Xu et al. - Modeling tabular data using conditional GAN - NeurIPS 2019, Miyato et al. - Spectral normalization for GANs - ICLR 2018, Mirza and Osindero - Conditional generative adversarial nets - 2014, Chong and Forsyth - Effectively unbiased FID and Inception score - CVPR 2020, Goodfellow - NIPS 2016 tutorial - Generative adversarial networks - 2016]
---

# Generative Adversarial Networks

A GAN trains two networks against each other: a generator that turns random noise into samples, and a discriminator that tries to tell those samples from real data.
When the game works, the generator learns to produce samples the discriminator cannot distinguish from the data, without ever writing down a likelihood.

## TL;DR

- The minimax game $\min_G \max_D \mathbb{E}_{x \sim p_{data}}[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]$ has optimal discriminator $D^* = p_{data}/(p_{data} + p_g)$, at which the value is $-\log 4 + 2\,\mathrm{JSD}(p_{data} \Vert p_g)$, minimized exactly when $p_g = p_{data}$.
- In practice the generator minimizes $-\log D(G(z))$ instead (non-saturating loss): when the discriminator confidently rejects a fake ($D = 0.01$), the original loss gives the generator a gradient of $-0.01$, the non-saturating one $-0.99$.
- Mode collapse (the generator covers only a few modes of the data) and unstable training are the classic failures; Wasserstein GANs replace the Jensen-Shannon divergence, which is stuck at $\log 2$ for non-overlapping distributions, with an earth-mover distance that keeps shrinking as distributions approach.
- FID compares Gaussian fits of real and generated features; it is biased upward at small sample sizes (two samples of the same distribution score about 11.286 at $n = 200$), so compare FIDs only at equal $n$.
- For most data-science uses (synthetic tabular data, augmentation, anomaly detection) GANs now compete with diffusion models and simpler methods; reach for them when sampling speed matters.

## Learning objectives

- State the GAN objective, derive the optimal discriminator and connect the game to the Jensen-Shannon divergence.
- Explain why the non-saturating generator loss is used.
- Recognize mode collapse and non-convergence, and know the standard remedies (DCGAN guidelines, Wasserstein loss with gradient penalty, two time-scale updates).
- Explain why the Wasserstein distance gives useful gradients where JSD does not.
- Compute and interpret FID, including its sample-size bias.
- Judge when a GAN is the right tool for synthetic data, and what can go wrong.

## Core concepts

### The adversarial game

A generator $G$ maps noise $z \sim p(z)$ (usually a standard normal) to a sample $G(z)$.
A discriminator $D$ maps a sample to the probability that it is real.
Goodfellow et al. (2014) train them on the value function

$$
V(D, G) = \mathbb{E}_{x \sim p_{data}}[\log D(x)] + \mathbb{E}_{z \sim p(z)}[\log(1 - D(G(z)))] ,
$$

with $D$ maximizing $V$ (a binary classifier with cross-entropy) and $G$ minimizing it.

```mermaid
flowchart LR
    Z["noise z ~ N(0, I)"] --> G[generator G] --> F["fake G(z)"]
    R["real x from data"] --> D[discriminator D]
    F --> D
    D --> P["P(real)"]
    P -. "D: maximize log D(x) + log(1 - D(G(z)))" .-> D
    P -. "G: maximize log D(G(z))" .-> G
```

**The optimal discriminator.**
For a fixed generator, maximizing the integrand $p_{data}(x)\log D(x) + p_g(x)\log(1 - D(x))$ pointwise gives

$$
D^*(x) = \frac{p_{data}(x)}{p_{data}(x) + p_g(x)} .
$$

Substituting it back,

$$
V(D^*, G) = -\log 4 + 2\,\mathrm{JSD}(p_{data} \,\Vert\, p_g),
$$

and since the Jensen-Shannon divergence is non-negative and zero only for identical distributions, the global optimum of the game is $p_g = p_{data}$ with value $-\log 4$.
This is a statement about the ideal game with infinite capacity and an optimal discriminator at every step; real training alternates single gradient steps on both networks and has no such guarantee.

### The non-saturating generator loss

Early in training the generator is poor, the discriminator rejects its samples with $D(G(z)) \approx 0$, and $\log(1 - D(G(z)))$ is flat there: its gradient with respect to the discriminator's logit is $-D(G(z)) \approx 0$.
Goodfellow et al. proposed having the generator maximize $\log D(G(z))$ instead, whose gradient with respect to the logit is $1 - D(G(z)) \approx 1$ in the same situation.
Written as a loss to minimize, $-\log D(G(z))$, the gradient is $-(1 - D(G(z))) \approx -1$, the value Example 3 computes.
It has the same fixed point and much stronger early gradients; it is what "the GAN loss" means in practice, and in code it is just binary cross-entropy with the fake samples labeled as real.

### Failure modes

- **Mode collapse.** The generator maps many $z$ to a few outputs that currently fool the discriminator; the discriminator adapts, the generator hops to other modes, and coverage never becomes complete.
- **Non-convergence and oscillation.** Simultaneous gradient descent on a minimax game can cycle instead of converging, so the loss curves of a GAN say little about sample quality.
- **Discriminator overpowering.** If $D$ becomes perfect, the generator's gradients under the original loss vanish, which is the motivation for both the non-saturating loss and the Wasserstein reformulation.

Practical stabilizers:

| Technique | Idea | Source |
| :--- | :--- | :--- |
| DCGAN guidelines | Strided convolutions instead of pooling, batch norm, ReLU in $G$, LeakyReLU in $D$, Adam with $\beta_1 = 0.5$ | Radford et al. 2016 |
| Wasserstein loss with gradient penalty (WGAN-GP) | Critic estimates an earth-mover distance; penalize critic gradients away from norm 1 | Arjovsky et al. 2017; Gulrajani et al. 2017 |
| Two time-scale update rule | Different learning rates for $D$ and $G$ | Heusel et al. 2017 |
| Spectral normalization | Constrain the discriminator's Lipschitz constant layer by layer | Miyato et al. 2018 |
| Conditional GANs | Feed class labels to both networks | Mirza and Osindero 2014 |

### Why Wasserstein

When the data lie on a low-dimensional manifold, the real and generated distributions typically do not overlap.
Then $\mathrm{JSD} = \log 2$ no matter how far apart they are, so it gives the generator no signal about which direction to move.
The Wasserstein-1 (earth-mover) distance is the minimal cost of transporting one distribution's mass onto the other; for two point masses at 0 and $\theta$ it is $\lvert\theta\rvert$, which shrinks smoothly as the generator improves.
WGAN estimates it with a critic $f$ constrained to be 1-Lipschitz:

$$
W_1(p_{data}, p_g) = \sup_{\lVert f \rVert_L \le 1} \mathbb{E}_{p_{data}}[f(x)] - \mathbb{E}_{p_g}[f(x)] ,
$$

and WGAN-GP enforces the constraint softly with the penalty $\lambda\,\mathbb{E}_{\hat x}[(\lVert \nabla_{\hat x} f(\hat x)\rVert - 1)^2]$ on points interpolated between real and fake samples.

### Evaluating generative models

There is no likelihood to report, so GANs are judged by sample statistics:

- **Inception Score** measures confident and diverse classifier predictions on generated images; it ignores the real data entirely.
- **Fréchet Inception Distance** (Heusel et al. 2017) embeds real and generated images with a pretrained network, fits a Gaussian to each set of embeddings, and reports

$$
\mathrm{FID} = \lVert \mu_r - \mu_g \rVert^2 + \mathrm{tr}\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right).
$$

Lower is better and 0 means identical Gaussian fits.
FID is biased upward for finite samples (Chong and Forsyth 2020), so it is only comparable at the same sample size and feature extractor.
- **Precision and recall for distributions** separate sample quality (are generated samples near real ones?) from coverage (are real samples near generated ones?), which FID merges into one number.

For tabular synthetic data, add utility (train a model on synthetic data, test on real data) and privacy checks (distance from each synthetic row to its nearest real row), as discussed in [Privacy-Preserving Data Science](../17-ML-in-Production/07-Privacy-Preserving-Data-Science.md).

### Where GANs stand

StyleGAN (Karras et al. 2019) and its successors set the standard for high-resolution faces, and GANs still sample in a single forward pass, far faster than diffusion.
Diffusion models ([Diffusion Models](11-Diffusion-Models.md)) have overtaken them in diversity, stability and text conditioning.
For tabular data, CTGAN (Xu et al. 2019) is a common baseline, but simple methods (Gaussian copulas, bootstrapping with noise) are often competitive and easier to audit.

## Worked examples

All numbers below are computed in [code/generative_adversarial_networks.py](code/generative_adversarial_networks.py).

### Example 1: the optimal discriminator and JSD

With $p_{data} = \mathcal N(0, 1)$ and the generator's distribution $p_g = \mathcal N(\mu, 1)$, numerical integration of $V(D^*, G)$ matches $-\log 4 + 2\,\mathrm{JSD}$ to $10^{-6}$:

| $\mu$ | $V(D^*, G)$ | JSD |
| :--- | :--- | :--- |
| 0 | $-1.3863 = -\log 4$ | 0.0000 |
| 1 | $-1.1635$ | 0.1114 |
| 3 | $-0.3327$ | 0.5268 |

The further the generator is from the data, the more the optimal discriminator can win, and the JSD approaches its ceiling of $\log 2 = 0.6931$.

### Example 2: JSD versus Wasserstein for disjoint supports

For point masses at 0 and $\theta$, JSD equals $\log 2 = 0.6931$ for $\theta = 0.5$, 1 and 5 alike, while the Wasserstein-1 distance is 0.5, 1 and 5.
A generator guided by JSD learns nothing about whether moving closer helps; one guided by $W_1$ does.

### Example 3: saturation

When the discriminator assigns a fake sample $D(G(z)) = 0.01$, the gradient of the original generator loss $\log(1 - D)$ with respect to the discriminator's logit is $-0.010$, and the gradient of the non-saturating loss $-\log D$ is $-0.990$: 99 times stronger exactly when the generator most needs to learn.

### Example 4: mode coverage on eight Gaussians

The real data are eight tight Gaussians on a circle of radius 2 (standard deviation 0.05).
Both use two-hidden-layer MLPs of width 128; the GAN trains for 3,000 generator steps, the WGAN-GP for 2,000 generator steps with 5 critic steps each (the critic's gradient penalty makes each step several times more expensive).
A mode counts as covered if at least 1 percent of 5,000 samples fall within 0.15 (3 standard deviations) of its center; high-quality samples are those within that radius of some mode.

| Model | Modes covered | High-quality samples |
| :--- | :--- | :--- |
| Non-saturating GAN | 8/8 on macOS (at least 6/8 asserted) | about 0.70 on macOS (0.1 to 0.8 asserted) |
| WGAN-GP | 8/8 on macOS (at least 6/8 asserted) | about 0.21 on macOS (0.1 to 0.8 asserted) |

![Real eight-Gaussian data and samples from a non-saturating GAN and a WGAN-GP](assets/gan-eight-gaussians.png)

Neither model collapses here, but neither is sharp: a generator is a continuous map from a connected noise space, so it cannot jump between separate clusters and instead draws thin bridges between neighboring modes, the arcs in the figure.
On macOS arm64 the non-saturating GAN puts about 70 percent of its samples on a mode; the WGAN-GP, with fewer generator steps and a smoother critic, also avoids collapse but leaves more samples in between (about 20 percent on a mode).
Results on this toy depend on seeds, step counts and even the CPU platform (the WGAN-GP covers 8/8 modes on macOS arm64 but 7/8 on Linux x86-64, so the code asserts at least 6/8 for each, and the high-quality fraction moves as much, so it asserts only 0.1 to 0.8), which is itself the lesson: GAN training needs several seeds and a sample-based check, not a single loss curve.

### Example 5: FID and its sample-size bias

FID between two independent samples from the same 64-dimensional standard normal, using the raw coordinates as features:

| Sample size $n$ | FID (about) |
| :--- | :--- |
| 200 | 11.286 |
| 2,000 | 1.089 |
| 20,000 | 0.115 |

The true value is 0, but the estimate is far from it at small $n$ because the covariance estimates are noisy.
A real difference, shifting every coordinate's mean by 0.1, has a true FID of $64 \times 0.1^2 = 0.64$; at $n = 20{,}000$ the estimate is about 0.778, which is the true 0.64 plus roughly the 0.115 of bias seen between identical distributions at that size, while at $n = 200$ the bias alone (about 11.286) is more than ten times the whole estimate at $n = 20{,}000$.
Always compare FIDs at the same $n$, and preferably report the spread over resamples.

## Pitfalls

- **Reading GAN loss curves as progress.**
  The losses describe a moving game, not sample quality; monitor samples, FID or coverage at fixed checkpoints.
- **Comparing FID across sample sizes or feature extractors.**
  The bias depends on both; fix them, and use enough samples (tens of thousands for images).
- **Declaring success from good-looking samples.**
  A collapsed generator produces sharp, convincing samples of a few modes; check coverage and recall.
- **Using the saturating generator loss.**
  The generator stalls as soon as the discriminator gets good; use the non-saturating or Wasserstein loss.
- **Synthetic data as a privacy guarantee.**
  GANs can memorize and reproduce training rows; measure nearest-neighbor distances and, if privacy is required, use differential privacy.
- **Training on synthetic data and testing on synthetic data.**
  Evaluate downstream models on real held-out data, or the synthetic data's artifacts will look like signal.

## Flashcards

#flashcards/ds/dl

Write the GAN value function.
?
$V(D, G) = \mathbb{E}_{x\sim p_{data}}[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]$, maximized by $D$ and minimized by $G$.

What is the optimal discriminator for a fixed generator?
?
$D^*(x) = p_{data}(x)/(p_{data}(x) + p_g(x))$.

What divergence does the original GAN minimize at the optimal discriminator?
?
The Jensen-Shannon divergence: $V(D^*, G) = -\log 4 + 2\,\mathrm{JSD}(p_{data}\Vert p_g)$.

Why use the non-saturating generator loss?
?
When the discriminator rejects fakes confidently, $\log(1 - D(G(z)))$ has almost no gradient; maximizing $\log D(G(z))$ gives a strong gradient there with the same fixed point.

What is mode collapse?
?
The generator produces only a few modes of the data distribution, often hopping between them as the discriminator adapts.

Why does the Wasserstein distance help GAN training?
?
For non-overlapping distributions JSD is constant at $\log 2$ and gives no direction, while $W_1$ shrinks smoothly as the distributions approach.

What does WGAN-GP penalize?
?
The critic's gradient norm deviating from 1 at points interpolated between real and generated samples, enforcing the 1-Lipschitz constraint softly.

Write the FID formula.
?
$\lVert \mu_r - \mu_g\rVert^2 + \mathrm{tr}(\Sigma_r + \Sigma_g - 2(\Sigma_r\Sigma_g)^{1/2})$, computed on feature embeddings of real and generated samples.

Why must FID be compared at equal sample sizes?
?
It is biased upward for finite samples, and the bias shrinks with $n$, so smaller samples look worse even from identical distributions.

What should you check before using GAN-generated tabular data?
?
Fidelity (marginals and correlations), utility (train on synthetic, test on real), coverage, and privacy (nearest-neighbor distance to training rows).

## Connections

- Before this: [Autoencoders and Variational Autoencoders](09-Autoencoders-and-Variational-Autoencoders.md) and [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) for KL and JSD.
- Next: [Diffusion Models](11-Diffusion-Models.md), which replaced GANs as the default image generator.
- Uses: synthetic data and privacy in [Privacy-Preserving Data Science](../17-ML-in-Production/07-Privacy-Preserving-Data-Science.md), and [Imbalanced Data](../08-Machine-Learning-Foundations/11-Imbalanced-Data.md) for when oversampling with generated data helps.
- In The-Quant-Prep: [Machine Learning for Finance](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/README.md), where low signal-to-noise data makes generated samples especially hard to validate.
- Labs: [deep dream](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/deep-dream) for generating images by gradient ascent on a trained CNN, an older cousin of adversarial generation.

## Further reading

- Goodfellow et al., "Generative adversarial nets", NeurIPS (2014), and Goodfellow, "NIPS 2016 tutorial: generative adversarial networks" (2016).
- Radford, Metz and Chintala, "Unsupervised representation learning with deep convolutional generative adversarial networks" (DCGAN), ICLR (2016).
- Arjovsky, Chintala and Bottou, "Wasserstein GAN", ICML (2017); Gulrajani et al., "Improved training of Wasserstein GANs", NeurIPS (2017).
- Heusel et al., "GANs trained by a two time-scale update rule converge to a local Nash equilibrium", NeurIPS (2017): TTUR and FID.
- Chong and Forsyth, "Effectively unbiased FID and Inception score and where to find them", CVPR (2020).
- Karras, Laine and Aila, "A style-based generator architecture for generative adversarial networks" (StyleGAN), CVPR (2019).
- Xu, Skoularidou, Cuesta-Infante and Veeramachaneni, "Modeling tabular data using conditional GAN" (CTGAN), NeurIPS (2019).
