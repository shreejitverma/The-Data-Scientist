---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [pytorch-fundamentals, information-theory-for-ml, pca-in-practice]
est_hours: 4
sources: [Goodfellow Bengio and Courville - Deep Learning (MIT Press 2016) ch 14 and 20, Kingma and Welling - Auto-encoding variational Bayes - ICLR 2014, Rezende Mohamed and Wierstra - Stochastic backpropagation and approximate inference in deep generative models - ICML 2014, Kingma and Welling - An introduction to variational autoencoders - Foundations and Trends in ML 2019, Vincent et al. - Extracting and composing robust features with denoising autoencoders - ICML 2008, Baldi and Hornik - Neural networks and principal component analysis - Neural Networks 1989, Higgins et al. - beta-VAE - ICLR 2017, Murphy - Probabilistic Machine Learning - Advanced Topics (MIT Press 2023) ch 21]
---

# Autoencoders and Variational Autoencoders

An autoencoder learns to compress its input into a short code and reconstruct it; what it keeps in the code is a learned representation.
A variational autoencoder turns that idea into a probabilistic generative model with a principled training objective, the evidence lower bound, and a smooth latent space you can sample from.

## TL;DR

- An undercomplete autoencoder squeezes the input through a bottleneck; with linear layers and squared error it learns the PCA subspace (test MSE about 0.053 on digits, the same as PCA's), and nonlinear layers beat PCA (about 0.036).
- Denoising autoencoders reconstruct clean inputs from corrupted ones, and sparse autoencoders penalize code activity; both prevent an overcomplete autoencoder from learning the identity.
- A VAE has an encoder $q_\phi(z \mid x)$, a decoder $p_\theta(x \mid z)$ and a prior $p(z) = \mathcal N(0, I)$, and maximizes $\mathrm{ELBO} = \mathbb{E}_q[\log p_\theta(x \mid z)] - \mathrm{KL}(q_\phi(z\mid x) \,\Vert\, p(z)) \le \log p_\theta(x)$.
- The reparameterization trick writes $z = \mu + \sigma \odot \epsilon$ with $\epsilon \sim \mathcal N(0, I)$ so gradients flow through the sampling; its gradient estimates had variance 1.01 against 21.9 for the score-function estimator in the example.
- The KL term organizes the latent space: on digits a 2-D VAE code separates classes far better than 2-D PCA (5-nearest-neighbor accuracy about 0.87 versus 0.61).

## Learning objectives

- Build undercomplete, denoising and sparse autoencoders and explain what stops each from learning the identity.
- Relate a linear autoencoder to PCA.
- Derive the ELBO and the closed-form KL divergence between a diagonal Gaussian and the standard normal.
- Explain the reparameterization trick and why it beats the score-function estimator here.
- Train a VAE, read its two loss terms, and use its latent space for visualization, generation and anomaly scoring.

## Core concepts

### Autoencoders

An autoencoder is an encoder $f$ mapping $x$ to a code $h = f(x)$ and a decoder $g$ mapping it back, trained to make $g(f(x)) \approx x$:

$$
\min_{f, g} \; \frac{1}{n} \sum_i \lVert x_i - g(f(x_i)) \rVert^2 .
$$

The reconstruction is not the point; the code is.
To make the code useful, the autoencoder must be prevented from copying its input:

| Variant | Constraint | What it learns | Typical use |
| :--- | :--- | :--- | :--- |
| Undercomplete | Code smaller than the input | The main directions of variation; PCA if linear | Compression, visualization, features |
| Denoising (Vincent et al. 2008) | Reconstruct clean $x$ from corrupted $\tilde x$ | The data manifold: how to project noisy points back onto it | Denoising, robust features, pretraining |
| Sparse | Penalty such as $\lambda \lVert h \rVert_1$ on the code | A few active units per input; parts-based features | Interpretable features, dictionary learning |
| Contractive | Penalty on $\lVert \partial h / \partial x\rVert_F^2$ | Codes insensitive to small input changes | Robust representations |

```mermaid
flowchart LR
    X[x] --> E[encoder f] --> H["code h (bottleneck)"] --> D[decoder g] --> R["reconstruction x-hat"]
    R -. "loss: distance(x, x-hat)" .-> X
```

**Linear autoencoders are PCA.**
Baldi and Hornik (1989) showed that a linear autoencoder with a $k$-dimensional code trained with squared error spans the same subspace as the top $k$ principal components (though not necessarily the same orthogonal basis).
Nonlinear encoders can follow curved structure that PCA must approximate with flat subspaces; see [PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md) and [Manifold Learning](../10-Unsupervised-Learning/07-Manifold-Learning-t-SNE-and-UMAP.md) for the alternatives.

**Autoencoders for anomaly detection.**
Train on normal data only; reconstruction error is then low for inputs like the training data and high for unusual ones, which makes it an anomaly score.
It works when anomalies are structurally different, and fails when the autoencoder generalizes well enough to reconstruct anomalies too; compare it with simpler baselines in [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md).

### From autoencoders to generative models

A plain autoencoder's code space has holes: decoding a random point between two codes can give garbage, because nothing in training asked the space to be continuous or to match any known distribution.
A **variational autoencoder** (Kingma and Welling 2014; Rezende et al. 2014) fixes this by making the model probabilistic:

- **Prior**: $p(z) = \mathcal N(0, I)$.
- **Decoder (likelihood)**: $p_\theta(x \mid z)$, for example independent Bernoulli or Gaussian pixels whose parameters a network computes from $z$.
- **Encoder (approximate posterior)**: $q_\phi(z \mid x) = \mathcal N(\mu_\phi(x), \mathrm{diag}\,\sigma^2_\phi(x))$, since the true posterior $p_\theta(z \mid x)$ is intractable.

To generate, sample $z \sim p(z)$ and decode it.

### The ELBO, derived

The marginal likelihood $\log p_\theta(x) = \log \int p_\theta(x \mid z) p(z)\,dz$ is intractable.
For any distribution $q(z \mid x)$, multiply and divide by it inside the log and apply Jensen's inequality:

$$
\log p_\theta(x) = \log \mathbb{E}_{q}\!\left[\frac{p_\theta(x \mid z)\, p(z)}{q(z \mid x)}\right] \ge \mathbb{E}_{q}\!\left[\log \frac{p_\theta(x \mid z)\, p(z)}{q(z \mid x)}\right] = \underbrace{\mathbb{E}_{q}[\log p_\theta(x \mid z)]}_{\text{reconstruction}} - \underbrace{\mathrm{KL}\big(q(z \mid x)\,\Vert\, p(z)\big)}_{\text{regularizer}} .
$$

The gap is exactly $\mathrm{KL}(q(z \mid x) \,\Vert\, p_\theta(z \mid x))$, so maximizing the ELBO over $\phi$ makes $q$ a better approximation of the true posterior, and maximizing over $\theta$ raises a lower bound on the likelihood.

- The **reconstruction term** rewards codes that let the decoder rebuild $x$; with a Bernoulli decoder it is the negative binary cross-entropy, with a Gaussian decoder a scaled squared error.
- The **KL term** pulls each $q(z \mid x)$ toward the prior, which fills the holes in the code space and makes sampling from $\mathcal N(0, I)$ produce plausible outputs.

For a diagonal Gaussian $q = \mathcal N(\mu, \mathrm{diag}\,\sigma^2)$ and a standard normal prior the KL is closed-form:

$$
\mathrm{KL}\big(\mathcal N(\mu, \sigma^2) \,\Vert\, \mathcal N(0, 1)\big) = \tfrac12 \sum_j \left(\mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2\right).
$$

The KL divergence and cross-entropy themselves are introduced in [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md).

### The reparameterization trick

The reconstruction term is an expectation over $z \sim q_\phi(z \mid x)$, and we need its gradient with respect to $\phi$, the parameters of the distribution being sampled.
Sampling is not differentiable, but it can be rewritten as a differentiable function of the parameters and parameter-free noise:

$$
z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \qquad \epsilon \sim \mathcal N(0, I) .
$$

Now $\nabla_\phi \mathbb{E}_\epsilon[f(z)] = \mathbb{E}_\epsilon[\nabla_\phi f(\mu_\phi + \sigma_\phi \epsilon)]$, estimated with one sample per example and ordinary backpropagation.
The general-purpose alternative, the score-function (REINFORCE) estimator $\mathbb{E}_q[f(z)\, \nabla_\phi \log q_\phi(z)]$, is also unbiased but usually has far higher variance, because it uses only the value of $f$ and not its slope.

```mermaid
flowchart LR
    X[x] --> ENC[encoder] --> MU[mu]
    ENC --> LV["log sigma^2"]
    EPS["epsilon ~ N(0, I)"] --> Z
    MU --> Z["z = mu + sigma * epsilon"]
    LV --> Z
    Z --> DEC[decoder] --> XH["p(x given z)"]
    MU --> KL["KL to N(0, I)"]
    LV --> KL
```

### Working with VAEs in practice

- **Blurry samples.** A Gaussian or Bernoulli decoder that factorizes over pixels averages over the uncertainty it cannot model, so VAE samples are smoother than GAN or diffusion samples ([GANs](10-Generative-Adversarial-Networks.md), [Diffusion Models](11-Diffusion-Models.md)).
- **Posterior collapse.** A powerful decoder can ignore $z$, driving the KL term to zero; KL annealing (ramp the KL weight from 0 to 1) or a weaker decoder helps.
- **$\beta$-VAE** (Higgins et al. 2017) multiplies the KL term by $\beta > 1$ to push toward disentangled latent factors at the cost of reconstruction.
- **Latent diffusion** uses an autoencoder (with a KL or vector-quantization regularizer) to compress images before running diffusion in its latent space, which is how VAEs survive in modern image generators.
- **Anomaly scores.** The negative ELBO of an input is a principled anomaly score, often better than raw reconstruction error.

## Worked examples

All numbers below are computed in [code/autoencoders_and_variational_autoencoders.py](code/autoencoders_and_variational_autoencoders.py) on the scikit-learn digits (pixel values scaled to $[0, 1]$; 1,257 training and 540 test images).

### Example 1: a linear autoencoder rediscovers PCA

With a 2-dimensional code, test reconstruction MSE:

| Model | Test MSE |
| :--- | :--- |
| PCA, 2 components | about 0.053 |
| Linear autoencoder 64-2-64 | about 0.053 |
| Nonlinear autoencoder 64-128-2-128-64 | about 0.036 |

The linear autoencoder converges to the PCA optimum; the nonlinear one uses the same 2 numbers per image to keep about 31 percent less error.

### Example 2: denoising

Gaussian noise with $\sigma = 0.3$ gives an MSE of about 0.091 against the clean test images (the noise variance, 0.09).
Clipping to $[0, 1]$ brings it to about 0.052; a denoising autoencoder trained to map noisy to clean images brings it to about 0.019, by projecting each noisy image back onto the set of plausible digits.

### Example 3: sparsity in an overcomplete code

With 256 code units for 64 pixels and no penalty, about 66 percent of code units are active (above $10^{-3}$) and the reconstruction error is below 0.001: the network has learned something close to the identity.
An L1 penalty of $10^{-3}$ on the code cuts the active fraction to about 16 percent at a reconstruction MSE of about 0.001, so each image is described by a few dozen active features.

### Example 4: the KL term, two ways

For $q = \mathcal N(1, 0.5^2)$ the closed form gives $\tfrac12(1 + 0.25 - 1 - \log 0.25) = 0.8181$; a Monte Carlo average of $\log q(z) - \log p(z)$ over a million samples gives 0.8188.

### Example 5: reparameterization versus the score function

Estimate $\frac{d}{d\mu}\mathbb{E}[z^2]$ for $z \sim \mathcal N(\mu = 1, \sigma = 0.5)$, whose true value is $2\mu = 2$, from 100,000 single-sample estimates:

| Estimator | Mean | Variance |
| :--- | :--- | :--- |
| Reparameterization: $2(\mu + \sigma\epsilon)$ | 2.000 | 1.01 |
| Score function: $z^2 (z - \mu)/\sigma^2$ | 2.010 | 21.9 |

Both are unbiased; the reparameterized estimator's variance is $4\sigma^2 = 1$, more than 20 times smaller, which is why VAEs train with it.

### Example 6: a 2-D VAE on digits

A VAE with a 2-dimensional latent space, Bernoulli pixel likelihood and 64-128-128 encoder and decoder, trained for 4,000 Adam steps:

- Test negative ELBO about 24 nats per image: reconstruction about 21 plus KL about 3.0.
- A 5-nearest-neighbor classifier on the encoder means reaches about 0.87 test accuracy; on 2-D PCA scores it reaches about 0.61.

![Test digits in a 2-D VAE latent space and decoder outputs on a grid of latent points](assets/vae-latent-space-digits.png)

The left panel shows the KL term at work: codes fill a roughly standard-normal disk with digit classes in contiguous regions.
The right panel decodes a grid of latent points: neighboring points decode to similar digits and the transitions between classes are gradual, which is what "a smooth latent space" means.

## Pitfalls

- **Overcomplete autoencoder without a constraint.**
  It learns the identity (Example 3) and its code is useless; add a bottleneck, noise or a sparsity penalty.
- **Judging an autoencoder by reconstruction alone.**
  Low reconstruction error says nothing about whether the code is useful; evaluate the code on the downstream task.
- **Mismatched likelihood.**
  Squared error assumes Gaussian pixels with a fixed variance, and its scale relative to the KL term silently sets an effective $\beta$; choose the likelihood deliberately and report both terms.
- **Summing versus averaging.**
  The ELBO sums over pixels and latent dimensions; averaging the reconstruction over pixels while summing the KL overweights the KL by the number of pixels and collapses the posterior.
- **Sampling from the encoder at evaluation time.**
  For features and visualization use the mean $\mu(x)$; sample only for generation or ELBO estimates.
- **Using reconstruction error for anomaly detection without a baseline.**
  Compare against isolation forests or simple distance-based scores on the same data.

## Flashcards

#flashcards/ds/dl

What stops an undercomplete autoencoder from learning the identity?
?
The code is smaller than the input, so the network must keep only the most important directions of variation.

What does a linear autoencoder with squared error learn?
?
The same subspace as the top $k$ principal components (Baldi and Hornik 1989), though not necessarily the same basis.

What is a denoising autoencoder trained to do?
?
Reconstruct the clean input from a corrupted version, which forces it to learn the structure of the data rather than copy its input.

Write the ELBO.
?
$\mathbb{E}_{q(z\mid x)}[\log p_\theta(x\mid z)] - \mathrm{KL}(q(z\mid x) \Vert p(z))$, a lower bound on $\log p_\theta(x)$ whose gap is $\mathrm{KL}(q(z\mid x) \Vert p_\theta(z\mid x))$.

What is the KL divergence from $\mathcal N(\mu, \sigma^2)$ to $\mathcal N(0, 1)$?
?
$\tfrac12(\mu^2 + \sigma^2 - 1 - \log\sigma^2)$, summed over dimensions for a diagonal Gaussian.

What is the reparameterization trick?
?
Writing $z = \mu + \sigma \odot \epsilon$ with $\epsilon \sim \mathcal N(0, I)$, so the sample is a differentiable function of the encoder outputs and gradients flow through it.

Why is the reparameterized gradient preferred over the score-function estimator?
?
Both are unbiased, but the reparameterized one uses the gradient of the function and usually has much lower variance.

What do the two ELBO terms do to the latent space?
?
Reconstruction makes codes informative about $x$; the KL term pulls each code distribution toward $\mathcal N(0, I)$, filling holes so random samples decode to plausible outputs.

What is posterior collapse?
?
A strong decoder ignores $z$, the KL term goes to zero and the latent space carries no information; KL annealing or a weaker decoder helps.

Why are VAE samples often blurry?
?
A decoder that factorizes over pixels averages over the uncertainty it cannot represent, producing the mean of plausible images rather than one sharp sample.

## Connections

- Before this: [PyTorch Fundamentals](04-PyTorch-Fundamentals.md), [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) and [PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md).
- Next: [Generative Adversarial Networks](10-Generative-Adversarial-Networks.md) and [Diffusion Models](11-Diffusion-Models.md); latent diffusion runs inside a VAE-style latent space.
- Uses: [Anomaly Detection](../10-Unsupervised-Learning/09-Anomaly-Detection.md), [Matrix Factorization, SVD and NMF](../10-Unsupervised-Learning/08-Matrix-Factorization-SVD-and-NMF.md) for the linear relatives, and [Bayesian Data Analysis in Practice](../06-Statistics-for-Data-Science/11-Bayesian-Data-Analysis-in-Practice.md) for variational inference in statistical models.
- In The-Quant-Prep: [Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md) for posteriors and the evidence the ELBO bounds, and [PCA and Factor Structure](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/05-PCA-and-Factor-Structure.md) for the linear special case.
- Labs: the Keras [autoencoders and embeddings notebook](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/keras-tutorial).

## Further reading

- Kingma and Welling, "Auto-encoding variational Bayes", ICLR (2014), and their longer "An introduction to variational autoencoders", *Foundations and Trends in Machine Learning* (2019).
- Rezende, Mohamed and Wierstra, "Stochastic backpropagation and approximate inference in deep generative models", ICML (2014).
- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press 2016), chapter 14 (autoencoders) and section 20.10.3 (VAEs).
- Vincent, Larochelle, Bengio and Manzagol, "Extracting and composing robust features with denoising autoencoders", ICML (2008).
- Baldi and Hornik, "Neural networks and principal component analysis: learning from examples without local minima", *Neural Networks* 2 (1989).
- Higgins et al., "beta-VAE: learning basic visual concepts with a constrained variational framework", ICLR (2017).
- Murphy, *Probabilistic Machine Learning: Advanced Topics* (MIT Press 2023), chapter 21 on VAEs.
