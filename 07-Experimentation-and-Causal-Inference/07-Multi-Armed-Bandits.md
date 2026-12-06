---
type: concept
level: advanced
track: [product, ml]
status: solid
prereqs: [ab-testing-fundamentals-and-design, sequential-testing-and-always-valid-inference]
est_hours: 3
sources: [Lattimore and Szepesvari - Bandit Algorithms - Cambridge University Press 2020, Auer Cesa-Bianchi and Fischer - Finite-time analysis of the multiarmed bandit problem - Machine Learning 2002, Russo Van Roy Kazerouni Osband and Wen - A Tutorial on Thompson Sampling - Foundations and Trends in Machine Learning 2018, Chapelle and Li - An Empirical Evaluation of Thompson Sampling - NeurIPS 2011, Nie Tian Taylor and Zou - Why adaptively collected data have negative bias and how to correct for it - AISTATS 2018]
---

# Multi-Armed Bandits

An A/B test spends traffic evenly to learn which variant is best, then exploits the answer.
A bandit learns and exploits at the same time, shifting traffic toward variants that look better as evidence accumulates.
It loses less reward along the way, but it answers a different question, and its data are harder to draw conclusions from.

## TL;DR

- The explore-exploit trade-off: every impression spent on a worse arm costs reward now but buys information that improves later choices.
- Regret is the reward lost relative to always playing the best arm; good algorithms keep it growing like $\log T$ rather than linearly.
- Epsilon-greedy explores at a fixed rate, UCB1 plays the arm with the highest optimistic bound, and Thompson sampling plays each arm with its posterior probability of being best.
- On arms converting at 10, 11 and 13 percent, over 10,000 rounds, Thompson sampling lost 42.5 conversions against 166.7 for a uniform A/B test; UCB1 lost 124.1 because its exploration bonus assumes much noisier rewards than these.
- Use bandits when the goal is reward during the test (short-lived content, many variants, continuous optimization), not when the goal is an unbiased effect estimate: adaptive allocation biased the weak arms' sample means downward by 7 to 11 percent of their value.

## Learning objectives

- Define regret and explain why an A/B test has linear regret.
- Implement epsilon-greedy, UCB1 and Thompson sampling for Bernoulli rewards.
- Compare policies by simulated regret and explain the ranking.
- Explain why adaptively collected data give biased estimates and what this means for inference.
- Decide between an A/B test and a bandit for a given product problem.

## Core concepts

### The problem

There are $K$ arms (variants) with unknown mean rewards $\mu_1, \dots, \mu_K$; at each round $t$ the policy picks an arm $A_t$ and observes a reward drawn from it.
The best arm has mean $\mu^* = \max_a \mu_a$, and each arm's gap is $\Delta_a = \mu^* - \mu_a$.
The (pseudo-)regret after $T$ rounds is

$$
R_T = T\mu^* - E\left[\sum_{t=1}^T \mu_{A_t}\right] = \sum_a \Delta_a\,E[N_a(T)],
$$

where $N_a(T)$ is the number of times arm $a$ was played.
Regret is small when bad arms are played rarely.

An A/B test with uniform allocation plays every arm $T/K$ times, so its regret is $T \cdot \overline{\Delta}$, linear in $T$.
Lai and Robbins (1985) showed that any consistent policy must play each suboptimal arm at least about $\ln T / \mathrm{KL}(\mu_a, \mu^*)$ times, so the best achievable regret grows like $\log T$.

> [!tip] Intuition
> An A/B test is a scientist: it runs the experiment to the end, then acts.
> A bandit is a gambler who keeps a notebook: it bets on whatever looks best but keeps placing small bets on the others in case the notebook is wrong.

### Three policies

**Epsilon-greedy.**
With probability $\varepsilon$ pick a random arm, otherwise the arm with the best sample mean.
Simple and robust, but it keeps exploring at rate $\varepsilon$ forever, so its regret is linear with a small slope unless $\varepsilon$ decays.

**UCB1** (Auer, Cesa-Bianchi and Fischer 2002).
Play the arm with the largest upper confidence bound

$$
\hat\mu_a + \sqrt{\frac{2\ln t}{N_a}} .
$$

The bonus is large for rarely played arms ("optimism in the face of uncertainty") and shrinks as an arm is played.
Its regret is $O\left(\sum_{a} \frac{\ln T}{\Delta_a}\right)$.
The bonus is derived from Hoeffding's inequality for rewards in $[0, 1]$, which allows for variance up to $1/4$; Bernoulli rewards at 10 percent have variance $0.09$, so UCB1 explores far more than necessary at low conversion rates.
Variance-aware versions (UCB-V, KL-UCB) fix this.

**Thompson sampling** (Thompson 1933).
Keep a posterior for each arm's mean; at each round draw one sample from each posterior and play the arm with the largest draw.
For Bernoulli rewards with a $\text{Beta}(1, 1)$ prior, the posterior after $s$ successes and $f$ failures is $\text{Beta}(1+s, 1+f)$, so the whole algorithm is a few lines.
Each arm is played with exactly its posterior probability of being the best, which automatically balances exploration and exploitation, and it achieves the Lai-Robbins rate for Bernoulli arms.
The Beta-Binomial model is developed in [The-Quant-Prep: Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md).

```mermaid
flowchart LR
    A[Posterior Beta per arm] --> B[Draw one sample per arm]
    B --> C[Play arm with largest draw]
    C --> D[Observe click or no click]
    D --> E[Update that arm: success or failure count plus one]
    E --> A
```

### Bandits versus A/B tests

| Question | A/B test | Bandit |
| :--- | :--- | :--- |
| Goal | Learn the effect, then decide | Maximize reward while learning |
| Allocation | Fixed, usually equal | Adaptive, shifts toward winners |
| Regret | Linear during the test | Logarithmic in the best case |
| Effect estimate and confidence interval | Unbiased, standard | Biased; needs special methods |
| Guardrail and long-term metrics | Measured for every arm | Weak arms are starved of data |
| Delayed outcomes (retention, revenue) | Fine | Poor: the policy acts before rewards arrive |
| Non-stationarity (trends, day of week) | Averaged out by fixed allocation | Can lock onto an arm that was best last week |

Bandits fit when:

- the decision is short-lived and repeated (headline for today's article, creative for a two-week promotion);
- there are many variants, most of them bad, so equal allocation is expensive;
- the reward is immediate (click, add to cart) and the same as the business goal;
- no one needs a defensible effect size afterwards.

A/B tests fit when the change is permanent, when the launch decision needs a confidence interval, when several metrics and guardrails matter, or when outcomes take days to arrive.

### Adaptive data and biased estimates

When a policy plays an arm less after bad luck and more after good luck, the arm's sample mean is biased downward: unlucky early draws are "locked in" because the arm stops being sampled before regression to the mean can correct them (Nie, Tian, Taylor and Zou 2018).
Standard confidence intervals are also invalid, because the number of pulls depends on the outcomes.
If you need inference from bandit data, use inverse-propensity weighting with the logged allocation probabilities, or reserve a uniformly randomized slice of traffic.

### Contextual bandits

When the best arm depends on the user (device, history), a contextual bandit models the reward as a function of context and arm, for example a linear model per arm (LinUCB; Li, Chu, Langford and Schapire 2010) or a Bayesian model with Thompson sampling.
This is the bridge to personalization and reinforcement learning; see [Reinforcement Learning Fundamentals](../15-Applied-Domains/05-Reinforcement-Learning-Fundamentals.md) and [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md).

## Worked examples

All numbers below are computed in [code/multi_armed_bandits.py](code/multi_armed_bandits.py), averaging 500 independent simulations of 10,000 rounds.
The three arms convert at 10, 11 and 13 percent.

### Example 1: regret of five policies

| Policy | Mean regret after 10,000 rounds | Share of traffic on the best arm |
| :--- | :--- | :--- |
| Uniform A/B test for the whole horizon | 166.7 | 0.333 |
| Explore 1,000 per arm, then commit to the leader | 65.4 | 0.726 |
| Epsilon-greedy, $\varepsilon = 0.1$ | 67.2 | 0.717 |
| UCB1 | 124.1 | 0.491 |
| Thompson sampling | 42.5 | 0.817 |

The uniform regret matches the formula $T\,\overline\Delta = 10{,}000 \times (0.03 + 0.02 + 0)/3 = 166.7$.
Thompson sampling loses a quarter of what the A/B test loses.
Explore-then-commit, which is an A/B test followed by shipping the winner, is competitive once it commits, which is the practical point: a well-run A/B test is a reasonable bandit if the horizon after the decision is long.
Its regret comes from two sources: the 3,000 exploration rounds, and the 10.6 percent of runs that commit to a worse arm (it picks the best arm in 89.4 percent) and keep it for the remaining 7,000 rounds.
UCB1 is the weakest adaptive policy here because its Hoeffding bonus is sized for rewards with variance up to $1/4$.

![Mean cumulative regret of five policies over 10,000 rounds](assets/bandit-regret.png)

### Example 2: biased estimates from adaptive data

Under Thompson sampling the three arms are played 594, 1,234 and 8,172 times on average.
Averaged over the 500 simulations, the sample means are off by $-0.0110$, $-0.0079$ and $-0.0004$ from the true rates.
The worst arm's estimate is 1.1 points too low, an 11 percent relative error, while the same estimates under uniform allocation are unbiased to within 0.0003.
The worst arm's estimate also has a median standard error of 0.0137, more than its 1-point gap to the second arm, so even an unbiased estimate could not separate the two.

### Example 3: when the world changes

At round 5,000, the worst arm jumps from 10 to 16 percent and becomes the best.

| Thompson sampling | Regret in rounds 1-5,000 | Regret in rounds 5,001-10,000 | Total |
| :--- | :--- | :--- | :--- |
| Plain (all history counts equally) | 33.2 | 113.6 | 146.8 |
| Discounted (past evidence decays by 0.999 per round) | 50.1 | 62.0 | 112.1 |

Plain Thompson sampling is so confident after 5,000 rounds that it rarely revisits the arm it wrote off, so it is slow to notice the change.
Discounting keeps the posteriors humble: it costs some regret while the world is stable and saves much more when it is not.

## Pitfalls

- **Using a bandit when you need an effect estimate.**
  Bandit estimates are biased and their naive intervals are invalid; if leadership will ask "how much better is it?", run an A/B test or keep a uniform slice.
- **Optimizing a proxy reward.**
  Bandits greedily maximize whatever reward you give them; optimizing clicks can promote clickbait that hurts retention.
- **Delayed or slow feedback.**
  If conversions arrive days later, the policy acts on incomplete data; use batched updates and a reward available within the decision cycle.
- **Assuming stationarity.**
  Day-of-week and novelty effects make early winners look better than they are; discount or use sliding windows.
- **Forgetting the logging.**
  Log the probability with which each arm was chosen; without it, offline evaluation and unbiased reanalysis are impossible.
- **Comparing algorithms on one simulated run.**
  Regret is noisy; average many replications and report the spread.

## Flashcards

#flashcards/ds/exp

Define regret for a multi-armed bandit.
?
The expected reward lost by not always playing the best arm: $T\mu^* - E[\sum_t \mu_{A_t}] = \sum_a \Delta_a E[N_a(T)]$.

Why does an A/B test have linear regret?
?
It plays every arm a fixed share of the time for the whole test, so each round loses the average gap regardless of what has been learned.

What is the best achievable regret rate, and who proved it?
?
Logarithmic in $T$, with each suboptimal arm played about $\ln T/\mathrm{KL}(\mu_a, \mu^*)$ times (Lai and Robbins 1985).

Describe Thompson sampling for Bernoulli arms.
?
Keep a $\text{Beta}(1+s_a, 1+f_a)$ posterior per arm, draw one sample from each, play the arm with the largest draw, and update its counts.

What is the UCB1 index?
?
$\hat\mu_a + \sqrt{2\ln t/N_a}$: the sample mean plus an optimism bonus that shrinks as the arm is played.

Why did UCB1 do poorly on arms with 10 to 13 percent conversion?
?
Its Hoeffding bonus assumes reward variance up to $1/4$, but Bernoulli rewards at 10 percent have variance 0.09, so it over-explores; KL-UCB or Thompson sampling adapt to the actual variance.

Why are sample means from bandit data biased?
?
Arms that get unlucky early are played less, so their low estimates are not corrected by later data; the bias is downward for weak arms.

Give three situations where a bandit beats an A/B test.
?
Short-lived decisions such as daily headlines, many variants where most are bad, and immediate rewards that equal the business goal with no need for a precise effect estimate.

Give three situations where an A/B test beats a bandit.
?
Permanent launches needing an effect size and interval, several metrics and guardrails to check, and delayed outcomes such as retention or revenue.

How do you make a bandit robust to non-stationarity?
?
Discount old observations or use a sliding window so posteriors stay uncertain enough to notice changes.

## Connections

- Before this: [A/B Testing Fundamentals](01-AB-Testing-Fundamentals-and-Design.md) and [Sequential Testing](06-Sequential-Testing-and-Always-Valid-Inference.md), the other way to stop early.
- Next: [Reinforcement Learning Fundamentals](../15-Applied-Domains/05-Reinforcement-Learning-Fundamentals.md), where actions also change future states, and [Heterogeneous Treatment Effects and Uplift](12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md) for targeting policies learned from experiments.
- Applied: [Recommender Systems](../15-Applied-Domains/01-Recommender-Systems.md) for exploration in recommendations.
- In The-Quant-Prep: [Bayesian Inference](https://github.com/shreejitverma/The-Quant-Prep/blob/main/02-Statistics-and-Econometrics/07-Bayesian-Inference.md) for Beta-Binomial updating, [Online Learning and Linear Models at Scale](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/04-Online-Learning-and-Linear-Models-at-Scale.md) for regret in online convex optimization, and [Reinforcement Learning for Trading](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/08-Reinforcement-Learning-for-Trading.md).
- Labs: [Experimental Design simulation exercises](../90-Archive/18-Career/Data-Scientist-Career-Path/8.%20Hypothesis%20Testing/3.%20Experimental%20Design) as a starting point for simulating allocation rules.

## Further reading

- Lattimore and Szepesvari, *Bandit Algorithms* (Cambridge University Press, 2020): the modern reference, free online.
- Russo, Van Roy, Kazerouni, Osband and Wen, "A Tutorial on Thompson Sampling", *Foundations and Trends in Machine Learning* 11 (2018).
- Auer, Cesa-Bianchi and Fischer, "Finite-time analysis of the multiarmed bandit problem", *Machine Learning* 47 (2002): UCB1 and its regret bound.
- Chapelle and Li, "An Empirical Evaluation of Thompson Sampling", NeurIPS (2011).
- Li, Chu, Langford and Schapire, "A contextual-bandit approach to personalized news article recommendation", WWW (2010): LinUCB.
- Nie, Tian, Taylor and Zou, "Why adaptively collected data have negative bias and how to correct for it", AISTATS (2018).
- Lai and Robbins, "Asymptotically efficient adaptive allocation rules", *Advances in Applied Mathematics* 6 (1985).
