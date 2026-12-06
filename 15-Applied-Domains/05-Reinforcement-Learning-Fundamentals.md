---
type: concept
level: advanced
track: [ml]
status: solid
prereqs: [the-machine-learning-problem-setup, multi-armed-bandits]
est_hours: 5
sources: [Sutton and Barto - Reinforcement Learning - An Introduction 2nd ed MIT Press 2018 ch 3 4 6 and 13, Russell and Norvig - Artificial Intelligence - A Modern Approach 4th ed ch 17, Watkins and Dayan - Q-learning - Machine Learning 1992, Williams - Simple statistical gradient-following algorithms for connectionist reinforcement learning - Machine Learning 1992, Levine Kumar Tucker and Fu - Offline reinforcement learning - tutorial review and perspectives - arXiv 2020]
---

# Reinforcement Learning Fundamentals

Supervised learning is told the right answer; a reinforcement learning (RL) agent only learns how good its choices turned out, often many steps later, and its choices decide what data it sees next.
That makes RL the right frame for sequential decisions with delayed consequences, and the wrong one for most problems a data scientist meets, where a bandit, a forecast or a classifier with a decision rule is simpler and safer.

## TL;DR

- An **MDP** is states, actions, transition probabilities, rewards and a discount $\gamma$; a **policy** maps states to actions, and its value $V^\pi(s)$ is the expected discounted return from $s$.
- The **Bellman equations** write a value as immediate reward plus discounted value of the next state; with a known model, **policy iteration** and **value iteration** solve them exactly.
- Without a model, **temporal-difference** methods learn from samples: **Q-learning** (off-policy, learns the optimal policy) and **SARSA** (on-policy, learns the value of the exploring policy it follows).
- **Policy gradient** methods (REINFORCE, actor-critic, PPO) adjust a parameterized policy in the direction $\nabla \log \pi(a \mid s) \times$ advantage; a baseline cuts variance without adding bias.
- In data science, most "RL" is contextual bandits or **offline RL** on logged data, where the hard part is evaluation; RLHF for language models is the most visible full-RL application.

## Learning objectives

- Formulate a sequential decision problem as an MDP and say when a bandit suffices.
- Write the Bellman expectation and optimality equations.
- Run policy evaluation, policy iteration and value iteration on a small gridworld.
- Implement tabular Q-learning and SARSA and explain why they learn different policies.
- Explain the policy-gradient estimator and the role of a baseline.
- Name the obstacles to RL in production: exploration cost, reward design, off-policy evaluation and simulators.

## Core concepts

### The RL problem

```mermaid
flowchart LR
    A[Agent with policy pi] -- action a_t --> E[Environment]
    E -- reward r_t+1 and next state s_t+1 --> A
```

At each step the agent observes state $s_t$, takes action $a_t$, receives reward $r_{t+1}$ and moves to $s_{t+1}$.
Its goal is to maximize the expected **return** $G_t = \sum_{k \ge 0} \gamma^k r_{t+k+1}$, with $0 \le \gamma \le 1$ trading off near and far rewards.

| Setting | Actions change future states? | Feedback | Example |
| :--- | :--- | :--- | :--- |
| Supervised learning | No | Correct label | Churn classifier |
| Multi-armed bandit | No | Reward of the chosen arm only | Headline test |
| Contextual bandit | No | Reward of the chosen arm, given context | Personalized offer per visit |
| Full RL (MDP) | Yes | Delayed reward | Inventory control, dialogue, games, robot control |

If your action today does not change the situation you face tomorrow, use a [bandit](../07-Experimentation-and-Causal-Inference/07-Multi-Armed-Bandits.md): it is far easier to learn and to evaluate.

### Markov decision processes and Bellman equations

An MDP is $(\mathcal S, \mathcal A, P, R, \gamma)$ with $P(s' \mid s, a)$ the transition probability and $R(s, a)$ the expected reward.
The **Markov property** says the state contains everything relevant for the future; choosing the state is the main modeling decision.

For a policy $\pi$, the state value and action value are

$$
V^\pi(s) = \mathbb E_\pi[G_t \mid s_t = s], \qquad Q^\pi(s, a) = \mathbb E_\pi[G_t \mid s_t = s, a_t = a].
$$

They satisfy the **Bellman expectation equation**, and the optimal values satisfy the **Bellman optimality equation**:

$$
V^\pi(s) = \sum_a \pi(a \mid s)\Big[R(s,a) + \gamma \sum_{s'} P(s' \mid s, a) V^\pi(s')\Big],
\qquad
V^*(s) = \max_a \Big[R(s,a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')\Big].
$$

Once $V^*$ (or $Q^*$) is known, the optimal policy is greedy: $\pi^*(s) = \arg\max_a Q^*(s, a)$.

> [!info] Covered in depth elsewhere
> The contraction argument for convergence, backward induction for finite horizons and an optimal-execution MDP are in [The-Quant-Prep RL for trading note](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/08-Reinforcement-Learning-for-Trading.md).
> This note uses the results and focuses on the algorithms and their data-science uses.

### Dynamic programming: when the model is known

| Algorithm | Loop | Cost per iteration | Converges in |
| :--- | :--- | :--- | :--- |
| Policy evaluation | $V \leftarrow \sum_a \pi(a \mid s)[R + \gamma P V]$ for a fixed $\pi$ | $O(\lvert\mathcal S\rvert^2 \lvert\mathcal A\rvert)$ | Geometric, rate $\gamma$ |
| Policy iteration | Evaluate $\pi$ exactly (solve a linear system), then make it greedy; repeat | One linear solve plus one greedy step | Few iterations, often under 10 |
| Value iteration | $V \leftarrow \max_a [R + \gamma P V]$ | $O(\lvert\mathcal S\rvert^2 \lvert\mathcal A\rvert)$ | Many cheap sweeps |

Policy iteration takes few, expensive steps; value iteration takes many, cheap ones; both reach the same optimal policy.
Exact dynamic programming needs the model and a state space small enough to enumerate, which is why it is mostly a teaching tool and a component of larger methods.

### Temporal-difference learning: when the model is unknown

Without $P$, learn from sampled transitions $(s, a, r, s')$.
The **TD error** compares a one-step bootstrapped target with the current estimate:

$$
\text{Q-learning:}\quad Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big],
$$

$$
\text{SARSA:}\quad Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma Q(s',a') - Q(s,a)\big],\ a' \text{ the action actually taken next}.
$$

- **Q-learning is off-policy**: its target uses the greedy action, so it learns $Q^*$ while behaving with an exploring policy such as $\varepsilon$-greedy.
- **SARSA is on-policy**: it learns the value of the policy it actually follows, exploration included, so it prefers actions that are safe under its own random moves.
- **Exploration** is required: $\varepsilon$-greedy picks a random action with probability $\varepsilon$; the bandit note covers smarter choices (UCB, Thompson sampling).

Tabular methods fail when states are many or continuous.
**Function approximation** replaces the table with a model $Q_\theta(s,a)$; DQN (Mnih et al. 2015) uses a neural network, a replay buffer and a slowly updated target network to keep the bootstrapped targets stable.
The max over noisy estimates biases Q-learning upward; double Q-learning fixes it, as derived in the QP note.

### Policy gradients

Value-based methods need $\max_a$, which is awkward for continuous or huge action spaces.
Policy-gradient methods parameterize $\pi_\theta(a \mid s)$ directly and ascend $J(\theta) = \mathbb E[G_0]$:

$$
\nabla_\theta J(\theta) = \mathbb E_\pi\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\big(G_t - b(s_t)\big)\Big].
$$

- Intuition: raise the log-probability of actions that did better than expected, lower it for those that did worse.
- **REINFORCE** (Williams 1992) uses the sampled return $G_t$; unbiased but high-variance.
- A **baseline** $b(s)$ that does not depend on the action keeps the estimator unbiased and cuts its variance; the best simple choice is an estimate of $V(s)$, making $G_t - V(s_t)$ the **advantage**.
- **Actor-critic** methods learn $V$ (the critic) alongside $\pi$ (the actor); **PPO** (Schulman et al. 2017) clips the policy update so a single batch cannot move the policy too far, and is the workhorse of modern deep RL.

The derivation of the policy-gradient theorem and why the baseline is unbiased are in the [QP note](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/08-Reinforcement-Learning-for-Trading.md).

### Where RL shows up in data science

```mermaid
flowchart TD
    A[Sequential decision problem?] --> B{Do actions change future states?}
    B -- no --> C{Context matters?}
    C -- no --> D[A/B test or multi-armed bandit]
    C -- yes --> E[Contextual bandit]
    B -- yes --> F{Can you explore online safely?}
    F -- yes --> G{Accurate simulator available?}
    G -- yes --> H[Train in simulation, then validate online]
    G -- no --> I[Online RL with guardrails]
    F -- no --> J[Offline RL with off-policy evaluation, or a forecast-plus-optimization pipeline]
```

- **Recommendations and notifications**: long-term engagement depends on what you show now (fatigue, habit), so some teams frame them as MDPs; most production systems remain contextual bandits.
- **Pricing, inventory and bidding**: dynamic programming over a demand model is often better than model-free RL.
- **Offline RL**: learning only from logged data without new exploration (Levine et al. 2020); the central difficulty is that the new policy visits states the logs barely cover.
  Off-policy evaluation with importance weights is the same inverse-propensity idea as in [unbiased learning to rank](02-Search-Ranking-and-Learning-to-Rank.md).
- **RLHF**: language models are fine-tuned with a learned reward model and PPO or with DPO, its supervised reformulation; see [The-Distinguished-Engineer post-training chapter](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_05_Post_Training.md).
- **Trading and execution**: covered in [The-Quant-Prep](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/08-Reinforcement-Learning-for-Trading.md).

## Worked examples

All numbers below are computed in [code/reinforcement_learning_fundamentals.py](code/reinforcement_learning_fundamentals.py).

### Example 1: evaluating a random policy

A 4 by 4 grid has terminal corners; every move costs $-1$ and $\gamma = 1$; moves off the grid leave the agent in place (Sutton and Barto, example 4.1).
Iterative policy evaluation of the uniform random policy converges in 258 sweeps (to $10^{-6}$) to

|  |  |  |  |
| :--- | :--- | :--- | :--- |
| 0 | -14 | -20 | -22 |
| -14 | -18 | -20 | -20 |
| -20 | -20 | -18 | -14 |
| -22 | -20 | -14 | 0 |

- A random walker starting next to a terminal still needs 14 steps on average; from the far corners, 22.
- One greedy step on these values is already optimal: from the cell in the second row and second column (value $-18$), moving up or left has action value $-15$ against $-21$ for right or down, which points toward the nearest exit.
  Evaluating even a bad policy and acting greedily improves it; that is the policy improvement theorem in action.

### Example 2: value iteration and policy iteration with slippery moves

A 3 by 4 world (after Russell and Norvig) has a goal G worth $+1$, a pit X worth $-1$, a wall, a step cost of $-0.04$ and $\gamma = 0.95$.
Moves go as intended with probability 0.8 and slip to each side with probability 0.1.

```text
S . . .        v < v <
. # . X   ->   v # v X
. . . G        > > > G
```

- Value iteration needs 36 sweeps to converge to $10^{-10}$; policy iteration evaluates 4 policies, the fourth only confirming that no action is strictly better; both give the same values and policy.
  Policy improvement keeps the current action on ties, because which of two equal values `argmax` picks depends on rounding and can make the loop switch needlessly.
- $V(\text{start})$ is about 0.501.
- The cell above the pit points **left**, away from it, and the cell next to the start also points left (action value about 0.421) rather than right (about 0.407): going right leads into the column next to the pit, where a slip costs $-1$.
  The optimal policy takes a longer route to stay out of slipping range, something no shortest-path rule would do.
- The cell left of the pit must go down past it (value about 0.604) because the wall blocks the other side; a slip right ends the episode at $-1$ with probability 0.1.

### Example 3: Q-learning versus SARSA on the cliff

A 4 by 12 grid has a cliff along the bottom edge between start and goal; stepping into it costs $-100$ and sends the agent back to start; every other move costs $-1$ (Sutton and Barto, example 6.6).
Both methods use $\alpha = 0.5$, $\varepsilon = 0.1$ and 500 episodes, averaged over 10 seeds.

| Method | Return per episode, last 100 episodes | Share of episodes with a fall | Greedy path after training |
| :--- | :--- | :--- | :--- |
| Q-learning | -49.5 | 0.25 | 13 steps along the cliff edge, in all 10 runs |
| SARSA | **-26.2** | 0.05 | 17 or 19 steps away from the edge in 8 runs |

- Q-learning learns the optimal 13-step path, but while still exploring it walks right next to the cliff and falls in a quarter of episodes.
- SARSA learns the value of its own $\varepsilon$-greedy behavior, so it routes away from the edge and loses only about half as much per episode during training.
- In 2 SARSA runs the greedy policy still loops in rarely visited upper cells after 500 episodes with a constant step size: tabular estimates in states the agent seldom visits stay unreliable.
- Lesson for production: an off-policy learner's target policy can be optimal while its behavior during learning is costly; if exploration happens on real users, the on-policy view is the one you pay for.

### Example 4: REINFORCE with and without a baseline

A softmax policy chooses among three arms with mean rewards 1.0, 1.5 and 2.0 (unit-variance noise), with step size 0.05 for 2,000 steps, averaged over 20 seeds.

- Without a baseline the final probability of the best arm is about 0.987; with a running-mean baseline it is about 0.989.
- The standard deviation of the best arm's gradient component over the first 200 steps falls from about 0.865 to about 0.523, a cut of about 40 percent.
- Rewards here are mostly positive, so without a baseline every sampled action is pushed up, the better ones just more; subtracting the average reward makes below-average actions get pushed down, which is the signal that matters.

## Pitfalls

- **Using RL when a bandit or a classifier suffices.**
  If actions do not change future states, full RL adds variance and evaluation pain for nothing.
- **Reward hacking.**
  The agent optimizes the reward you wrote, not the one you meant; clicks invite clickbait and a game score invites exploits.
  Add guardrail metrics and inspect behavior, not only return.
- **Evaluating a new policy on logged data naively.**
  Logs reflect the old policy's choices; use off-policy estimators (importance sampling, doubly robust) and check weight variance.
- **Trusting the simulator.**
  A policy that exploits a simulator's errors fails in reality; validate with a small online test.
- **Ignoring the state definition.**
  If the state omits something that drives the future (inventory, time, user fatigue), the problem is not Markov and value estimates are biased.
- **Reporting a single seed.**
  Deep RL results vary wildly across seeds (Henderson et al. 2018); report several seeds with confidence intervals.
- **Not decaying exploration or step size.**
  Constant $\varepsilon$ and $\alpha$ keep estimates noisy in rarely visited states, as Example 3 shows.

## Flashcards

#flashcards/ds/app

What distinguishes full RL from a contextual bandit?
?
In RL the agent's actions change the future states it will face, so rewards are delayed and credit must be assigned over time; in a bandit each decision is independent.

Write the Bellman optimality equation for $V^*$.
?
$V^*(s) = \max_a [R(s,a) + \gamma \sum_{s'} P(s' \mid s,a) V^*(s')]$.

Policy iteration versus value iteration?
?
Policy iteration alternates exact evaluation (a linear solve) and greedy improvement, converging in few iterations; value iteration applies the Bellman optimality update repeatedly, with many cheap sweeps.

Why is Q-learning called off-policy?
?
Its target uses $\max_{a'} Q(s', a')$, the greedy action, so it learns the optimal policy's values regardless of the exploring policy that generated the data.

Why does SARSA take the safe path on the cliff problem?
?
It learns the value of its own $\varepsilon$-greedy behavior, under which walking along the edge sometimes falls, so the edge path looks worse to it.

Write the REINFORCE gradient estimator with a baseline.
?
$\nabla_\theta J = \mathbb E[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)(G_t - b(s_t))]$, with $b$ independent of the action.

Why does a baseline not bias the policy gradient?
?
$\mathbb E_{a \sim \pi}[\nabla \log \pi(a \mid s)\, b(s)] = b(s) \nabla \sum_a \pi(a \mid s) = b(s)\nabla 1 = 0$.

What is offline RL, and what makes it hard?
?
Learning a policy only from logged data with no new exploration; the learned policy can prefer actions the logs rarely contain, where value estimates are unreliable.

What is the role of RL in RLHF?
?
A reward model trained on human preference comparisons scores outputs, and the language model is fine-tuned with a policy-gradient method such as PPO to maximize that reward while staying close to the original model.

## Connections

- Before this: [The Machine Learning Problem Setup](../08-Machine-Learning-Foundations/01-The-Machine-Learning-Problem-Setup.md) and [Multi-Armed Bandits](../07-Experimentation-and-Causal-Inference/07-Multi-Armed-Bandits.md), the one-state special case.
- Related: [Search Ranking and Learning to Rank](02-Search-Ranking-and-Learning-to-Rank.md) for inverse-propensity off-policy evaluation, [Recommender Systems](01-Recommender-Systems.md) for feedback loops, and [Heterogeneous Treatment Effects and Uplift](../07-Experimentation-and-Causal-Inference/12-Heterogeneous-Treatment-Effects-and-Uplift-Modeling.md) for one-shot targeting policies.
- Deep RL building blocks: [Neural Network Fundamentals](../11-Deep-Learning/01-Neural-Network-Fundamentals-and-Backpropagation.md) and [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md).
- In The-Quant-Prep: [RL for trading and execution](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/08-Reinforcement-Learning-for-Trading.md) for the Bellman contraction, double Q-learning and policy-gradient derivations, and [Markov chains](https://github.com/shreejitverma/The-Quant-Prep/blob/main/01-Probability/10-Markov-Chains.md).
- In The-Distinguished-Engineer: [post-training and RLHF](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_05_Post_Training.md).
- Labs: [Machine Learning With Python](../90-Archive/08-Machine-Learning/Machine-Learning-With-Python), which has a reinforcement learning lesson and project notebook.

## Further reading

- Sutton and Barto, [*Reinforcement Learning: An Introduction*, 2nd edition](http://incompleteideas.net/book/the-book-2nd.html) (MIT Press 2018): chapters 3 to 6 for this note, 13 for policy gradients; free online.
- Russell and Norvig, *Artificial Intelligence: A Modern Approach*, 4th edition, chapter 17: MDPs with the classic slippery grid world.
- Watkins and Dayan, "Q-learning", *Machine Learning* 8 (1992).
- Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning", *Machine Learning* 8 (1992): REINFORCE.
- Mnih et al., "Human-level control through deep reinforcement learning", *Nature* 518 (2015): DQN.
- Schulman, Wolski, Dhariwal, Radford and Klimov, "Proximal policy optimization algorithms", arXiv (2017).
- Levine, Kumar, Tucker and Fu, "Offline reinforcement learning: tutorial, review, and perspectives on open problems", arXiv (2020).
- Henderson et al., "Deep reinforcement learning that matters", AAAI (2018): seeds, variance and reproducibility.
- Ouyang et al., "Training language models to follow instructions with human feedback", NeurIPS (2022): RLHF at scale.
- [OpenAI Spinning Up](https://spinningup.openai.com/en/latest/): a practical introduction to deep RL algorithms.
