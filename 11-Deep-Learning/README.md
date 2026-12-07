---
type: moc
status: solid
sources: []
---

# Deep Learning

This section teaches neural networks from the single neuron to transformers and diffusion models, with every number reproduced by a small PyTorch or NumPy script that runs on a laptop CPU.
It is written for data scientists: the emphasis is on what each architecture assumes about the data, how to train it reliably, how to tell when it is broken, and when a simpler model is the better choice.
LLM internals at frontier scale and distributed training are owned by The-Distinguished-Engineer and linked rather than repeated.

## How to study this section

Read notes 01 to 04 in order: they are the foundation for everything else, and 04 is where you start writing real training loops.
Read 12 (debugging) right after 04 rather than at the end, and return to it whenever a model misbehaves.
Then take the architecture notes in the order 05, 06, 07: convolution, recurrence, attention.
Note 08 (transfer learning) is the most important note for day-to-day applied work and should not be skipped.
The generative notes 09, 10 and 11 can be skipped on a first pass unless you work on generation, representation learning or anomaly detection.

```mermaid
flowchart TD
    N01[01 Fundamentals and backprop] --> N02[02 Training neural networks]
    N02 --> N03[03 Regularization and normalization]
    N03 --> N04[04 PyTorch fundamentals]
    N04 --> N12[12 Debugging and practical DL]
    N04 --> N05[05 CNNs]
    N04 --> N06[06 RNN, LSTM, GRU]
    N06 --> N07[07 Attention and transformers]
    N05 --> N08[08 Transfer learning and fine-tuning]
    N07 --> N08
    N04 --> N09[09 Autoencoders and VAEs]
    N09 --> N10[10 GANs]
    N09 --> N11[11 Diffusion models]
    N10 --> N11
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Neural Network Fundamentals and Backpropagation](01-Neural-Network-Fundamentals-and-Backpropagation.md) | concept | core | solid | 4 | [Matrix Calculus and Gradients for ML](../02-Math-for-Data-Science/01-Matrix-Calculus-and-Gradients-for-ML.md), [Logistic Regression](../09-Supervised-Learning/02-Logistic-Regression.md) |
| 02 | [Training Neural Networks](02-Training-Neural-Networks.md) | concept | core | solid | 4 | [Neural Network Fundamentals and Backpropagation](01-Neural-Network-Fundamentals-and-Backpropagation.md), [Optimization for Machine Learning](../02-Math-for-Data-Science/04-Optimization-for-Machine-Learning.md) |
| 03 | [Regularization and Normalization in Deep Learning](03-Regularization-and-Normalization-in-Deep-Learning.md) | concept | core | solid | 3 | [Training Neural Networks](02-Training-Neural-Networks.md), [Bias, Variance, Overfitting and Regularization](../08-Machine-Learning-Foundations/02-Bias-Variance-Overfitting-and-Regularization.md) |
| 04 | [PyTorch Fundamentals](04-PyTorch-Fundamentals.md) | concept | core | solid | 4 | [Neural Network Fundamentals and Backpropagation](01-Neural-Network-Fundamentals-and-Backpropagation.md), [NumPy Arrays, Broadcasting and Vectorization](../03-Python-Data-Stack/02-NumPy-Arrays-Broadcasting-and-Vectorization.md) |
| 05 | [Convolutional Neural Networks](05-Convolutional-Neural-Networks.md) | concept | core | solid | 4 | [PyTorch Fundamentals](04-PyTorch-Fundamentals.md), [Regularization and Normalization in Deep Learning](03-Regularization-and-Normalization-in-Deep-Learning.md) |
| 06 | [Recurrent Networks, LSTM and GRU](06-Recurrent-Networks-LSTM-and-GRU.md) | concept | core | solid | 4 | [PyTorch Fundamentals](04-PyTorch-Fundamentals.md), [Training Neural Networks](02-Training-Neural-Networks.md) |
| 07 | [Attention and Transformers](07-Attention-and-Transformers.md) | concept | core | solid | 5 | [Recurrent Networks, LSTM and GRU](06-Recurrent-Networks-LSTM-and-GRU.md), [Regularization and Normalization in Deep Learning](03-Regularization-and-Normalization-in-Deep-Learning.md) |
| 08 | [Transfer Learning and Fine-Tuning](08-Transfer-Learning-and-Fine-Tuning.md) | concept | core | solid | 4 | [Convolutional Neural Networks](05-Convolutional-Neural-Networks.md), [Attention and Transformers](07-Attention-and-Transformers.md) |
| 09 | [Autoencoders and Variational Autoencoders](09-Autoencoders-and-Variational-Autoencoders.md) | concept | advanced | solid | 4 | [PyTorch Fundamentals](04-PyTorch-Fundamentals.md), [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md), [PCA in Practice](../10-Unsupervised-Learning/06-PCA-in-Practice.md) |
| 10 | [Generative Adversarial Networks](10-Generative-Adversarial-Networks.md) | concept | advanced | solid | 4 | [Autoencoders and Variational Autoencoders](09-Autoencoders-and-Variational-Autoencoders.md), [Information Theory for ML](../02-Math-for-Data-Science/02-Information-Theory-for-ML.md) |
| 11 | [Diffusion Models](11-Diffusion-Models.md) | concept | advanced | solid | 5 | [Autoencoders and Variational Autoencoders](09-Autoencoders-and-Variational-Autoencoders.md), [Generative Adversarial Networks](10-Generative-Adversarial-Networks.md) |
| 12 | [Debugging and Practical Deep Learning](12-Debugging-and-Practical-Deep-Learning.md) | concept | core | solid | 3 | [PyTorch Fundamentals](04-PyTorch-Fundamentals.md), [Training Neural Networks](02-Training-Neural-Networks.md) |

12 notes, about 48 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [The-Distinguished-Engineer: The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md) - LLM-scale transformer design: RoPE, RMSNorm, SwiGLU, GQA, mixture-of-experts.
- [The-Distinguished-Engineer: LLM Foundations](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/README.md) - from n-gram models to pretraining, post-training and inference mechanics.
- [The-Distinguished-Engineer: Continual Learning and Personalization](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_14_Frontier_and_Capstones/Chapter_05_Continual_Learning_and_Personalization.md) - LoRA serving economics and per-tenant fine-tuning.
- [The-Distinguished-Engineer: AI Infrastructure on Cloud](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_10_AI_Infrastructure_on_Cloud/README.md) - accelerators, distributed training parallelism, ZeRO and FSDP, data loaders at scale.
- [The-Distinguished-Engineer: LLM Serving and Inference Systems](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/Volume_11_LLM_Serving_and_Inference_Systems_on_Cloud/README.md) - KV caches, batching, quantization and serving cost.
- [The-Quant-Prep: Neural Networks and Sequence Models](https://github.com/shreejitverma/The-Quant-Prep/blob/main/10-Machine-Learning-for-Finance/05-Neural-Networks-and-Sequence-Models.md) - backprop by hand, LSTM gradient checks and deep learning on low signal-to-noise market data.
- [The-Quant-Prep: Calculus and Taylor Expansions](https://github.com/shreejitverma/The-Quant-Prep/blob/main/03-Linear-Algebra-and-Optimization/07-Calculus-and-Taylor-Expansions.md) - the calculus behind backpropagation.

## Labs

- [Deep-Learning-Codebasics](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics) - Keras and TensorFlow notebooks, one folder per topic: activations, loss, gradient descent, a network from scratch, dropout, CNNs on CIFAR-10, augmentation, transfer learning and word embeddings.
- [keras-tutorial](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/keras-tutorial) - a full Keras course: ANNs, ConvNets, famous architectures, autoencoders and embeddings, RNNs and LSTMs.
- [tensor-flow-exercises](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/tensor-flow-exercises) - the classic Udacity exercises: fully connected networks, regularization, convolutions, word2vec and LSTMs.
- [theano-tutorial](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/theano-tutorial) - historical Theano MLP, scan and RNN tutorials; useful for seeing autodiff made explicit.
- [deep-dream](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/deep-dream) - gradient ascent on the input of a trained CNN.
