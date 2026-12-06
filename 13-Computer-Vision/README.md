---
type: moc
status: solid
sources: []
---

# Computer Vision

This section teaches how to turn images into labels, boxes, masks and embeddings: the array representation and classical processing, CNN classifiers with transfer learning, detection, segmentation, and vision transformers with image-text models.
Images arrive in data-science work as product photos, documents, scans, satellite tiles and inspection cameras, and the hard parts are usually the data pipeline, the splits and the evaluation rather than the architecture.
Every note pairs a model idea with the metric that judges it (accuracy and error analysis, IoU and AP, Dice and panoptic quality, zero-shot and linear-probe accuracy).

## How to study this section

Read 01 first: most vision bugs are array bugs (channel order, dtype, layout, normalization).
Then read 03 for the standard supervised workflow; 02 can be skimmed on a first pass unless you work with controlled imaging such as documents, microscopy or inspection.
Read 04 and 05 when your task needs locations or masks, and 06 when you want pretrained embeddings, zero-shot labels or a vision-language model.
CNN mechanics live in [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md) and transformer mechanics in [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md); read them alongside 03 and 06.

```mermaid
flowchart TD
    A[01 Digital Images and OpenCV Fundamentals] --> B[02 Classical Image Processing]
    A --> C[03 Image Classification with CNNs]
    B --> E[05 Image Segmentation]
    C --> D[04 Object Detection]
    C --> E
    D --> E
    C --> F[06 Vision Transformers and Multimodal Models]
```

## Notes

<!-- vault:moc:start -->
| # | Note | Type | Level | Status | Hours | Prerequisites |
| :-- | :-- | :-- | :-- | :-- | --: | :-- |
| 01 | [Digital Images and OpenCV Fundamentals](01-Digital-Images-and-OpenCV-Fundamentals.md) | concept | foundation | solid | 2 | [NumPy Arrays, Broadcasting and Vectorization](../03-Python-Data-Stack/02-NumPy-Arrays-Broadcasting-and-Vectorization.md) |
| 02 | [Classical Image Processing](02-Classical-Image-Processing.md) | concept | core | solid | 3 | [Digital Images and OpenCV Fundamentals](01-Digital-Images-and-OpenCV-Fundamentals.md) |
| 03 | [Image Classification with CNNs](03-Image-Classification-with-CNNs.md) | concept | core | solid | 4 | [Convolutional Neural Networks](../11-Deep-Learning/05-Convolutional-Neural-Networks.md), [PyTorch Fundamentals](../11-Deep-Learning/04-PyTorch-Fundamentals.md), [Digital Images and OpenCV Fundamentals](01-Digital-Images-and-OpenCV-Fundamentals.md) |
| 04 | [Object Detection](04-Object-Detection.md) | concept | advanced | solid | 4 | [Image Classification with CNNs](03-Image-Classification-with-CNNs.md), [Classification Metrics](../08-Machine-Learning-Foundations/08-Classification-Metrics.md) |
| 05 | [Image Segmentation](05-Image-Segmentation.md) | concept | advanced | solid | 4 | [Image Classification with CNNs](03-Image-Classification-with-CNNs.md), [Object Detection](04-Object-Detection.md), [Classical Image Processing](02-Classical-Image-Processing.md) |
| 06 | [Vision Transformers and Multimodal Models](06-Vision-Transformers-and-Multimodal-Models.md) | concept | advanced | solid | 4 | [Attention and Transformers](../11-Deep-Learning/07-Attention-and-Transformers.md), [Image Classification with CNNs](03-Image-Classification-with-CNNs.md), [Sentence Embeddings and Semantic Search](../12-Natural-Language-Processing/07-Sentence-Embeddings-and-Semantic-Search.md) |

6 notes, about 21 hours of focused study.
<!-- vault:moc:end -->

## Covered in other vaults

- [TDE Volume 02 Chapter 07 Multimodality](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_02_Working_With_LLMs/Chapter_07_Multimodality.md): how images become tokens in vision-language models, image token costs and document understanding.
- [TDE Volume 01 Chapter 02 The Transformer From Scratch](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/13-Agentic-AI/Agentic_AI_Zero_to_Godhood/Volume_01_LLM_Foundations/Chapter_02_The_Transformer_From_Scratch.md): the transformer architecture that vision transformers reuse.
- [TDE Cloud AI Engineering](https://github.com/shreejitverma/The-Distinguished-Engineer/blob/main/17-Cloud-AI-Engineering/README.md): GPU infrastructure, distributed training and model serving for vision models at scale.

## Labs

- [OpenCV basics](../90-Archive/13-Computer-Vision/opencv/Basics): reading images, drawing, transformations, contours and thresholds.
- [OpenCV advanced](../90-Archive/13-Computer-Vision/opencv/Advanced): color spaces, blurring, gradients, histograms, masking, bitwise operations and resizing.
- [OpenCV faces](../90-Archive/13-Computer-Vision/opencv/Faces): Haar-cascade face detection and a simple face recognizer.
- [OpenCV capstone](../90-Archive/13-Computer-Vision/opencv/Capstone): a Simpsons character classifier end to end.
- [CIFAR-10 CNN](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/16_cnn_cifar10_small_image_classification), [data augmentation](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/17_data_augmentation) and [transfer learning](../90-Archive/11-Deep-Learning/Deep-Learning-Codebasics/18_transfer_learning): the Keras versions of the classification workflow.
