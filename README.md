# Exploring Audio-Visual Multimodal Contrastive Systems

**Advanced Artificial Intelligence, 3rd year, Artificial Intelligence Degree: Group 6**

This repository contains the code for a CLIP-style multimodal contrastive system that learns a shared embedding space between **audio** and **images**, instead of the usual image-text pair. The end goal is to feed an audio clip to the model and retrieve images that match the scene it describes.

Beyond the practical goal, the project studies how the properties of the resulting embedding space change with different architectures and hyperparameters (LoRA rank, frozen layers, contrastive loss weight, embedding size, backbone).

## Overview

- **Dataset:** [VGGSound](https://www.robots.ox.ac.uk/~vgg/data/vggsound/) (Oxford VGG): about 200k YouTube clips, 309 sound classes, with the sound source visible in the video.
- **Inputs:** 5 frames per clip (equally spaced over the central 5 seconds) and the MFCC spectrogram of the audio.
- **Architecture:** one encoder per modality, projecting to a shared space, each with its own classification head.
- **Loss:** cross-entropy classification for each modality + InfoNCE contrastive alignment between audio and image embeddings.
- **Encoders tested:**
  - A custom residual CNN ("Base"), usable for both audio and images.
  - Pre-trained ResNet18 and ResNet50 for images, fine-tuned with **LoRA** (adapted to convolutional kernels) or with partially frozen layers.
- **Inference:** retrieval of the most similar images for an input audio, using cosine similarity.

> The variational decoder (image generation) was designed but is not part of the final project. The system performs retrieval, not generation.

## Repository structure

```
.
├── Models/
├── data_processing/
└── Inference_and_evaluation/
    └── visualizations/
```

### `Models/`
One notebook per trained model. Each notebook contains the class definitions of the model, the data preparation setup and the training loop. Run names encode the configuration (see [Naming convention](#run-naming-convention)).

### `data_processing/`
Notebook describing how the dataset is processed: clip extraction and zero-padding to a fixed length, frame extraction, and MFCC computation for the audio.

### `Inference_and_evaluation/`
Code to evaluate and analyse the trained models:

- `Audio_Class_Correlation_Evaluation_FINAL.ipynb`: **main evaluation notebook.** Retrieves images from audio queries and scores them with the CLIP class-similarity matrix.
- `Embed_15k_final.py`: embeds the fixed image pool (50 images per class, 15,450 in total) used for retrieval.
- `CLIP_Class_Relationship_Matrix_FINAL.ipynb`: builds the 309x309 class similarity matrix from CLIP's visual encoder (per-class prototypes, cosine similarity, normalised to [0, 1]).
- `Audio_Image_Retrieval_Single_Model_Correlation.ipynb`: retrieval analysis for a single model.
- `compute_embedding_metrics.py`: representation metrics (modality gap, intra/inter-class distance, separation ratio, cross-modal cosine, nearest-neighbour purity).
- `centroid_analysis.py`: class centroids, vector analogies and interpolations.
- `run_experiments.py`: runs the experiments across models.
- `plot_decision_boundary.py` / `plot_decision_boundary_3d.py`: decision-boundary plots in the PCA-reduced space.

#### `Inference_and_evaluation/visualizations/`
Output of the further analysis: interactive HTML files for the 3D PCA decision boundaries and the centroid analogies/interpolations, per class pair and per model.

## Evaluation method

Since there are 309 classes and many are very similar (e.g. different birds, different human vocalisations), counting only exact class matches in the top-k would be too strict. Instead, each retrieval is scored with the **CLIP class similarity matrix**: the score is the average visual similarity between the query audio's class and the classes of the retrieved images (1 = all retrieved classes are visually equivalent to the query class, 0 = unrelated).

## Run naming convention

| Token | Meaning |
|---|---|
| `ResNet18` / `ResNet50` | Backbone of the image encoder |
| `LoRA` | Low-Rank Adaptation applied to the convolutional layers |
| `r4`, `r8`, `r16` | LoRA rank |
| `xFrozen` | The first *x* layers of the encoder are frozen |
| `x2InfoNCE` | InfoNCE loss weighted by 2 instead of 1 |
| `512dim` | 512-dimensional embeddings instead of the default 256 |
| `Base` | Our custom encoder |

Image and audio encoders are separated by an underscore (e.g. `Base_Base`). The audio encoder is always the Base architecture, since no pre-trained audio encoder matching our preprocessing was available.

## Main findings

- The symmetric `Base_Base` model obtained the best retrieval score with the CLIP-matrix metric.
- Semantically close classes end up close in the embedding space (e.g. *playing bass guitar* / *playing electric guitar*).
- A **modality gap** is present in all models, and it did not shrink when doubling the InfoNCE weight.
- Audio embeddings show some vector-arithmetic consistency (e.g. male to female); image embeddings much less so.
- Doubling the InfoNCE weight increased both the cosine similarity and the CLIP class relation of retrieved images in the example studied.

## Important notes

- **Paths and imports may need adjusting.** The files were reorganised into these folders for the repository, so save/load paths and imports inside the notebooks and scripts may fail until you configure them for your own setup (dataset location, checkpoints, embeddings output, etc.).
- The dataset and the trained weights are **not** included in this repository.
- The project report is not included.

## Authors

Hector Garcia Sorbera, Alejandro Suárez Gómez, Biel Valios Visa
