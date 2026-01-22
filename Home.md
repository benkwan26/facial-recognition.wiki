# Siamese Neural Network for Image Similarity

## Overview

This project implements a Siamese neural network using TensorFlow and Keras to learn visual similarity between pairs of images. The system is designed to determine whether two images belong to the same class by learning a shared embedding space and comparing embeddings using a distance metric. This architecture is particularly well-suited for verification and one-shot learning tasks, where the goal is to compare inputs rather than perform traditional multi-class classification.

The implementation follows a full end-to-end pipeline, including data ingestion, preprocessing, model architecture definition, custom training logic, evaluation, checkpointing, and model persistence.

## Dataset Structure and Pair Construction

The dataset is organized into three directories:

* **Anchor**: Reference images
* **Positive**: Images belonging to the same class as the anchor
* **Negative**: Images belonging to a different class

Each anchor image is paired with:

* A positive image and assigned a label of `1`
* A negative image and assigned a label of `0`

These pairs are constructed using `tf.data.Dataset.zip`, producing a balanced dataset of matching and non-matching image pairs. The dataset is capped at 300 samples per category to maintain controlled training size.

## Data Preprocessing Pipeline

Image preprocessing is performed using TensorFlow’s I/O and image utilities:

1. JPEG decoding from disk
2. Resizing to a fixed resolution of **100 × 100**
3. Normalization to the `[0, 1]` range

A twin preprocessing function applies this pipeline independently to both images in each pair. The dataset is then cached, shuffled, batched, and prefetched to optimize GPU throughput and minimize I/O overhead.

The dataset is split into:

* **70% training**
* **30% testing**

## Embedding Network Architecture

The core of the Siamese network is a shared convolutional embedding model. This network transforms each input image into a fixed-length feature vector.

### Architecture Details

* Input: `(100, 100, 3)`
* Four convolutional blocks with ReLU activation
* Progressive increase in filter depth (64 → 256)
* Max pooling layers for spatial downsampling
* Flattening into a dense representation
* Final dense layer with **4096 units** and sigmoid activation

This high-dimensional embedding is intended to capture discriminative visual features while preserving enough capacity to separate similar and dissimilar images in feature space.

The embedding model is registered as Keras-serializable, enabling safe saving and loading of the full Siamese network.

## Distance Metric Layer

A custom Keras layer computes the **L1 (Manhattan) distance** between the two embedding vectors:

$$
D(x_1, x_2) = |f(x_1) - f(x_2)|
$$

This explicit distance modeling encourages the network to minimize embedding differences for positive pairs and maximize them for negative pairs. The layer is implemented as a subclass of `keras.layers.Layer` and registered for serialization.

## Siamese Network Architecture

The full Siamese model consists of:

1. Two image inputs
2. A shared embedding network (weight-tied)
3. An L1 distance layer
4. A single-neuron sigmoid classifier

The classifier outputs a probability representing whether the two input images match. The entire model is defined using the Keras Functional API to allow flexible multi-input handling.

## Training Procedure

### Loss and Optimization

* **Loss**: Binary Cross-Entropy
* **Optimizer**: Adam with learning rate `1e-4`

Instead of using `model.fit`, the project employs a **custom training loop** implemented with `tf.GradientTape`. This provides fine-grained control over forward passes, gradient computation, and optimization steps.

### Training Loop

* Executed for 50 epochs
* Periodic checkpointing every 10 epochs
* Training step compiled with `@tf.function` for graph execution and performance gains

Checkpoints store both the optimizer state and model weights, enabling training resumption.

## Evaluation Metrics

Model performance is evaluated using:

* **Precision**: Measures false positive control
* **Recall**: Measures true positive coverage

Predictions are generated on the test set, and metrics are accumulated across batches. This evaluation setup is particularly important for similarity tasks, where class imbalance and threshold sensitivity are common concerns. In the case of this project, the model was able to achieve 100% accuracy across precision and recall.