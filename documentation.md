# Speaker Identification Project Documentation

## Overview

This repository builds a speaker identification pipeline using LibriSpeech audio, MFCC features, and a TDNN-style embedding model.
The project trains an embedding model that learns speaker representations and evaluates it with an open-set demo.

## Key files and purpose

### `speakeridentification.py`

- Main entrypoint for the pipeline.
- Loads LibriSpeech metadata and audio files.
- Builds train/test splits by speaker.
- Creates tf.data datasets and trains the model.
- Saves training history and report images.
- Runs open-set evaluation and demo prediction experiments.
- Exports the final Keras and TFLite models.

### `speakerid/config.py`

- Central configuration for audio settings, dataset selection, training parameters, and output paths.
- Controls how much training data is used and how many epochs are run.

### `speakerid/data.py`

- Scans LibriSpeech files and assembles a master dataframe.
- Filters speakers with enough samples.
- Performs per-speaker train/test split.
- Injects unknown/noise examples into training only.

### `speakerid/model.py`

- Defines the TDNN-style speaker embedding model.
- Uses 1D convolutions over MFCC frames and a final embedding vector.
- Adds an optional classification head for joint learning.

### `speakerid/training.py`

- Creates tf.data pipelines for MFCC training and validation.
- Trains the model using triplet-style embedding loss with an optional classification head.
- Stores training history and returns a history object.

### `speakerid/demo.py`

- Runs a stitched-demo that predicts speaker labels segment-by-segment.
- Computes demo accuracy and open-set metrics.
- Generates report images for demo accuracy and score distributions.

### `app.py`

- User-facing application shell.
- Not the main training script.

## Generated report images

The pipeline saves report images to `output/images` such as:

- `training_val_loss.png`
- `classification_loss.png`
- `embedding_loss.png`
- `training_val_accuracy.png`
- `demo_results.png`
- `demo_score_histogram.png`
- `demo_segment_scores.png`
- `architecture_layers.png`
- `embedding_tsne.png`
- `open_set_roc_curve.png`
- `subset_noise_comparison.png`

## How it works

1. `speakeridentification.py` loads LibriSpeech and builds a dataset.
2. `speakerid/training.py` creates MFCC-based tf.data datasets and trains the model.
3. The embedding model is saved and optionally exported to TFLite.
4. `speakerid/demo.py` evaluates the model on a stitched audio stream and produces demo accuracy images.
5. The output images can be used directly in the report.

## Notes

- The model is evaluated more effectively through demo accuracy and open-set ROC metrics than through standard validation accuracy.
- The architecture layer image is the main model diagram used for the report.
- The confusion matrix is not generated for large open-set speaker sets because it is not meaningful in that evaluation mode.
