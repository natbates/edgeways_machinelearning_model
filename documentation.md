# Speaker Identification Project Documentation

## Overview

This repository contains a speaker identification pipeline built using LibriSpeech audio data, MFCC feature extraction, and a small neural embedding model.
The goal is not just to classify a fixed set of speakers, but to learn a speaker representation that works in an open-set setting: the model should recognize known voices while also flagging unknown or out-of-scope audio.

## What this project does

- Downloads and prepares LibriSpeech audio files.
- Extracts fixed-length audio segments and converts them into MFCC feature frames.
- Trains a speaker embedding model that maps speech segments into a 128-dimensional vector space.
- Uses cosine similarity to compare new audio against stored speaker profiles.
- Evaluates the system with both closed-set and open-set measures.
- Saves model artifacts, training history, and visual reports under `output/`.

## How the pipeline works

1. `speakeridentification.py` is the main script and workflow controller.
   - It collects file paths and metadata from the LibriSpeech dataset.
   - It builds a speaker-wise train/test split so data from the same speaker is separated.
   - It prepares training and validation datasets based on 2-second audio windows.

2. Audio preprocessing converts raw waveform segments into MFCC matrices.
   - Each 2-second segment is converted to 40 MFCC coefficients.
   - The resulting feature tensor has a fixed shape so it can be fed to the model.
   - This conversion happens in `speakerid/mfcc_extraction.py`.

3. `speakerid/model.py` defines the speaker embedding network.
   - The model processes MFCC input with a series of convolutional blocks.
   - It pools temporal information and produces a fixed-size 128-D embedding.
   - The model can also optionally include a classification head for speaker labels.

4. `speakerid/training.py` builds `tf.data` datasets and trains the model.
   - Training uses batch-hard triplet-style loss to separate speaker embeddings.
   - The validation path is deterministic and does not apply random crop augmentation.
   - Extra augmentation like noise, pitch change, and reverberation is used on training data.

5. `speakerid/profiles.py` builds speaker profiles from multiple segments.
   - It averages several segment embeddings per speaker into a profile vector.
   - This profile is used as the reference for speaker matching.

6. `speakerid/demo.py` runs evaluation and reporting.
   - It tests the model on stitched audio sequences.
   - It computes open-set metrics such as unknown recall and ROC/AUC.
   - It produces graphs for score distributions, confusion, and demo accuracy.

## Main files and purpose

### `speakeridentification.py`

- Controls the full pipeline from data setup to model save.
- Sets run parameters and output directories.
- Trains the model and optionally exports it to TFLite.
- Runs the open-set evaluation demo.

### `speakerid/config.py`

- Centralized settings for audio, model, dataset, and output paths.
- Defines window length, MFCC dimensions, batch sizes, and dataset names.
- Makes it easy to change the behavior of the entire pipeline.

### `speakerid/data.py`

- Reads LibriSpeech metadata and builds a file list.
- Filters speakers with enough segments for training and testing.
- Splits data by speaker so evaluation remains realistic.

### `speakerid/mfcc_extraction.py`

- Converts waveform audio into MFCC feature tensors.
- Handles padding/trimming to fixed 2-second windows.
- Builds mel filterbanks and computes discrete cosine transform values.

### `speakerid/model.py`

- Defines the speaker embedding network architecture.
- Includes a cosine projection layer for angular margin training.
- Provides the embedding output used in matching and profile generation.

### `speakerid/training.py`

- Builds training and validation `tf.data.Dataset` pipelines.
- Applies augmentations to training audio for better robustness.
- Trains the model with triplet-style or classification loss.
- Saves training history and optionally generates additional plots.

### `speakerid/profiles.py`

- Builds speaker voice profiles from segment embeddings.
- Cleans and averages embeddings to form stable speaker references.
- Generates visualizations such as t-SNE plots for inspection.

### `speakerid/demo.py`

- Runs evaluation on new or stitched audio sequences.
- Measures classification performance and open-set detection.
- Writes visual reports for demo behavior and model scores.

## Output files

The project saves useful artifacts under `output/`:

- `output/images/` contains summary plots and evaluation images.
- `output/models/` contains saved Keras and TFLite model files.
- `output/results/` contains JSON reports, training history, and metrics.
- `output/corpus/` contains dataset summaries and speaker stats.

Common image outputs include:

- `training_val_loss.png`
- `training_val_accuracy.png`
- `embedding_loss.png`
- `demo_results.png`
- `demo_score_histogram.png`
- `open_set_roc_curve.png`
- `embedding_tsne.png`
- `architecture_layers.png`

## Why this setup?

This project is designed to show how speaker recognition can be built as an embedding problem rather than a simple classifier.
A speaker embedding model learns a compact vector for each voice, which makes it easier to compare new audio against existing speaker profiles and to detect unknown voices.

## Running the project

1. Install dependencies from `requirements.txt`.
2. Prepare LibriSpeech data using the download/extraction utilities.
3. Run `speakeridentification.py` to train the model and generate reports.
4. Check `output/` for saved models, metrics, and plots.

## Notes

- The model is mainly evaluated using open-set metrics and demo behavior, not just standard validation accuracy.
- The project uses 2-second audio windows at 16 kHz for feature extraction.
- The pipeline is written to support speaker profiles and cosine similarity matching.
