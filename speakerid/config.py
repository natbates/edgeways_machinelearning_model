"""Configuration values for speaker identification.

This file defines sample rates, window sizes, MFCC settings,
and dataset/output paths used across the speakerid package.
"""

# Audio / window settings

SAMPLE_RATE = 16000  # waveform sample rate in Hz
WINDOW_DURATION_SECONDS = 2.0  # window length in seconds
WINDOW_LENGTH = 32000  # 2 seconds at 16 kHz

# MFCC / embedding settings
FRAME_LENGTH = 512 # window size for STFT in samples (32ms at 16 kHz)
FRAME_STEP = 160 # hop size for STFT in samples (10ms at 16 kHz)
FFT_LENGTH = 1024 # must be >= FRAME_LENGTH
NUM_MFCC = 40 # number of MFCC coefficients to extract
MFCC_TIME_STEPS = 200  # expected frame count for a 2-second window
EMBEDDING_DIM = 128 # dimension of the final speaker embedding vector

# Paths
OUTPUT_DIR = "output"
OUTPUT_IMAGES_DIR = "output/images"
OUTPUT_MODELS_DIR = "output/models"
OUTPUT_RESULTS_DIR = "output/results"
OUTPUT_CORPUS_DIR = "output/corpus"

DATA_ROOT = "extracted_data/LibriSpeech"
SPEAKERS_META = "SPEAKERS.TXT"

# Labels
UNKNOWN_LABEL = "UNKNOWN" 
SILENCE_LABEL = -1

# Dataset sources
LIBRISPEECH_SUBSETS = [
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
]
LIBRISPEECH_URLS = {
    "train-clean-100": "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
    "train-clean-360": "https://www.openslr.org/resources/12/train-clean-360.tar.gz",
    "train-other-500": "https://www.openslr.org/resources/12/train-other-500.tar.gz",
}

# Dataset split / sampling
MIN_SAMPLES_PER_SPEAKER = 2
TEST_SIZE = 0.2 # fraction of speakers to hold out for testing
RANDOM_STATE = 42 # for reproducibility of train/test splits and shuffling

TARGET_SPEAKERS_CLEAN_100 = 251 # number of speakers to target from the clean-100 subset
TARGET_SPEAKERS_CLEAN_360 = 250 # number of speakers to target from the clean-360 subset 
TARGET_SPEAKERS_OTHER_500 = 150 # number of speakers to target from the other-500 subset 

NUM_PROFILE_SPEAKERS = 65
SEGMENTS_PER_PROFILE = 96

# Training parameters
BATCH_SIZE = 64
BALANCED_BATCH_CLASSES = 16
BALANCED_SAMPLES_PER_CLASS = 4
EPOCHS = 20

DEBUG_MODE = False # used to for testing and debugging with fewer epochs
DEBUG_EPOCHS = 3
DEBUG_STEPS_PER_EPOCH = 5
DEBUG_VALIDATION_STEPS = 5

HYPERPARAM_TUNING = True
HYPERPARAM_TUNING_TRIALS = 6 # number of tuning trials to run (with different random seeds)
HYPERPARAM_TUNING_EPOCHS = 6 # epochs to train for each tuning trial (keep low for faster tuning)

# Augmentation
AUGMENT_REVERB_PROB = 0.25
AUGMENT_SPEC_MASK_PROB = 0.60
AUGMENT_BACKGROUND_NOISE_PROB = 0.40
AUGMENT_MAX_SPEED_DELTA = 0.08
AUGMENT_MAX_PITCH_STEPS = 1

# Open-set / thresholding
OPEN_SET_MODE = True
COSINE_MIN_CONFIDENCE = 0.7
COSINE_MARGIN = 0.03

# Runtime / demo settings
CLEAN_OUTPUT = True
NUM_DEMO_SEGMENTS = 60
UNKNOWN_TRAIN_SAMPLES = 800

# Visualization / plotting
CONFUSION_MATRIX_MAX_SPEAKERS = 20
TSNE_PERPLEXITY = 18
TSNE_ITERATIONS = 250
TSNE_PROFILE_SPEAKERS = 3
TSNE_PROFILE_SEGMENTS = 20

