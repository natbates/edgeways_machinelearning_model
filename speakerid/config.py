# Audio / Window Settings

SAMPLE_RATE = 16000 # Use 16000 samples (1 second) for real-time inference.
WINDOW_DURATION_SECONDS = 2.0
WINDOW_LENGTH = 32000  # two-second waveform length at 16 kHz

FRAME_LENGTH = 512  # kept small so we still get multiple STFT frames
FRAME_STEP = 160
FFT_LENGTH = 1024  # power-of-two FFT length for RFFT2D compliance
NUM_MFCC = 40  # MFCC count used for model input
MFCC_TIME_STEPS = 200  # time-step count for 2-second MFCC features
EMBEDDING_DIM = 128  # feature dimension for speaker embeddings

# Output locations

OUTPUT_DIR = "output"
OUTPUT_IMAGES_DIR = "output/images"
OUTPUT_MODELS_DIR = "output/models"
OUTPUT_RESULTS_DIR = "output/results"
OUTPUT_CORPUS_DIR = "output/corpus"

# Labels / Special semantics

UNKNOWN_LABEL = "UNKNOWN"  # Used for silence / white-noise / out-of-vocabulary audio
SILENCE_LABEL = -1  # App-level external representation for unknown/silence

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

DATA_ROOT = "extracted_data/LibriSpeech"
SPEAKERS_META = "SPEAKERS.TXT"


# Dataset split / sampling

MIN_SAMPLES_PER_SPEAKER = 2
TEST_SIZE = 0.2
RANDOM_STATE = 42

TARGET_SPEAKERS_CLEAN_100 = 300
TARGET_SPEAKERS_CLEAN_360 = 250
TARGET_SPEAKERS_OTHER_500 = 150

# This should be >= TARGET_SPEAKERS_CLEAN_100 + TARGET_SPEAKERS_CLEAN_360 + TARGET_SPEAKERS_OTHER_500
NUM_PROFILE_SPEAKERS = 55
SEGMENTS_PER_PROFILE = 80


# Training parameters

BATCH_SIZE = 64
TRIPLET_BATCH_CLASSES = 16
TRIPLET_SAMPLES_PER_CLASS = 4
EPOCHS = 14

DEBUG_MODE = False
DEBUG_EPOCHS = 3
DEBUG_STEPS_PER_EPOCH = 5
DEBUG_VALIDATION_STEPS = 5

HYPERPARAM_TUNING = True
HYPERPARAM_TUNING_TRIALS = 4
HYPERPARAM_TUNING_EPOCHS = 4

AUGMENT_REVERB_PROB = 0.20
AUGMENT_SPEC_MASK_PROB = 0.60
AUGMENT_BACKGROUND_NOISE_PROB = 0.35
AUGMENT_MAX_SPEED_DELTA = 0.08
AUGMENT_MAX_PITCH_STEPS = 1

# Open-set / thresholding

OPEN_SET_MODE = True
COSINE_MIN_CONFIDENCE = 0.7  # initial threshold, auto-calibrated from EER can override later
COSINE_MARGIN = 0.03  # minimum gap between best and second-best speaker scores
TRIPLET_MARGIN = 0.30  # cosine-margin for verification-style triplet loss
ARC_FACE_SCALE = 30.0
ARC_FACE_MARGIN = 0.2
ARC_FACE_LABEL_SMOOTHING = 0.08


# Runtime / demo settings

CLEAN_OUTPUT = True
NUM_DEMO_SEGMENTS = 60
UNKNOWN_TRAIN_SAMPLES = 800  # more unknowns for noise/out-of-vocabulary robustness

# Visualization / reporting

CONFUSION_MATRIX_MAX_SPEAKERS = 20

# Use COSINE_MIN_CONFIDENCE for all open-set and conversation thresholding.
# (remove CONVERSATION_COSINE_THRESHOLD to avoid duplicate thresholds.)

# TSNE cluster constants used for profile visualization.
TSNE_PERPLEXITY = 18
TSNE_ITERATIONS = 250  # sklearn TSNE requires n_iter >= 250
TSNE_PROFILE_SPEAKERS = 3
TSNE_PROFILE_SEGMENTS = 20

