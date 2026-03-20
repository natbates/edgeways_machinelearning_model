SAMPLE_RATE = 16000
WINDOW_DURATION_SECONDS = 0.5  # Use 0.5-second windows for faster, lower-latency inference
WINDOW_LENGTH = int(SAMPLE_RATE * WINDOW_DURATION_SECONDS)  # 0.5 seconds -> 8000 samples

# Input feature extraction
FRAME_LENGTH = 512
FRAME_STEP = 256
NUM_MFCC = 64

# Output locations
OUTPUT_DIR = "output"  # All model artifacts and reports are written here
OUTPUT_IMAGES_DIR = "output/images"
OUTPUT_MODELS_DIR = "output/models"

# Special labels
UNKNOWN_LABEL = "UNKNOWN"  # Used for silence / white-noise / out-of-vocabulary audio

DATA_ROOT = "extracted_data/LibriSpeech"
SPEAKERS_META = "SPEAKERS.TXT"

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

MIN_SAMPLES_PER_SPEAKER = 2
TEST_SIZE = 0.2
RANDOM_STATE = 42

BATCH_SIZE = 32
EPOCHS = 20  # increased for better convergence on LibriSpeech speaker ID

NUM_PROFILE_SPEAKERS = 100  # more speakers for real-world accuracy (if available)
SEGMENTS_PER_PROFILE = 25  # richer per-speaker profile
NUM_DEMO_SEGMENTS = 60

COSINE_MIN_CONFIDENCE = 0.7
COSINE_UNKNOWN_LABEL = "UNKNOWN"

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/train-clean-100.tar.gz"
LIBRISPEECH_ARCHIVE = "train-clean-100.tar.gz"

