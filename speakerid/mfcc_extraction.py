"""MFCC extraction utilities for fixed-length speech segments.

This module converts raw waveform windows into normalized MFCC
feature tensors used by the speaker embedding network.
"""

import numpy as np
from scipy.fftpack import dct
from .config import (
    FRAME_LENGTH,
    FRAME_STEP, 
    FFT_LENGTH, 
    NUM_MFCC, 
    MFCC_TIME_STEPS, 
    SAMPLE_RATE, 
    WINDOW_LENGTH
)


def _hz_to_mel(hz: np.float32) -> np.float32:
    return np.float32(2595.0) * np.float32(np.log10(1.0 + hz / 700.0))


def _mel_to_hz(mel: np.float32) -> np.float32:
    return np.float32(700.0) * (np.float32(10.0) ** (mel / np.float32(2595.0)) - np.float32(1.0))


def _mel_filterbank(
    num_mel_bins: int,
    num_spectrogram_bins: int,
    sample_rate: int,
    lower_edge_hz: float,
    upper_edge_hz: float,
) -> np.ndarray:
    # Use float32 consistently for the mel filterbank calculations
    lower_mel = _hz_to_mel(np.float32(lower_edge_hz))
    upper_mel = _hz_to_mel(np.float32(upper_edge_hz))

    # Build mel bin edges with explicit float32 arithmetic
    mel_edges = np.array([
        lower_mel + (upper_mel - lower_mel) * np.float32(i) / np.float32(num_mel_bins + 1)
        for i in range(num_mel_bins + 2)
    ], dtype=np.float32)

    hz_edges = np.array([_mel_to_hz(m) for m in mel_edges], dtype=np.float32)

    # Convert mel edge frequencies to FFT bin indices and clip them
    fft_bins = np.floor(
        (FFT_LENGTH + 1) * hz_edges / np.float32(sample_rate)
    ).astype(int)
    fft_bins = np.clip(fft_bins, 0, num_spectrogram_bins - 1)

    filterbank = np.zeros((num_mel_bins, num_spectrogram_bins), dtype=np.float32)
    for i in range(num_mel_bins):
        start  = int(fft_bins[i])
        center = int(fft_bins[i + 1])
        end    = int(fft_bins[i + 2])
        if start < center:
            filterbank[i, start:center] = (
                (np.arange(start, center) - start) / float(center - start)
            )
        if center < end:
            filterbank[i, center:end] = (
                (end - np.arange(center, end)) / float(end - center)
            )

    return filterbank


def extract_mfcc_from_waveform(
    waveform: np.ndarray,
    debug: bool = False,
    window_length: int = WINDOW_LENGTH,
    mfcc_time_steps: int = MFCC_TIME_STEPS,
) -> np.ndarray:
    """
    Extract MFCC features from a raw 1-D float32 waveform.

    Arithmetic is kept in float32 throughout. Set debug=True to print
    intermediate values for debugging.
    """
    if waveform.ndim != 1:
        raise ValueError("Input waveform must be 1D")

    # Step 1: cast and pad/truncate to exactly window_length samples
    waveform = waveform.astype(np.float32)
    if debug:
        print("[DEBUG] waveform[:10]", np.array_str(waveform[:10], precision=6, suppress_small=True))
    if waveform.size < window_length:
        waveform = np.pad(waveform, (0, window_length - waveform.size), mode="constant")
    else:
        waveform = waveform[:window_length]
    if debug:
        print("[DEBUG] padded waveform[:10]", np.array_str(waveform[:10], precision=6, suppress_small=True))

    # Step 2: apply pre-emphasis to the waveform
    pre_emphasis = np.float32(0.97)
    emphasized = np.empty_like(waveform)
    emphasized[0] = waveform[0]
    emphasized[1:] = waveform[1:] - pre_emphasis * waveform[:-1]
    if debug:
        print("[DEBUG] emphasized[:10]", np.array_str(emphasized[:10], precision=6, suppress_small=True))

    # Step 3: split the signal into overlapping frames
    num_frames = 1 + int(np.ceil((len(emphasized) - FRAME_LENGTH) / FRAME_STEP))
    pad_length = (num_frames - 1) * FRAME_STEP + FRAME_LENGTH
    if len(emphasized) < pad_length:
        emphasized = np.pad(
            emphasized, (0, pad_length - len(emphasized)), mode="constant"
        )
    indices = (np.arange(num_frames)[:, None] * FRAME_STEP) + np.arange(FRAME_LENGTH)
    frames = emphasized[indices].copy()  # (num_frames, FRAME_LENGTH), float32
    if debug:
        print("[DEBUG] frames[0][:10]", np.array_str(frames[0][:10], precision=6, suppress_small=True))

    # Step 4: apply a Hanning window to each frame
    n_arr = np.arange(FRAME_LENGTH, dtype=np.float64)
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n_arr / (FRAME_LENGTH - 1))).astype(np.float32)
    frames *= window  # in-place, stays float32
    if debug:
        print("[DEBUG] window[:10]", np.array_str(window[:10], precision=6, suppress_small=True))
        print("[DEBUG] windowed frames[0][:10]", np.array_str(frames[0][:10], precision=6, suppress_small=True))

    # Step 5: compute the FFT magnitude for each frame
    num_spectrogram_bins = FFT_LENGTH // 2 + 1
    padded = np.zeros((num_frames, FFT_LENGTH), dtype=np.float32)
    padded[:, :FRAME_LENGTH] = frames
    stft = np.fft.rfft(padded, n=FFT_LENGTH)
    magnitude = np.abs(stft).astype(np.float32)  # (num_frames, num_spectrogram_bins)
    if debug:
        print("[DEBUG] magnitude[0][:10]", np.array_str(magnitude[0][:10], precision=6, suppress_small=True))

    # Step 6: convert the spectrum to a mel spectrogram
    mel_matrix = _mel_filterbank(
        NUM_MFCC, num_spectrogram_bins, SAMPLE_RATE, 0.0, float(SAMPLE_RATE) / 2.0
    )
    mel_spectrogram = np.dot(magnitude, mel_matrix.T).astype(np.float32)
    if debug:
        print("[DEBUG] mel_spectrogram[0][:10]", np.array_str(mel_spectrogram[0][:10], precision=6, suppress_small=True))

    # Step 7: take the log of the mel spectrogram
    log_mel = np.log(mel_spectrogram + np.float32(1e-6)).astype(np.float32)
    if debug:
        print("[DEBUG] log_mel[0][:10]", np.array_str(log_mel[0][:10], precision=6, suppress_small=True))

    # Step 8: compute the DCT-II to get MFCC coefficients
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, :NUM_MFCC].astype(np.float32)
    if debug:
        print("[DEBUG] mfccs[0][:10]", np.array_str(mfccs[0][:10], precision=6, suppress_small=True))

    # Step 9: pad or trim the MFCC sequence to the configured time steps
    if mfccs.shape[0] < mfcc_time_steps:
        mfccs = np.pad(
            mfccs, ((0, mfcc_time_steps - mfccs.shape[0]), (0, 0)), mode="constant"
        )
    else:
        mfccs = mfccs[:mfcc_time_steps]

    return mfccs.astype(np.float32)