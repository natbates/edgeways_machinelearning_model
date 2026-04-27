"""Build speaker voice profiles and visualization outputs.

This module generates speaker profile embeddings from audio segments,
cleans profile vectors, and creates t-SNE plots for inspection.
"""

import os
from typing import Dict, Optional
import matplotlib.pyplot as plt
import numpy as np
import librosa
from sklearn.manifold import TSNE
from .demo import is_voice
from .mfcc_extraction import extract_mfcc_from_waveform
from .model import extract_model_embedding, get_embedding_model
from .config import (
    OUTPUT_IMAGES_DIR,
    SAMPLE_RATE,
    SEGMENTS_PER_PROFILE,
    NUM_PROFILE_SPEAKERS,
    TSNE_ITERATIONS,
    TSNE_PERPLEXITY,
    TSNE_PROFILE_SEGMENTS,
    TSNE_PROFILE_SPEAKERS,
    UNKNOWN_LABEL,
    WINDOW_LENGTH,
    MFCC_TIME_STEPS,
)


def _clean_profile_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Filter profile segment embeddings by cosine agreement with the provisional profile."""
    if embeddings.shape[0] < 3:
        return embeddings

    norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    emb_normed = embeddings / norm

    profile_vec = np.mean(emb_normed, axis=0)
    profile_norm = np.linalg.norm(profile_vec)
    if profile_norm > 0:
        profile_vec = profile_vec / profile_norm

    similarities = emb_normed @ profile_vec
    threshold = max(np.median(similarities), 0.30)
    keep_mask = similarities >= threshold
    if np.sum(keep_mask) >= max(3, len(similarities) // 2):
        return emb_normed[keep_mask]
    return emb_normed


def generate_voice_profiles(
    embedding_model,
    train_df,
    num_speakers: int = NUM_PROFILE_SPEAKERS,
    segments_per_speaker: int = SEGMENTS_PER_PROFILE,
    segment_length: int = WINDOW_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    mfcc_time_steps: int = MFCC_TIME_STEPS,
) -> Dict[str, np.ndarray]:
    """Generate mean 128-d embeddings (Voice Profiles) for selected speakers."""
    unique_speakers = train_df["ID"].unique()[:num_speakers]
    profiles: Dict[str, np.ndarray] = {}

    embedding_model = get_embedding_model(embedding_model)

    for speaker_id in unique_speakers:
        speaker_files = train_df[train_df["ID"] == speaker_id]["file_path"].tolist()

        if speaker_id == UNKNOWN_LABEL:
            # create an explicit 'unknown' profile from generated unknown audio
            embeddings = []
            for _ in range(segments_per_speaker):
                try:
                    segment = generate_unknown_audio(segment_length)
                    mfcc_input = extract_mfcc_from_waveform(
                        segment.astype("float32"),
                        mfcc_time_steps=mfcc_time_steps,
                        window_length=segment_length,
                    )
                    mfcc_input = np.expand_dims(mfcc_input, axis=0)
                    mfcc_input = np.expand_dims(mfcc_input, axis=-1)
                    emb = embedding_model.predict(mfcc_input, verbose=0)[0]
                    embeddings.append(emb)
                except Exception as exc:
                    print(f"Warning: failed to create unknown embedding: {exc}")
                    continue

            if embeddings:
                emb_stack = np.vstack(embeddings)
                emb_normed = _clean_profile_embeddings(emb_stack)
                profile_vec = np.mean(emb_normed, axis=0)
                profile_norm = np.linalg.norm(profile_vec)
                if profile_norm > 0:
                    profile_vec = profile_vec / profile_norm
                profiles[UNKNOWN_LABEL] = profile_vec
            continue

        if not speaker_files:
            continue

        embeddings = []
        attempts = 0
        max_attempts = segments_per_speaker * 5
        while len(embeddings) < segments_per_speaker and attempts < max_attempts:
            attempts += 1
            path = np.random.choice(speaker_files)
            try:
                y, _ = librosa.load(path, sr=sample_rate)
                if len(y) > segment_length:
                    max_offset = len(y) - segment_length
                    offset = np.random.randint(0, max_offset + 1)
                    segment = y[offset : offset + segment_length]
                else:
                    segment = np.pad(y, (0, segment_length - len(y)))

                if not is_voice(segment):
                    continue

                # Convert waveform to MFCC and feed into the model.
                mfcc_input = extract_mfcc_from_waveform(
                    segment.astype("float32"),
                    mfcc_time_steps=mfcc_time_steps,
                    window_length=segment_length,
                )
                mfcc_input = np.expand_dims(mfcc_input, axis=0)
                mfcc_input = np.expand_dims(mfcc_input, axis=-1)
                emb_pred = embedding_model.predict(mfcc_input, verbose=0)
                emb = extract_model_embedding(emb_pred)
                if emb.ndim > 1:
                    emb = emb[0]
                embeddings.append(emb)
            except Exception as exc:
                # Print the first few errors to aid debugging but
                # continue attempting other segments.
                print(f"Warning: failed to create embedding for {path}: {exc}")
                continue

        if embeddings:
            emb_stack = np.vstack(embeddings)
            emb_normed = _clean_profile_embeddings(emb_stack)
            profile_vec = np.mean(emb_normed, axis=0)

            # normalize profile vector too, so cosine uses angular similarity correctly
            profile_norm = np.linalg.norm(profile_vec)
            if profile_norm > 0:
                profile_vec = profile_vec / profile_norm

            profiles[speaker_id] = profile_vec

    return profiles


def plot_profile_similarity_heatmap(
    embedding_model,
    train_df,
    num_speakers: int = TSNE_PROFILE_SPEAKERS,
    segments_per_speaker: int = TSNE_PROFILE_SEGMENTS,
    segment_length: int = WINDOW_LENGTH,
    mfcc_time_steps: int = MFCC_TIME_STEPS,
    output_path: Optional[str] = None,
) -> None:
    if output_path is None:
        output_path = os.path.join(OUTPUT_IMAGES_DIR, 'profile_similarity_heatmap.png')

    profiles = generate_voice_profiles(
        embedding_model,
        train_df,
        num_speakers=num_speakers,
        segments_per_speaker=segments_per_speaker,
        segment_length=segment_length,
        mfcc_time_steps=mfcc_time_steps,
    )
    speaker_ids = list(profiles.keys())
    if len(speaker_ids) < 2:
        raise RuntimeError('Not enough profiles to generate similarity heatmap.')

    vectors = np.vstack([profiles[s] for s in speaker_ids])
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    vectors = vectors / norm

    similarity = np.dot(vectors, vectors.T)
    labels = [str(s) for s in speaker_ids]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(similarity, cmap='viridis', vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title('Profile centroid cosine similarity heatmap')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Cosine similarity')

    for i in range(similarity.shape[0]):
        for j in range(similarity.shape[1]):
            text_color = 'white' if similarity[i, j] < 0.5 else 'black'
            ax.text(j, i, f'{similarity[i, j]:.2f}', ha='center', va='center', color=text_color, fontsize=8)

    if similarity.shape[0] > 1:
        off_diag = similarity[np.triu_indices(len(labels), k=1)]
        mean_similarity = float(np.mean(off_diag))
        min_similarity = float(np.min(off_diag))
        text = f'Avg off-diagonal similarity: {mean_similarity:.3f}   Min similarity: {min_similarity:.3f}'
        ax.text(0.5, -0.12, text, transform=ax.transAxes, ha='center', va='top', fontsize=9, color='gray')

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f'Saved profile similarity heatmap to {output_path}')


def calculate_profile_cosine_separation(profiles: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compute average intra-profile and inter-profile cosine separation."""
    speaker_ids = list(profiles.keys())
    if len(speaker_ids) < 2:
        return {
            "avg_intra_cosine": 0.0,
            "avg_inter_cosine": 0.0,
            "min_inter_cosine": 0.0,
            "max_intra_cosine": 0.0,
        }

    vectors = np.vstack([profiles[s] for s in speaker_ids])
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    vectors = vectors / norm

    cosine = np.dot(vectors, vectors.T)
    intra = []
    inter = []

    for i in range(len(speaker_ids)):
        for j in range(len(speaker_ids)):
            if i == j:
                continue
            inter.append(float(cosine[i, j]))

    return {
        "avg_inter_cosine": float(np.mean(inter)) if inter else 0.0,
        "min_inter_cosine": float(np.min(inter)) if inter else 0.0,
    }


def _sample_speaker_segment_paths(train_df, speaker_id: str, segment_length: int, sample_rate: int) -> np.ndarray:
    speaker_files = train_df[train_df["ID"] == speaker_id]["file_path"].tolist()
    if not speaker_files:
        raise RuntimeError(f"No files found for speaker {speaker_id}")

    selected = []
    for _ in range(TSNE_PROFILE_SEGMENTS):
        path = np.random.choice(speaker_files)
        y, _ = librosa.load(path, sr=sample_rate)
        if len(y) > segment_length:
            offset = np.random.randint(0, len(y) - segment_length + 1)
            selected.append(y[offset : offset + segment_length])
        else:
            selected.append(np.pad(y, (0, segment_length - len(y))))
    return np.stack(selected, axis=0)


def plot_profile_tsne(
    embedding_model,
    train_df,
    num_speakers: int = TSNE_PROFILE_SPEAKERS,
    segments_per_speaker: int = TSNE_PROFILE_SEGMENTS,
    output_path: Optional[str] = None,
) -> None:
    if output_path is None:
        output_path = os.path.join(OUTPUT_IMAGES_DIR, 'profile_tsne.png')

    speaker_ids = [s for s in train_df[train_df["ID"] != UNKNOWN_LABEL]["ID"].unique()]
    if len(speaker_ids) < num_speakers:
        num_speakers = len(speaker_ids)
    speaker_ids = np.random.choice(speaker_ids, size=num_speakers, replace=False)

    all_embeddings = []
    all_labels = []
    representation_counts = {}

    for speaker_id in speaker_ids:
        segments = _sample_speaker_segment_paths(train_df, speaker_id, WINDOW_LENGTH, SAMPLE_RATE)
        speaker_embs = []
        for segment in segments:
            mfcc_input = extract_mfcc_from_waveform(segment.astype("float32"))
            mfcc_input = np.expand_dims(mfcc_input, axis=0)
            mfcc_input = np.expand_dims(mfcc_input, axis=-1)
            emb_pred = embedding_model.predict(mfcc_input, verbose=0)
            emb = extract_model_embedding(emb_pred)
            if emb.ndim > 1:
                emb = emb[0]
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            speaker_embs.append(emb)

        if len(speaker_embs) == 0:
            continue

        speaker_embs = np.vstack(speaker_embs)
        speaker_mean = np.mean(speaker_embs, axis=0)
        speaker_mean /= np.linalg.norm(speaker_mean) if np.linalg.norm(speaker_mean) > 0 else 1.0
        similarities = speaker_embs @ speaker_mean
        keep_mask = similarities >= np.median(similarities)
        if np.sum(keep_mask) < 3:
            keep_mask = np.argsort(similarities)[-3:]
            speaker_embs = speaker_embs[keep_mask]
        else:
            speaker_embs = speaker_embs[keep_mask]

        all_embeddings.extend(speaker_embs.tolist())
        all_labels.extend([str(speaker_id)] * speaker_embs.shape[0])
        representation_counts[str(speaker_id)] = speaker_embs.shape[0]

    if len(all_embeddings) < 3:
        raise RuntimeError('Not enough speaker segments to generate t-SNE.')

    embeddings = np.vstack(all_embeddings)
    labels = np.array(all_labels, dtype=object)
    perplexity = min(TSNE_PERPLEXITY, max(2, (len(labels) - 1) // 3))

    tsne = TSNE(
        n_components=2,
        init='pca',
        random_state=42,
        perplexity=perplexity,
        n_iter=TSNE_ITERATIONS,
        learning_rate='auto',
    )
    tsne_coords = tsne.fit_transform(embeddings)

    speaker_centroids = {
        speaker_id: np.mean(tsne_coords[labels == speaker_id], axis=0)
        for speaker_id in sorted(set(labels))
    }

    plt.figure(figsize=(10, 8))
    unique_labels = sorted(set(labels))
    colors = plt.cm.get_cmap('tab10', len(unique_labels))

    for idx, label in enumerate(unique_labels):
        mask = labels == label
        plt.scatter(tsne_coords[mask, 0], tsne_coords[mask, 1], s=45, c=[colors(idx)], label=label, alpha=0.7)
        centroid = speaker_centroids[label]
        plt.scatter(
            centroid[0],
            centroid[1],
            marker='X',
            s=180,
            c=[colors(idx)],
            edgecolors='black',
            linewidths=1.2,
            alpha=1.0,
        )
        plt.text(
            centroid[0] + 0.18,
            centroid[1] + 0.18,
            label,
            fontsize=10,
            weight='bold',
            color='black',
            bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=1),
        )

    profile_vectors = {
        speaker_id: np.mean(
            embeddings[labels == speaker_id], axis=0
        )
        for speaker_id in unique_labels
    }
    profile_separation = calculate_profile_cosine_separation(profile_vectors)
    avg_distance = 1.0 - profile_separation['avg_inter_cosine']
    min_distance = 1.0 - profile_separation['min_inter_cosine']

    plt.legend(markerscale=1.2, fontsize='small')
    plt.title('Random LibriSpeech profile segment clusters (3 speakers)')
    plt.xlabel('t-SNE dimension 1')
    plt.ylabel('t-SNE dimension 2')
    plt.text(
        0.02,
        -0.12,
        f'Avg pairwise profile distance (1 - cosine): {avg_distance:.3f}  |  Min distance: {min_distance:.3f}',
        transform=plt.gca().transAxes,
        fontsize=9,
        color='gray',
        ha='left',
    )
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f'Saved profile TSNE plot to {output_path}')
    print(f'Profile separation: avg distance={avg_distance:.3f}, min distance={min_distance:.3f}')
