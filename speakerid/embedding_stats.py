from sklearn.metrics import silhouette_score
import numpy as np

def print_embedding_clustering_stats(embeddings, labels):
    """
    Print silhouette score and cluster sizes for embedding visualization.
    Args:
        embeddings: np.ndarray of shape (n_samples, embedding_dim)
        labels: list or np.ndarray of speaker labels (n_samples,)
    """
    # Silhouette score (higher is better, range -1 to 1)
    try:
        sil_score = silhouette_score(embeddings, labels)
    except Exception as e:
        sil_score = None
    print("\nEmbedding Clustering Stats:")
    if sil_score is not None:
        print(f"  Silhouette score: {sil_score:.4f}")
    else:
        print("  Silhouette score: N/A (need >1 cluster)")
