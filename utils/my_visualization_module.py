"""
my_visualization_module.py
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
# import umap
import os
# import seaborn as sns
from matplotlib.lines import Line2D

# plt.rcParams['font.sans-serif'] = ['SimHei']
# plt.rcParams['axes.unicode_minus'] = False

def visualize_hash_codes_tsne(hash_codes, labels, title="Hash Codes Visualization",
                              save_path=None, perplexity=30, random_state=42,
                              figsize=(12, 10), sample_size=None, show_plot=True):
 
    if sample_size is not None and sample_size < len(hash_codes):
        indices = np.random.choice(len(hash_codes), sample_size, replace=False)
        hash_codes = hash_codes[indices]
        labels = labels[indices]

    labels_processed = _process_labels(labels)

    print(f"[t-SNE] Processing {len(hash_codes)} samples, {hash_codes.shape[1]} bits...")

    perplexity_adj = min(perplexity, len(hash_codes) - 1)

    tsne = TSNE(n_components=2,
                perplexity=perplexity_adj,
                random_state=random_state,
                init='pca',
                learning_rate=200,
                max_iter=1000,
                verbose=0)

    hash_numeric = hash_codes.astype(np.float32)
    hash_2d = tsne.fit_transform(hash_numeric)

    _plot_2d_embedding(hash_2d, labels_processed,
                       title=title + f"\n(t-SNE, perplexity={perplexity_adj})",
                       save_path=save_path,
                       figsize=figsize,
                       show_plot=show_plot)

    return hash_2d, tsne


def _process_labels(labels):
    if labels.ndim == 1:
        return labels
    if labels.ndim == 2:
        if np.all(np.sum(labels, axis=1) == 1):
            return np.argmax(labels, axis=1)
        else:
            result = np.zeros(len(labels), dtype=np.int32)
            for i in range(len(labels)):
                non_zero = np.where(labels[i] == 1)[0]
                result[i] = non_zero[0] if len(non_zero) > 0 else 0
            return result
    return labels
  
def _plot_2d_embedding(hash_2d, labels, title="", save_path=None,
                       figsize=(12, 10), show_plot=True):
                         
    plt.figure(figsize=figsize)

    unique_labels = np.unique(labels)
    n_labels = len(unique_labels)

    if n_labels <= 10:
        cmap = plt.cm.tab10
    elif n_labels <= 20:
        cmap = plt.cm.tab20
    else:
        cmap = plt.cm.hsv

    for i, label in enumerate(unique_labels):
        mask = labels == label
        color = cmap(i / max(n_labels, 1))

        plt.scatter(hash_2d[mask, 0], hash_2d[mask, 1],
                    color=[color],
                    label=f'Class {label}',
                    alpha=0.7,
                    s=30,
                    edgecolors='w',
                    linewidths=0.5)

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Dimension 1", fontsize=12)
    plt.ylabel("Dimension 2", fontsize=12)

    if n_labels <= 20:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left',
                   fontsize=9, ncol=1, frameon=True)

    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")

    # if show_plot:
    #     plt.show()
    # else:
    #     plt.close()
    plt.close()
