"""
my_visualization_module.py
哈希码可视化模块，包含 t-SNE、PCA、UMAP 等多种可视化方法
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
# import umap
import os
# import seaborn as sns
from matplotlib.lines import Line2D


# 设置中文字体（如果需要）
# plt.rcParams['font.sans-serif'] = ['SimHei']
# plt.rcParams['axes.unicode_minus'] = False

def visualize_hash_codes_tsne(hash_codes, labels, title="Hash Codes Visualization",
                              save_path=None, perplexity=30, random_state=42,
                              figsize=(12, 10), sample_size=None, show_plot=True):
    """
    使用 t-SNE 可视化哈希码

    参数:
        hash_codes: 哈希码矩阵 [n_samples, bit]
        labels: 标签 [n_samples] 或 [n_samples, n_classes]
        title: 图表标题
        save_path: 保存路径（如 "tsne_visualization.png"）
        perplexity: t-SNE 参数（通常 5-50）
        random_state: 随机种子
        figsize: 图表大小
        sample_size: 采样数量（None表示使用所有样本）
        show_plot: 是否显示图表

    返回:
        hash_2d: 二维嵌入坐标
        tsne: t-SNE 模型
    """
    # 1. 采样（如果指定了采样数量）
    if sample_size is not None and sample_size < len(hash_codes):
        indices = np.random.choice(len(hash_codes), sample_size, replace=False)
        hash_codes = hash_codes[indices]
        labels = labels[indices]

    # 2. 处理标签
    labels_processed = _process_labels(labels)

    # 3. 应用 t-SNE
    print(f"[t-SNE] Processing {len(hash_codes)} samples, {hash_codes.shape[1]} bits...")

    # 调整 perplexity（不能大于样本数）
    perplexity_adj = min(perplexity, len(hash_codes) - 1)

    tsne = TSNE(n_components=2,
                perplexity=perplexity_adj,
                random_state=random_state,
                init='pca',
                learning_rate=200,
                max_iter=1000,
                verbose=0)

    # 转换为 float32 加速计算
    hash_numeric = hash_codes.astype(np.float32)
    hash_2d = tsne.fit_transform(hash_numeric)

    # 4. 可视化
    _plot_2d_embedding(hash_2d, labels_processed,
                       title=title + f"\n(t-SNE, perplexity={perplexity_adj})",
                       save_path=save_path,
                       figsize=figsize,
                       show_plot=show_plot)

    return hash_2d, tsne

#
# def visualize_hash_codes_pca(hash_codes, labels, title="Hash Codes Visualization (PCA)",
#                              save_path=None, random_state=42, figsize=(12, 10),
#                              sample_size=None, show_plot=True):
#     """
#     使用 PCA 可视化哈希码（更快但可能不够精确）
#     """
#     # 1. 采样
#     if sample_size is not None and sample_size < len(hash_codes):
#         indices = np.random.choice(len(hash_codes), sample_size, replace=False)
#         hash_codes = hash_codes[indices]
#         labels = labels[indices]
#
#     # 2. 处理标签
#     labels_processed = _process_labels(labels)
#
#     # 3. 应用 PCA
#     print(f"[PCA] Processing {len(hash_codes)} samples...")
#
#     pca = PCA(n_components=2, random_state=random_state)
#     hash_2d = pca.fit_transform(hash_codes.astype(np.float32))
#
#     # 4. 可视化
#     explained_var = pca.explained_variance_ratio_
#     title_pca = (f"{title}\n"
#                  f"PCA (Explained variance: PC1={explained_var[0] * 100:.1f}%, "
#                  f"PC2={explained_var[1] * 100:.1f}%)")
#
#     _plot_2d_embedding(hash_2d, labels_processed,
#                        title=title_pca,
#                        save_path=save_path,
#                        figsize=figsize,
#                        show_plot=show_plot)
#
#     return hash_2d, pca
#
#
# def visualize_hash_codes_umap(hash_codes, labels, title="Hash Codes Visualization (UMAP)",
#                               save_path=None, n_neighbors=15, min_dist=0.1,
#                               metric='euclidean', random_state=42, figsize=(12, 10),
#                               sample_size=None, show_plot=True):
#     """
#     使用 UMAP 可视化哈希码（更好的局部结构保持）
#     """
#     try:
#         import umap
#     except ImportError:
#         print("[Warning] UMAP not installed. Install with: pip install umap-learn")
#         return None, None
#
#     # 1. 采样
#     if sample_size is not None and sample_size < len(hash_codes):
#         indices = np.random.choice(len(hash_codes), sample_size, replace=False)
#         hash_codes = hash_codes[indices]
#         labels = labels[indices]
#
#     # 2. 处理标签
#     labels_processed = _process_labels(labels)
#
#     # 3. 应用 UMAP
#     print(f"[UMAP] Processing {len(hash_codes)} samples...")
#
#     reducer = umap.UMAP(n_components=2,
#                         n_neighbors=n_neighbors,
#                         min_dist=min_dist,
#                         metric=metric,
#                         random_state=random_state)
#
#     hash_2d = reducer.fit_transform(hash_codes.astype(np.float32))
#
#     # 4. 可视化
#     title_umap = f"{title}\n(UMAP, n_neighbors={n_neighbors}, min_dist={min_dist})"
#
#     _plot_2d_embedding(hash_2d, labels_processed,
#                        title=title_umap,
#                        save_path=save_path,
#                        figsize=figsize,
#                        show_plot=show_plot)
#
#     return hash_2d, reducer
#
#
# def compare_visualizations(hash_codes, labels, dataset_name="", bit=64, epoch=0,
#                            methods=['tsne', 'pca', 'umap'], save_path=None,
#                            sample_size=1000, figsize=(15, 5)):
#     """
#     对比不同可视化方法
#     """
#     if sample_size is not None and sample_size < len(hash_codes):
#         indices = np.random.choice(len(hash_codes), sample_size, replace=False)
#         hash_codes_sample = hash_codes[indices]
#         labels_sample = labels[indices]
#     else:
#         hash_codes_sample = hash_codes
#         labels_sample = labels
#
#     labels_processed = _process_labels(labels_sample)
#     n_methods = len(methods)
#
#     # 创建子图
#     fig, axes = plt.subplots(1, n_methods, figsize=figsize)
#     if n_methods == 1:
#         axes = [axes]
#
#     results = {}
#
#     for idx, method in enumerate(methods):
#         ax = axes[idx]
#
#         if method == 'tsne':
#             # t-SNE
#             tsne = TSNE(n_components=2, perplexity=30, random_state=42)
#             hash_2d = tsne.fit_transform(hash_codes_sample.astype(np.float32))
#             method_name = "t-SNE"
#             results['tsne'] = hash_2d
#
#         elif method == 'pca':
#             # PCA
#             pca = PCA(n_components=2, random_state=42)
#             hash_2d = pca.fit_transform(hash_codes_sample.astype(np.float32))
#             explained_var = pca.explained_variance_ratio_
#             method_name = f"PCA\n({explained_var[0] * 100:.1f}%, {explained_var[1] * 100:.1f}%)"
#             results['pca'] = hash_2d
#
#         elif method == 'umap':
#             # UMAP
#             try:
#                 reducer = umap.UMAP(n_components=2, random_state=42)
#                 hash_2d = reducer.fit_transform(hash_codes_sample.astype(np.float32))
#                 method_name = "UMAP"
#                 results['umap'] = hash_2d
#             except:
#                 ax.text(0.5, 0.5, "UMAP not installed",
#                         ha='center', va='center', transform=ax.transAxes)
#                 ax.set_xticks([])
#                 ax.set_yticks([])
#                 continue
#
#         # 绘制
#         unique_labels = np.unique(labels_processed)
#         colors = plt.cm.tab10(np.arange(len(unique_labels)) % 10)
#
#         for i, label in enumerate(unique_labels):
#             mask = labels_processed == label
#             ax.scatter(hash_2d[mask, 0], hash_2d[mask, 1],
#                        color=colors[i], alpha=0.6, s=20, label=f'Class {label}')
#
#         ax.set_title(method_name, fontsize=12, fontweight='bold')
#         ax.set_xlabel("Dim 1")
#         ax.set_ylabel("Dim 2")
#         ax.grid(True, linestyle='--', alpha=0.3)
#         ax.set_xticks([])
#         ax.set_yticks([])
#
#     # 添加总标题
#     plt.suptitle(f"Hash Codes Visualization Comparison\nDataset: {dataset_name}, Bit: {bit}, Epoch: {epoch}",
#                  fontsize=14, fontweight='bold', y=1.05)
#
#     # 添加统一图例
#     if len(unique_labels) <= 10:
#         handles = [Line2D([0], [0], marker='o', color='w',
#                           markerfacecolor=colors[i], markersize=8,
#                           label=f'Class {label}')
#                    for i, label in enumerate(unique_labels)]
#         fig.legend(handles=handles, loc='lower center',
#                    ncol=min(5, len(unique_labels)), fontsize=9,
#                    bbox_to_anchor=(0.5, -0.05))
#
#     plt.tight_layout()
#
#     if save_path:
#         os.makedirs(os.path.dirname(save_path), exist_ok=True)
#         plt.savefig(save_path, dpi=300, bbox_inches='tight')
#         print(f"Comparison plot saved to {save_path}")
#
#     plt.show()
#
#     return results
#
#
# def visualize_training_progress(hash_codes_by_epoch, labels, dataset_name="", bit=64,
#                                 save_path=None, epochs_to_show=None, figsize=(15, 10)):
#     """
#     可视化训练过程中哈希码的变化
#     """
#     if epochs_to_show is None:
#         epochs_to_show = list(hash_codes_by_epoch.keys())
#
#     n_epochs = len(epochs_to_show)
#     n_cols = min(4, n_epochs)
#     n_rows = (n_epochs + n_cols - 1) // n_cols
#
#     fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
#     axes = axes.flatten() if n_epochs > 1 else [axes]
#
#     labels_processed = _process_labels(labels)
#
#     for idx, epoch in enumerate(epochs_to_show):
#         if idx >= len(axes):
#             break
#
#         ax = axes[idx]
#         hash_codes = hash_codes_by_epoch[epoch]
#
#         # 采样
#         sample_size = min(500, len(hash_codes))
#         indices = np.random.choice(len(hash_codes), sample_size, replace=False)
#         hash_codes_sample = hash_codes[indices]
#         labels_sample = labels_processed[indices]
#
#         # t-SNE
#         tsne = TSNE(n_components=2, perplexity=min(15, sample_size - 1), random_state=42)
#         hash_2d = tsne.fit_transform(hash_codes_sample.astype(np.float32))
#
#         # 绘制
#         unique_labels = np.unique(labels_sample)
#         colors = plt.cm.tab10(np.arange(len(unique_labels)) % 10)
#
#         for i, label in enumerate(unique_labels):
#             mask = labels_sample == label
#             ax.scatter(hash_2d[mask, 0], hash_2d[mask, 1],
#                        color=colors[i], alpha=0.6, s=15)
#
#         ax.set_title(f"Epoch {epoch}", fontsize=10)
#         ax.set_xticks([])
#         ax.set_yticks([])
#         ax.grid(True, linestyle='--', alpha=0.2)
#
#     # 隐藏多余的子图
#     for idx in range(len(epochs_to_show), len(axes)):
#         axes[idx].set_visible(False)
#
#     plt.suptitle(f"Training Progress Visualization\nDataset: {dataset_name}, Bit: {bit}",
#                  fontsize=14, fontweight='bold')
#     plt.tight_layout()
#
#     if save_path:
#         os.makedirs(os.path.dirname(save_path), exist_ok=True)
#         plt.savefig(save_path, dpi=300, bbox_inches='tight')
#         print(f"Training progress plot saved to {save_path}")
#
#     plt.show()
#
#
# # ========== 辅助函数 ==========
#
def _process_labels(labels):
    """
    处理标签：将one-hot、multi-label等转换为类别索引
    """
    if labels.ndim == 1:
        return labels

    if labels.ndim == 2:
        # 检查是否是one-hot
        if np.all(np.sum(labels, axis=1) == 1):
            return np.argmax(labels, axis=1)
        else:
            # 多标签，取第一个非零标签
            result = np.zeros(len(labels), dtype=np.int32)
            for i in range(len(labels)):
                non_zero = np.where(labels[i] == 1)[0]
                result[i] = non_zero[0] if len(non_zero) > 0 else 0
            return result

    return labels


def _plot_2d_embedding(hash_2d, labels, title="", save_path=None,
                       figsize=(12, 10), show_plot=True):
    """
    绘制2D嵌入的通用函数
    """
    plt.figure(figsize=figsize)

    unique_labels = np.unique(labels)
    n_labels = len(unique_labels)

    # 选择颜色映射
    if n_labels <= 10:
        cmap = plt.cm.tab10
    elif n_labels <= 20:
        cmap = plt.cm.tab20
    else:
        cmap = plt.cm.hsv

    # 绘制每个类别的点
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

    # 设置图表属性
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Dimension 1", fontsize=12)
    plt.ylabel("Dimension 2", fontsize=12)

    # 图例
    if n_labels <= 20:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left',
                   fontsize=9, ncol=1, frameon=True)

    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()

    # 保存
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")

    # if show_plot:
    #     plt.show()
    # else:
    #     plt.close()
    plt.close()

# def extract_and_visualize(net, data_loader, device, title="", save_path=None,
#                           method='tsne', sample_size=1000, **kwargs):
#     """
#     从数据加载器提取哈希码并可视化的一站式函数
#     """
#     import torch
#
#     net.eval()
#     hash_codes_list = []
#     labels_list = []
#
#     with torch.no_grad():
#         for images, labels, _ in data_loader:
#             images = images.to(device)
#             u = net(images)
#             hash_codes = u.sign().cpu().numpy()  # 二值化
#             hash_codes_list.append(hash_codes)
#             labels_list.append(labels.numpy())
#
#             # 达到样本数上限就停止
#             total_collected = sum([len(x) for x in hash_codes_list])
#             if total_collected >= sample_size:
#                 break
#
#     hash_codes = np.vstack(hash_codes_list)[:sample_size]
#     labels = np.vstack(labels_list) if labels_list[0].ndim > 1 else np.concatenate(labels_list)
#     labels = labels[:sample_size]
#
#     # 选择可视化方法
#     if method == 'tsne':
#         return visualize_hash_codes_tsne(hash_codes, labels, title=title,
#                                          save_path=save_path, **kwargs)
#     elif method == 'pca':
#         return visualize_hash_codes_pca(hash_codes, labels, title=title,
#                                         save_path=save_path, **kwargs)
#     elif method == 'umap':
#         return visualize_hash_codes_umap(hash_codes, labels, title=title,
#                                          save_path=save_path, **kwargs)
#     else:
#         raise ValueError(f"Unknown visualization method: {method}")
#
#
# def plot_distance_distribution(hash_codes, labels, bit, dataset_name="", save_path=None):
#     """
#     绘制汉明距离分布图
#     """
#     from scipy.spatial.distance import pdist, squareform
#
#     # 采样
#     sample_size = min(500, len(hash_codes))
#     indices = np.random.choice(len(hash_codes), sample_size, replace=False)
#     hash_codes_sample = hash_codes[indices]
#     labels_sample = labels[indices]
#
#     # 转换为二进制表示（0/1）
#     binary_codes = (hash_codes_sample > 0).astype(int)
#
#     # 计算汉明距离
#     distances = pdist(binary_codes, metric='hamming') * bit
#
#     # 转换为整数距离
#     int_distances = distances.astype(int)
#
#     # 绘制分布
#     plt.figure(figsize=(10, 6))
#
#     plt.hist(int_distances, bins=range(0, bit + 2),
#              alpha=0.7, color='steelblue', edgecolor='black')
#
#     plt.title(f"Hamming Distance Distribution\nDataset: {dataset_name}, Bit: {bit}",
#               fontsize=14, fontweight='bold')
#     plt.xlabel("Hamming Distance", fontsize=12)
#     plt.ylabel("Frequency", fontsize=12)
#     plt.grid(True, linestyle='--', alpha=0.3)
#
#     # 添加统计信息
#     mean_dist = np.mean(distances)
#     median_dist = np.median(distances)
#     plt.axvline(mean_dist, color='red', linestyle='--', linewidth=2,
#                 label=f'Mean: {mean_dist:.2f}')
#     plt.axvline(median_dist, color='green', linestyle='--', linewidth=2,
#                 label=f'Median: {median_dist:.2f}')
#
#     plt.legend()
#     plt.tight_layout()
#
#     if save_path:
#         os.makedirs(os.path.dirname(save_path), exist_ok=True)
#         plt.savefig(save_path, dpi=300, bbox_inches='tight')
#
#     plt.show()
#
#     return distances


# # ========== 使用示例 ==========
# if __name__ == "__main__":
#     # 示例：生成随机数据测试
#     np.random.seed(42)
#
#     n_samples = 1000
#     bit = 64
#     n_classes = 10
#
#     # 生成随机哈希码（-1, 1）
#     hash_codes = np.random.choice([-1, 1], size=(n_samples, bit))
#
#     # 生成随机标签
#     labels = np.random.randint(0, n_classes, size=n_samples)
#
#     print("Testing visualization functions...")
#
#     # 测试 t-SNE
#     visualize_hash_codes_tsne(
#         hash_codes=hash_codes,
#         labels=labels,
#         title="Test t-SNE Visualization",
#         save_path="test_tsne.png",
#         sample_size=500
#     )
#
#     # 测试对比可视化
#     compare_visualizations(
#         hash_codes=hash_codes,
#         labels=labels,
#         dataset_name="Test Dataset",
#         bit=bit,
#         methods=['tsne', 'pca'],
#         save_path="test_comparison.png"
#     )
#
#     print("All tests completed!")