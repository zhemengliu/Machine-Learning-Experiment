"""
实验六：K均值聚类算法

实验目的：
1. 理解K均值聚类的基本原理
2. 实现K均值聚类算法
3. 体会算法迭代过程
4. 分析不同k值和不同初始值对聚类结果的影响

数据集：使用make_blobs生成的人工数据集

参考教材：李航《机器学习方法》第9章
参考课件：K均值聚类算法特性（收敛性、初始类选择、类别数k选择）
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

# 设置 matplotlib 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用于正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


class KMeans:
    """K均值聚类算法实现（参考李航教材第9章）"""

    def __init__(self, k=3, max_iter=100, tol=1e-4, init_method='random'):
        """
        参数:
            k: 聚类簇数
            max_iter: 最大迭代次数
            tol: 收敛阈值
            init_method: 初始化方法 'random', 'kmeans++', 或 'hierarchical'
        """
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.init_method = init_method
        self.centroids = None
        self.labels = None
        self.iterations = []
        self.centroid_history = []

    def _hierarchical_clustering_init(self, X):
        """
        使用层次聚类初始化质心（参考课件方法）- 使用scipy加速
        1. 使用层次聚类对样本进行聚类，得到k个类时停止
        2. 从每个类中选取一个与中心距离最近的点作为初始质心
        """
        # 使用scipy的层次聚类，复杂度O(n²)
        Z = linkage(X, method='centroid')
        cluster_labels = fcluster(Z, self.k, criterion='maxclust') - 1
        
        # 从每个类中选取与中心距离最近的点作为初始质心
        centroids = np.zeros((self.k, X.shape[1]))
        for i in range(self.k):
            cluster_samples = X[cluster_labels == i]
            centroid = np.mean(cluster_samples, axis=0)
            distances = np.sum((cluster_samples - centroid) ** 2, axis=1)
            closest_idx = np.argmin(distances)
            centroids[i] = cluster_samples[closest_idx]
        
        return centroids

    def _initialize_centroids(self, X):
        """初始化质心"""
        n_samples, n_features = X.shape

        if self.init_method == 'kmeans++':
            centroids = np.zeros((self.k, n_features))
            first_idx = np.random.randint(0, n_samples)
            centroids[0] = X[first_idx]

            for i in range(1, self.k):
                distances = np.zeros(n_samples)
                for j in range(n_samples):
                    min_dist = np.min(np.sum((X[j] - centroids[:i]) ** 2, axis=1))
                    distances[j] = min_dist
                probs = distances / np.sum(distances)
                next_idx = np.random.choice(n_samples, p=probs)
                centroids[i] = X[next_idx]

            return centroids

        elif self.init_method == 'hierarchical':
            return self._hierarchical_clustering_init(X)

        else:
            indices = np.random.choice(n_samples, self.k, replace=False)
            return X[indices]

    def _assign_clusters(self, X):
        """分配样本到最近的簇（E步）"""
        labels = np.zeros(len(X), dtype=int)

        for i, sample in enumerate(X):
            distances = np.sum((sample - self.centroids) ** 2, axis=1)
            labels[i] = np.argmin(distances)

        return labels

    def _update_centroids(self, X, labels):
        """更新质心（M步）"""
        new_centroids = np.zeros_like(self.centroids)

        for i in range(self.k):
            cluster_samples = X[labels == i]
            if len(cluster_samples) > 0:
                new_centroids[i] = np.mean(cluster_samples, axis=0)

        return new_centroids

    def _compute_wcss(self, X, labels):
        """计算目标函数值 W(C)（簇内平方和）"""
        wcss = 0.0

        for i in range(self.k):
            cluster_samples = X[labels == i]
            if len(cluster_samples) > 0:
                distances = np.sum((cluster_samples - self.centroids[i]) ** 2)
                wcss += distances

        return wcss

    def _compute_average_diameter(self, X, labels):
        """
        计算类的平均直径（参考课件方法）- 使用scipy加速
        类的直径：类内任意两点距离的最大值
        平均直径：所有类直径的平均值
        """
        diameters = []

        for i in range(self.k):
            cluster_samples = X[labels == i]
            if len(cluster_samples) > 1:
                # 使用scipy的pdist向量化计算，比嵌套循环快很多
                pairwise_distances = pdist(cluster_samples)
                diameters.append(np.max(pairwise_distances))
            elif len(cluster_samples) == 1:
                diameters.append(0)

        return np.mean(diameters) if diameters else 0

    def fit(self, X, verbose=False):
        """训练K均值聚类"""
        n_samples, n_features = X.shape
        self.centroids = self._initialize_centroids(X)
        self.centroid_history.append(self.centroids.copy())

        for iter_num in range(self.max_iter):
            self.labels = self._assign_clusters(X)
            new_centroids = self._update_centroids(X, self.labels)

            wcss = self._compute_wcss(X, self.labels)
            avg_diameter = self._compute_average_diameter(X, self.labels)
            
            self.iterations.append({
                'iteration': iter_num + 1,
                'wcss': wcss,
                'avg_diameter': avg_diameter,
                'labels': self.labels.copy(),
                'centroids': self.centroids.copy()
            })

            if verbose:
                print(f"迭代 {iter_num + 1}: W(C) = {wcss:.4f}, 平均直径 = {avg_diameter:.4f}")

            centroid_diff = np.sum((new_centroids - self.centroids) ** 2)
            if centroid_diff < self.tol:
                if verbose:
                    print(f"算法在第 {iter_num + 1} 次迭代收敛")
                break

            self.centroids = new_centroids
            self.centroid_history.append(self.centroids.copy())

        return self

    def predict(self, X):
        """预测新样本的簇标签"""
        return self._assign_clusters(X)


def generate_dataset(n_samples=500, n_features=2, n_centers=4, random_state=42):
    """生成人工数据集"""
    X, y_true = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_centers,
        cluster_std=1.0,
        random_state=random_state
    )
    return X, y_true


def plot_clusters(X, labels, centroids, title, save_path=None):
    """绘制聚类结果"""
    plt.figure(figsize=(8, 6))

    unique_labels = np.unique(labels)
    colors = ['red', 'blue', 'green', 'purple', 'orange', 'cyan', 'magenta']
    for i, label in enumerate(unique_labels):
        mask = labels == label
        plt.scatter(X[mask, 0], X[mask, 1], c=colors[i % len(colors)],
                    label=f'簇 {label}', s=50, edgecolor='k', alpha=0.7)

    if len(centroids) > 0:
        plt.scatter(centroids[:, 0], centroids[:, 1], c='black', marker='x',
                    s=200, linewidths=3, label='质心')

    plt.title(title, fontsize=14)
    plt.xlabel('特征1', fontsize=12)
    plt.ylabel('特征2', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()


def plot_iteration_process(X, iterations, title):
    """绘制迭代过程"""
    n_iter = len(iterations)
    cols = 3
    rows = (n_iter + cols - 1) // cols

    plt.figure(figsize=(15, 5 * rows))

    colors = ['red', 'blue', 'green', 'purple', 'orange', 'cyan', 'magenta']

    for i, info in enumerate(iterations):
        plt.subplot(rows, cols, i + 1)

        labels = info['labels']
        centroids = info['centroids']
        wcss = info['wcss']

        for j in range(len(np.unique(labels))):
            mask = labels == j
            plt.scatter(X[mask, 0], X[mask, 1], c=colors[j % len(colors)], s=30, edgecolor='k')

        plt.scatter(centroids[:, 0], centroids[:, 1], c='black', marker='x', s=100)

        plt.title(f'迭代 {i + 1} (W(C)={wcss:.4f})', fontsize=12)
        plt.xlabel('特征1')
        plt.ylabel('特征2')
        plt.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def plot_elbow_method(X, max_k=10):
    """绘制肘部法则图（使用类的平均直径）"""
    k_values = range(2, max_k + 1)
    avg_diameters = []
    wcss_values = []

    for k in k_values:
        kmeans = KMeans(k=k, init_method='hierarchical')
        kmeans.fit(X)
        avg_diameters.append(kmeans._compute_average_diameter(X, kmeans.labels))
        wcss_values.append(kmeans._compute_wcss(X, kmeans.labels))

    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(k_values, avg_diameters, 'bo-', linewidth=2, markersize=8)
    plt.title('肘部法则（类的平均直径）', fontsize=14)
    plt.xlabel('类别数 k', fontsize=12)
    plt.ylabel('平均直径', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(k_values)
    
    plt.subplot(1, 2, 2)
    plt.plot(k_values, wcss_values, 'ro-', linewidth=2, markersize=8)
    plt.title('肘部法则（簇内平方和 W(C)）', fontsize=14)
    plt.xlabel('类别数 k', fontsize=12)
    plt.ylabel('簇内平方和', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(k_values)

    plt.tight_layout()
    plt.savefig('elbow_method.png', dpi=300)
    plt.show()

    return k_values, avg_diameters, wcss_values


def compare_k_values(X):
    """比较不同k值的聚类效果"""
    k_values = [2, 3, 4, 5, 6]
    results = []

    print("\n" + "=" * 60)
    print("不同k值的聚类效果对比")
    print("=" * 60)

    for k in k_values:
        kmeans = KMeans(k=k, init_method='hierarchical')
        kmeans.fit(X)
        wcss = kmeans._compute_wcss(X, kmeans.labels)
        avg_diameter = kmeans._compute_average_diameter(X, kmeans.labels)
        results.append({'k': k, 'wcss': wcss, 'avg_diameter': avg_diameter, 'model': kmeans})

        print(f"\nk={k}:")
        print(f"  目标函数值 W(C) = {wcss:.4f}")
        print(f"  类的平均直径 = {avg_diameter:.4f}")
        print(f"  迭代次数 = {len(kmeans.iterations)}")

        plot_clusters(X, kmeans.labels, kmeans.centroids,
                      f'K={k} 聚类结果 (平均直径={avg_diameter:.4f})',
                      f'kmeans_k{k}.png')

    return results


def compare_initializations(X, k=4):
    """比较不同初始化方法的效果"""
    methods = ['random', 'hierarchical']
    results = []

    print("\n" + "=" * 60)
    print(f"不同初始化方法对比 (k={k})")
    print("=" * 60)

    for method in methods:
        if method == 'random':
            all_wcss = []
            all_diameters = []
            all_iterations = []
            for seed in range(5):
                np.random.seed(seed)
                kmeans = KMeans(k=k, init_method=method)
                kmeans.fit(X)
                all_wcss.append(kmeans._compute_wcss(X, kmeans.labels))
                all_diameters.append(kmeans._compute_average_diameter(X, kmeans.labels))
                all_iterations.append(len(kmeans.iterations))

            avg_wcss = np.mean(all_wcss)
            std_wcss = np.std(all_wcss)
            avg_diameter = np.mean(all_diameters)
            std_diameter = np.std(all_diameters)
            avg_iter = np.mean(all_iterations)

            print(f"\n{method} (运行5次取平均):")
            print(f"  平均目标函数值 W(C) = {avg_wcss:.4f} (标准差: {std_wcss:.4f})")
            print(f"  平均直径 = {avg_diameter:.4f} (标准差: {std_diameter:.4f})")
            print(f"  平均迭代次数 = {avg_iter:.1f}")

            plot_clusters(X, kmeans.labels, kmeans.centroids,
                          f'{method} 初始化 (W(C)={kmeans._compute_wcss(X, kmeans.labels):.4f})',
                          f'kmeans_init_{method}.png')

            results.append({
                'method': method,
                'avg_wcss': avg_wcss,
                'std_wcss': std_wcss,
                'avg_diameter': avg_diameter,
                'avg_iter': avg_iter,
                'model': kmeans
            })

        else:
            kmeans = KMeans(k=k, init_method=method)
            kmeans.fit(X)
            wcss = kmeans._compute_wcss(X, kmeans.labels)
            avg_diameter = kmeans._compute_average_diameter(X, kmeans.labels)

            print(f"\n{method}:")
            print(f"  目标函数值 W(C) = {wcss:.4f}")
            print(f"  类的平均直径 = {avg_diameter:.4f}")
            print(f"  迭代次数 = {len(kmeans.iterations)}")

            plot_clusters(X, kmeans.labels, kmeans.centroids,
                          f'{method} 初始化 (W(C)={wcss:.4f})',
                          f'kmeans_init_{method}.png')

            results.append({
                'method': method,
                'avg_wcss': wcss,
                'std_wcss': 0,
                'avg_diameter': avg_diameter,
                'avg_iter': len(kmeans.iterations),
                'model': kmeans
            })

    return results


def main():
    """主函数"""
    print("=" * 60)
    print("实验六：K均值聚类算法")
    print("=" * 60)

    # 生成数据集
    print("\n1. 生成数据集...")
    X, y_true = generate_dataset(n_samples=500, n_features=2, n_centers=4, random_state=42)
    print(f"数据集大小: {X.shape[0]} 个样本, {X.shape[1]} 个特征")
    print(f"真实簇数: {len(np.unique(y_true))}")

    # 可视化原始数据
    print("\n2. 可视化原始数据...")
    plot_clusters(X, y_true, np.array([]), '原始数据集', 'original_data.png')

    # 演示算法迭代过程
    print("\n3. 演示算法迭代过程...")
    kmeans = KMeans(k=4, init_method='hierarchical')
    kmeans.fit(X, verbose=True)
    plot_iteration_process(X, kmeans.iterations, 'K均值聚类迭代过程')

    # 肘部法则选择最优k
    print("\n4. 肘部法则选择最优k值...")
    k_values, avg_diameters, wcss_values = plot_elbow_method(X)

    # 比较不同k值
    print("\n5. 比较不同k值...")
    k_results = compare_k_values(X)

    # 比较不同初始化方法
    print("\n6. 比较不同初始化方法...")
    init_results = compare_initializations(X, k=4)

    print("\n" + "=" * 60)
    print("实验完成！")
    print("=" * 60)

    return k_results, init_results


if __name__ == "__main__":
    main()
