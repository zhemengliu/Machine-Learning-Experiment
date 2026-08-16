"""
KNN算法实验 - 图像分类
实验三：Kd树与KNN算法实现

支持：
- 多种距离度量：欧氏距离、曼哈顿距离、余弦距离
- 标准KNN和基于Kd树的KNN
- k值选择（不超过20）
- 图像预处理（灰度化、归一化）
"""

import numpy as np
import os
from collections import Counter
import time


def load_image_dataset(data_dir, categories=None, samples_per_category=None):
    """
    加载图像数据集

    参数:
        data_dir: 数据目录路径
        categories: 要加载的类别列表，默认None表示加载所有
        samples_per_category: 每个类别采样的样本数，默认None表示全部

    返回:
        X: 图像特征矩阵 (n_samples, features)
        y: 标签向量 (n_samples,)
        category_names: 类别名称列表
    """
    from PIL import Image

    X = []
    y = []
    category_names = []

    # 获取所有子目录（类别）
    subdirs = sorted([d for d in os.listdir(data_dir)
                     if os.path.isdir(os.path.join(data_dir, d))])

    if categories is not None:
        subdirs = [d for d in subdirs if d in categories]

    for idx, category in enumerate(subdirs):
        category_path = os.path.join(data_dir, category)
        images = sorted([f for f in os.listdir(category_path)
                        if f.endswith('.png') or f.endswith('.jpg')])

        if samples_per_category is not None:
            # 均匀采样
            indices = np.linspace(0, len(images)-1, samples_per_category, dtype=int)
            images = [images[i] for i in indices]

        for img_name in images:
            img_path = os.path.join(category_path, img_name)
            try:
                # 读取灰度图像
                img = Image.open(img_path).convert('L')
                # 调整为36x36
                img = img.resize((36, 36))
                # 展平为向量
                features = np.array(img).flatten()
                X.append(features)
                y.append(idx)
                category_names.append(category)
            except Exception as e:
                print(f"加载图像失败 {img_path}: {e}")

    return np.array(X), np.array(y), list(set(category_names))


def euclidean_distance(x1, x2):
    """欧氏距离"""
    return np.sqrt(np.sum((x1 - x2) ** 2))


def manhattan_distance(x1, x2):
    """曼哈顿距离（城市街区距离）"""
    return np.sum(np.abs(x1 - x2))


def cosine_distance(x1, x2):
    """余弦距离"""
    dot_product = np.dot(x1, x2)
    norm1 = np.linalg.norm(x1)
    norm2 = np.linalg.norm(x2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    similarity = dot_product / (norm1 * norm2)
    return 1 - similarity


class KNN:
    """标准KNN分类器"""

    def __init__(self, k=5, distance_metric='euclidean'):
        """
        参数:
            k: 近邻数量
            distance_metric: 距离度量方式 ('euclidean', 'manhattan', 'cosine')
        """
        self.k = k
        self.distance_metric = distance_metric
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """训练（存储训练数据）"""
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def _compute_distance(self, x1, x2):
        """计算距离"""
        if self.distance_metric == 'euclidean':
            return euclidean_distance(x1, x2)
        elif self.distance_metric == 'manhattan':
            return manhattan_distance(x1, x2)
        elif self.distance_metric == 'cosine':
            return cosine_distance(x1, x2)
        else:
            raise ValueError(f"不支持的距离度量: {self.distance_metric}")

    def predict(self, X):
        """预测单个样本"""
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        predictions = []
        for x in X:
            # 计算与所有训练样本的距离
            distances = [self._compute_distance(x, x_train)
                        for x_train in self.X_train]
            # 找到k个最近邻
            k_indices = np.argsort(distances)[:self.k]
            k_labels = self.y_train[k_indices]
            # 投票
            most_common = Counter(k_labels).most_common(1)
            predictions.append(most_common[0][0])

        return np.array(predictions)

    def predict_proba(self, X):
        """预测概率"""
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        predictions = []
        for x in X:
            distances = [self._compute_distance(x, x_train)
                        for x_train in self.X_train]
            k_indices = np.argsort(distances)[:self.k]
            k_labels = self.y_train[k_indices]
            counter = Counter(k_labels)
            total = len(k_indices)
            proba = {i: counter.get(i, 0) / total for i in range(len(np.unique(self.y_train)))}
            predictions.append(proba)

        return predictions


class KDNode:
    """Kd树节点"""
    def __init__(self, point, label, axis, left=None, right=None):
        self.point = point
        self.label = label
        self.axis = axis
        self.left = left
        self.right = right


class KDTreeKNN:
    """基于Kd树的KNN分类器"""

    def __init__(self, k=5, distance_metric='euclidean'):
        self.k = k
        self.distance_metric = distance_metric
        self.root = None
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """构建Kd树"""
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        points_with_labels = [(X[i], y[i]) for i in range(len(X))]
        self.root = self._build_tree(points_with_labels, depth=0)

    def _build_tree(self, points, depth):
        """递归构建Kd树"""
        if not points:
            return None

        # 选择分割维度（轮流选择各维度）
        axis = depth % len(points[0][0])

        # 按该维度排序并选择中位数
        points.sort(key=lambda x: x[0][axis])
        median = len(points) // 2

        return KDNode(
            point=points[median][0],
            label=points[median][1],
            axis=axis,
            left=self._build_tree(points[:median], depth + 1),
            right=self._build_tree(points[median+1:], depth + 1)
        )

    def _compute_distance(self, x1, x2):
        """计算距离"""
        if self.distance_metric == 'euclidean':
            return euclidean_distance(x1, x2)
        elif self.distance_metric == 'manhattan':
            return manhattan_distance(x1, x2)
        elif self.distance_metric == 'cosine':
            return cosine_distance(x1, x2)
        else:
            raise ValueError(f"不支持的距离度量: {self.distance_metric}")

    def _search_nearest(self, point, node, best=None):
        """递归搜索最近邻"""
        if node is None:
            return best

        # 计算当前节点的距离
        dist = self._compute_distance(point, node.point)

        # 更新最优节点
        if best is None or dist < self._compute_distance(point, best.point):
            best = node

        # 确定搜索方向
        axis = node.axis
        if point[axis] < node.point[axis]:
            next_node = node.left
            other_node = node.right
        else:
            next_node = node.right
            other_node = node.left

        # 搜索当前路径
        best = self._search_nearest(point, next_node, best)

        # 检查是否需要搜索另一侧
        if abs(point[axis] - node.point[axis]) < self._compute_distance(point, best.point):
            best = self._search_nearest(point, other_node, best)

        return best

    def _search_knn(self, point, node, candidates=None, depth=0):
        """搜索k个最近邻"""
        if candidates is None:
            candidates = []

        if node is None:
            return candidates

        # 计算距离
        dist = self._compute_distance(point, node.point)
        candidates.append((dist, node.point, node.label))
        candidates.sort(key=lambda x: x[0])

        # 保持最多k个
        if len(candidates) > self.k:
            candidates = candidates[:self.k]

        # 确定搜索方向
        axis = node.axis
        if point[axis] < node.point[axis]:
            next_node = node.left
            other_node = node.right
        else:
            next_node = node.right
            other_node = node.left

        # 递归搜索
        candidates = self._search_knn(point, next_node, candidates, depth + 1)

        # 检查是否需要搜索另一侧
        if len(candidates) < self.k or abs(point[axis] - node.point[axis]) < candidates[-1][0]:
            candidates = self._search_knn(point, other_node, candidates, depth + 1)

        return candidates

    def predict(self, X):
        """预测"""
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        predictions = []
        for x in X:
            candidates = self._search_knn(x, self.root)
            labels = [c[2] for c in candidates]
            most_common = Counter(labels).most_common(1)
            predictions.append(most_common[0][0])

        return np.array(predictions)


def train_test_split(X, y, test_ratio=0.3, random_state=42):
    """划分训练集和测试集"""
    np.random.seed(random_state)
    indices = np.random.permutation(len(X))
    test_size = int(len(X) * test_ratio)
    test_indices = indices[:test_size]
    train_indices = indices[test_size:]
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def accuracy_score(y_true, y_pred):
    """计算准确率"""
    return np.sum(y_true == y_pred) / len(y_true)


def cross_validate(X, y, k, distance_metric, n_folds=5):
    """交叉验证"""
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    fold_size = len(X) // n_folds
    scores = []

    for i in range(n_folds):
        test_indices = indices[i*fold_size:(i+1)*fold_size]
        train_indices = np.concatenate([indices[:i*fold_size], indices[(i+1)*fold_size:]])

        X_train, X_test = X[train_indices], X[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]

        # 归一化
        X_train_norm = X_train / 255.0
        X_test_norm = X_test / 255.0

        knn = KNN(k=k, distance_metric=distance_metric)
        knn.fit(X_train_norm, y_train)
        y_pred = knn.predict(X_test_norm)
        scores.append(accuracy_score(y_test, y_pred))

    return np.mean(scores), np.std(scores)


def find_best_k(X, y, distance_metric='euclidean', max_k=20):
    """寻找最优k值"""
    print(f"\n寻找最优k值 (距离度量: {distance_metric})...")
    print("-" * 40)

    results = []
    for k in range(1, min(max_k + 1, len(X))):
        mean_score, std_score = cross_validate(X, y, k, distance_metric)
        results.append((k, mean_score, std_score))
        print(f"k={k:2d}: 准确率={mean_score:.4f} (+/- {std_score:.4f})")

    best_k, best_score, _ = max(results, key=lambda x: x[1])
    print(f"\n最优k值: {best_k}, 准确率: {best_score:.4f}")
    return best_k, results


def experiment_comparison(X, y, k_values, distance_metrics):
    """对比实验"""
    print("\n" + "=" * 60)
    print("对比实验：不同k值和距离度量")
    print("=" * 60)

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y)

    # 归一化
    X_train_norm = X_train / 255.0
    X_test_norm = X_test / 255.0

    results = []

    for metric in distance_metrics:
        print(f"\n距离度量: {metric}")
        print("-" * 40)

        for k in k_values:
            start_time = time.time()

            # 标准KNN
            knn = KNN(k=k, distance_metric=metric)
            knn.fit(X_train_norm, y_train)
            y_pred = knn.predict(X_test_norm)
            acc = accuracy_score(y_test, y_pred)

            elapsed = time.time() - start_time
            print(f"  k={k:2d}: 准确率={acc:.4f}, 耗时={elapsed:.4f}s")

            results.append({
                'metric': metric,
                'k': k,
                'accuracy': acc,
                'time': elapsed,
                'method': 'standard'
            })

            # Kd树KNN
            if len(X_train) < 5000:  # 数据量太大时Kd树较慢
                start_time = time.time()
                kd_knn = KDTreeKNN(k=k, distance_metric=metric)
                kd_knn.fit(X_train_norm, y_train)
                y_pred = kd_knn.predict(X_test_norm)
                acc = accuracy_score(y_test, y_pred)
                elapsed = time.time() - start_time
                print(f"  k={k:2d} (Kd树): 准确率={acc:.4f}, 耗时={elapsed:.4f}s")

                results.append({
                    'metric': metric,
                    'k': k,
                    'accuracy': acc,
                    'time': elapsed,
                    'method': 'kd_tree'
                })

    return results


def preprocess_external_image(image_path, target_size=(36, 36)):
    """外部图像预处理"""
    from PIL import Image

    img = Image.open(image_path).convert('L')  # 转为灰度
    img = img.resize(target_size)
    features = np.array(img).flatten() / 255.0
    return features


def main():
    """主函数"""
    print("=" * 60)
    print("KNN算法实验 - 图像分类")
    print("=" * 60)

    # 数据路径
    data_dir = r"coil-20-proc\coil-20-proc\coil-20-proc"

    # 选择部分类别进行实验（5-7种）
    # COIL-20数据集包含20个物体，每个物体72张图片（360度）
    selected_categories = ['obj10', 'obj11', 'obj12', 'obj13', 'obj14', 'obj15']

    print(f"\n加载数据集...")
    print(f"选择类别: {selected_categories}")

    # 加载数据（每个类别选部分样本）
    X, y, category_names = load_image_dataset(
        data_dir,
        categories=selected_categories,
        samples_per_category=10  # 每个类别选10张
    )

    print(f"数据集大小: {X.shape}")
    print(f"类别数: {len(category_names)}")
    print(f"类别名称: {category_names}")

    # 对比实验
    k_values = [3, 5, 7, 9, 11, 15, 19]
    distance_metrics = ['euclidean', 'manhattan', 'cosine']

    results = experiment_comparison(X, y, k_values, distance_metrics)

    # 寻找最优k值
    best_k, k_results = find_best_k(X, y, distance_metric='euclidean', max_k=15)

    print("\n" + "=" * 60)
    print("实验完成!")
    print("=" * 60)

    return results, best_k


if __name__ == "__main__":
    main()
