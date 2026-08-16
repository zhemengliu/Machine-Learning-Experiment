"""
实验四：朴素贝叶斯分类器决策系统

数据集：网球运动预测
特征：Outlook, Temperature, Humidity, Wind
目标：PlayTennis (Yes/No)

朴素贝叶斯原理：
P(类别|特征) = P(特征|类别) * P(类别) / P(特征)

使用拉普拉斯平滑处理零概率问题
"""

import numpy as np
from collections import defaultdict


class NaiveBayesClassifier:
    """朴素贝叶斯分类器"""

    def __init__(self, alpha=1.0):
        """
        参数:
            alpha: 拉普拉斯平滑参数，默认为1.0
        """
        self.alpha = alpha
        self.class_prior = {}  # P(类别)
        self.feature_probs = {}  # P(特征|类别)
        self.classes = []
        self.feature_values = {}  # 记录每个特征的可能取值

    def fit(self, X, y):
        """
        训练朴素贝叶斯分类器

        参数:
            X: 特征数据，二维列表，每行为一个样本的特征
            y: 标签数据，列表，每个元素为样本的类别
        """
        n_samples = len(y)
        self.classes = list(set(y))

        # 计算类先验概率 P(类别)
        class_counts = defaultdict(int)
        for label in y:
            class_counts[label] += 1

        for c in self.classes:
            self.class_prior[c] = class_counts[c] / n_samples

        # 计算特征条件概率 P(特征|类别)
        n_features = len(X[0]) if X else 0

        # 初始化特征值记录
        for i in range(n_features):
            self.feature_values[i] = set()

        # 统计每个类别下每个特征的取值计数
        feature_counts = {}
        for c in self.classes:
            feature_counts[c] = []
            for i in range(n_features):
                feature_counts[c].append(defaultdict(int))

        for i, sample in enumerate(X):
            label = y[i]
            for j, feature_val in enumerate(sample):
                feature_counts[label][j][feature_val] += 1
                self.feature_values[j].add(feature_val)

        # 计算条件概率（带拉普拉斯平滑）
        self.feature_probs = {}
        for c in self.classes:
            self.feature_probs[c] = []
            for j in range(n_features):
                total = sum(feature_counts[c][j].values())
                n_unique = len(self.feature_values[j])
                probs = {}
                for val in self.feature_values[j]:
                    count = feature_counts[c][j].get(val, 0)
                    probs[val] = (count + self.alpha) / (total + self.alpha * n_unique)
                self.feature_probs[c].append(probs)

        print("朴素贝叶斯分类器训练完成！")
        self._print_model()

    def _print_model(self):
        """打印训练好的模型参数"""
        print("\n=== 模型参数 ===")
        print("类先验概率 P(类别):")
        for c, prob in self.class_prior.items():
            print(f"  P({c}) = {prob:.4f}")

        feature_names = ['Outlook', 'Temperature', 'Humidity', 'Wind']
        print("\n特征条件概率 P(特征|类别):")
        for c in self.classes:
            print(f"\n  类别: {c}")
            for j, feature_name in enumerate(feature_names):
                print(f"    {feature_name}:")
                for val, prob in self.feature_probs[c][j].items():
                    print(f"      P({feature_name}={val}|{c}) = {prob:.4f}")

    def predict(self, X):
        """
        预测样本类别

        参数:
            X: 特征数据，二维列表或一维列表

        返回:
            预测的类别列表或单个类别
        """
        if not isinstance(X[0], (list, tuple)):
            X = [X]

        predictions = []
        for sample in X:
            max_prob = -1
            best_class = None

            for c in self.classes:
                # 计算 P(类别) * P(特征1|类别) * P(特征2|类别) * ...
                prob = self.class_prior[c]
                for j, feature_val in enumerate(sample):
                    # 如果特征值未见过，使用均匀概率
                    if feature_val in self.feature_probs[c][j]:
                        prob *= self.feature_probs[c][j][feature_val]
                    else:
                        n_unique = len(self.feature_values[j])
                        prob *= self.alpha / (sum(self.feature_probs[c][j].values()) * (
                            sum(self.feature_probs[c][j].values()) > 0) + self.alpha * n_unique)

                if prob > max_prob:
                    max_prob = prob
                    best_class = c

            predictions.append(best_class)

        return predictions[0] if len(predictions) == 1 else predictions

    def predict_proba(self, X):
        """
        预测类别概率

        参数:
            X: 特征数据，二维列表或一维列表

        返回:
            概率字典列表或单个概率字典
        """
        if not isinstance(X[0], (list, tuple)):
            X = [X]

        probabilities = []
        for sample in X:
            probs = {}
            total = 0

            for c in self.classes:
                prob = self.class_prior[c]
                for j, feature_val in enumerate(sample):
                    if feature_val in self.feature_probs[c][j]:
                        prob *= self.feature_probs[c][j][feature_val]
                    else:
                        n_unique = len(self.feature_values[j])
                        prob *= self.alpha / (sum(self.feature_probs[c][j].values()) * (
                            sum(self.feature_probs[c][j].values()) > 0) + self.alpha * n_unique)
                probs[c] = prob
                total += prob

            # 归一化
            if total > 0:
                for c in probs:
                    probs[c] /= total

            probabilities.append(probs)

        return probabilities[0] if len(probabilities) == 1 else probabilities


def load_tennis_data():
    """加载网球数据集（来自实验四表格）"""
    # 特征：Outlook, Temperature, Humidity, Wind
    # 目标：PlayTennis
    data = [
        ['Sunny', 'Hot', 'High', 'Weak', 'No'],
        ['Sunny', 'Hot', 'High', 'Strong', 'No'],
        ['Overcast', 'Hot', 'High', 'Weak', 'Yes'],
        ['Rain', 'Mild', 'High', 'Weak', 'Yes'],
        ['Rain', 'Cool', 'Normal', 'Weak', 'Yes'],
        ['Rain', 'Cool', 'Normal', 'Strong', 'No'],
        ['Overcast', 'Cool', 'Normal', 'Strong', 'Yes'],
        ['Sunny', 'Mild', 'High', 'Weak', 'No'],
        ['Sunny', 'Cool', 'Normal', 'Weak', 'Yes'],
        ['Rain', 'Mild', 'Normal', 'Weak', 'Yes'],
        ['Sunny', 'Mild', 'Normal', 'Strong', 'Yes'],
        ['Overcast', 'Mild', 'High', 'Strong', 'Yes'],
        ['Overcast', 'Hot', 'Normal', 'Weak', 'Yes'],
        ['Rain', 'Mild', 'High', 'Strong', 'No'],
    ]

    X = [row[:4] for row in data]
    y = [row[4] for row in data]
    return X, y


def accuracy_score(y_true, y_pred):
    """计算准确率"""
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true)


def main():
    """主函数"""
    print("=" * 60)
    print("实验四：朴素贝叶斯分类器决策系统")
    print("=" * 60)

    # 加载数据集
    print("\n1. 加载网球数据集...")
    X, y = load_tennis_data()
    print(f"数据集大小: {len(X)} 个样本")
    print(f"特征: Outlook, Temperature, Humidity, Wind")
    print(f"目标: PlayTennis (Yes/No)")

    # 创建并训练朴素贝叶斯分类器
    print("\n2. 训练朴素贝叶斯分类器...")
    nb = NaiveBayesClassifier(alpha=1.0)
    nb.fit(X, y)

    # 在训练集上测试
    print("\n3. 在训练集上测试...")
    y_pred = nb.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"训练集准确率: {acc * 100:.2f}%")

    # 打印预测结果
    print("\n预测结果详情:")
    feature_names = ['Outlook', 'Temperature', 'Humidity', 'Wind']
    for i in range(len(X)):
        result = "OK" if y[i] == y_pred[i] else "FAIL"
        print(f"样本{i+1}: {dict(zip(feature_names, X[i]))} -> 预测: {y_pred[i]}, 实际: {y[i]} {result}")

    # 测试新样本
    print("\n4. 测试新样本:")
    test_samples = [
        ['Sunny', 'Hot', 'Normal', 'Weak'],
        ['Rain', 'Mild', 'High', 'Weak'],
        ['Overcast', 'Cool', 'Normal', 'Strong'],
    ]

    for sample in test_samples:
        pred = nb.predict(sample)
        prob = nb.predict_proba(sample)
        print(f"\n输入: {dict(zip(feature_names, sample))}")
        print(f"预测: {pred}")
        print(f"概率: {prob}")

    print("\n" + "=" * 60)
    print("实验完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
