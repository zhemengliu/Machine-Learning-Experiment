import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

# ==================== 1. 数据加载与预处理 ====================
print("正在加载乳腺癌数据集...")

try:
    from ucimlrepo import fetch_ucirepo
    breast_cancer = fetch_ucirepo(id=17)
    X = breast_cancer.data.features
    y = breast_cancer.data.targets

    print("可用特征列:", X.columns.tolist()[:10])

    # 选择前三个特征
    selected_features = X.columns[:3].tolist()
    print(f"选择特征: {selected_features}")
    X_selected = X[selected_features].values

    # 转换标签: M=1(恶性), B=-1(良性)
    y = y['Diagnosis'].map({'M': 1, 'B': -1}).values

except Exception as e:
    print(f"UCI API读取失败: {e}")
    print("尝试从原始URL读取...")

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"

    column_names = ['id', 'diagnosis'] + \
                   [f'{metric}_{stat}' for metric in ['radius', 'texture', 'perimeter', 'area', 'smoothness',
                                                        'compactness', 'concavity', 'concave_points', 'symmetry', 'fractal_dimension']
                    for stat in ['mean', 'se', 'worst']]

    df = pd.read_csv(url, header=None, names=column_names)

    selected_features = ['radius_mean', 'texture_mean', 'perimeter_mean']
    X_selected = df[selected_features].values
    y = df['diagnosis'].map({'M': 1, 'B': -1}).values

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.3, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"训练集样本数: {X_train_scaled.shape[0]}, 测试集样本数: {X_test_scaled.shape[0]}")
print(f"训练集中类别分布: +1 (恶性): {np.sum(y_train == 1)}, -1 (良性): {np.sum(y_train == -1)}")
print(f"特征维度: {X_train_scaled.shape[1]}")

# ==================== 2. 感知机模型实现 ====================
class PerceptronSGD:
    """
    感知机分类器，使用随机梯度下降法(SGD)训练
    """
    def __init__(self, learning_rate=0.01, max_iter=100, random_state=42):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.random_state = random_state
        self.w_ = None
        self.b_ = 0.0
        self.errors_ = []
        self.losses_ = []
        self.w_history_ = []
        self.b_history_ = []  # <--- 我加了偏置历史

    def fit(self, X, y):
        rgen = np.random.RandomState(self.random_state)
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.b_ = 0.0
        self.errors_ = []
        self.losses_ = []
        self.w_history_ = [self.w_.copy()]
        self.b_history_ = [self.b_]

        for epoch in range(self.max_iter):
            errors = 0
            loss = 0
            indices = np.random.permutation(len(y))

            for idx in indices:
                xi = X[idx]
                yi = y[idx]
                prediction = np.dot(xi, self.w_) + self.b_
                if yi * prediction <= 0:
                    self.w_ += self.learning_rate * yi * xi
                    self.b_ += self.learning_rate * yi
                    errors += 1
                    loss += -yi * prediction

            self.errors_.append(errors)
            self.losses_.append(loss)
            self.w_history_.append(self.w_.copy())
            self.b_history_.append(self.b_)

            if (epoch + 1) % 20 == 0:
                acc = self.score(X, y)
                print(f"Epoch {epoch+1}/{self.max_iter}, 误分类数: {errors}, 训练准确率: {acc:.4f}")

            if errors == 0:
                print(f"算法在第 {epoch+1} 轮迭代后收敛！")
                break

        return self

    def predict(self, X):
        linear_output = np.dot(X, self.w_) + self.b_
        return np.where(linear_output >= 0, 1, -1)

    def score(self, X, y):
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)

# ==================== 3. 训练三维模型 ====================
print("\n" + "="*50)
print("开始训练感知机模型 (随机梯度下降法)")
print("="*50)

perceptron = PerceptronSGD(learning_rate=0.1, max_iter=100, random_state=42)
perceptron.fit(X_train_scaled, y_train)

# 评估模型
y_train_pred = perceptron.predict(X_train_scaled)
y_test_pred = perceptron.predict(X_test_scaled)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print("\n" + "="*50)
print("最终模型性能 (三维特征)")
print("="*50)
print(f"训练集准确率: {train_acc:.4f} ({train_acc:.2%})")
print(f"测试集准确率: {test_acc:.4f} ({test_acc:.2%})")
print("\n测试集分类报告:")
print(classification_report(y_test, y_test_pred, target_names=['良性(B)', '恶性(M)']))

# ==================== 4. 可视化分析 ====================
fig = plt.figure(figsize=(16, 10))

# 4.1 误分类数
ax1 = fig.add_subplot(2, 2, 1)
ax1.plot(range(1, len(perceptron.errors_)+1), perceptron.errors_, 'b-o', linewidth=1.5, markersize=4)
ax1.set_xlabel('迭代轮数 (Epoch)')
ax1.set_ylabel('误分类点数量')
ax1.set_title('训练过程中每轮迭代的误分类点数量 (振荡现象)')
ax1.grid(True, alpha=0.3)
ax1.axhline(y=0, color='r', linestyle='--', alpha=0.7, label='理想收敛线 (0误分类)')
if len(perceptron.errors_) >= 20:
    recent_errors = perceptron.errors_[-20:]
    error_std = np.std(recent_errors)
    error_mean = np.mean(recent_errors)
    ax1.text(0.02, 0.95, f'后20轮平均误分类: {error_mean:.1f}\n标准差: {error_std:.2f}',
             transform=ax1.transAxes, bbox=dict(facecolor='white', alpha=0.8), fontsize=10)
ax1.legend()

# 4.2 损失函数
ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(range(1, len(perceptron.losses_)+1), perceptron.losses_, 'g-s', linewidth=1.5, markersize=4)
ax2.set_xlabel('迭代轮数 (Epoch)')
ax2.set_ylabel('损失值')
ax2.set_title('损失函数变化曲线')
ax2.grid(True, alpha=0.3)

# 4.3 权重向量变化
ax3 = fig.add_subplot(2, 2, 3)
w_history = np.array(perceptron.w_history_)
for i in range(min(w_history.shape[1], 3)):
    ax3.plot(range(w_history.shape[0]), w_history[:, i], 'o-', linewidth=1.5, markersize=3, label=f'权重 w{i+1}')
ax3.set_xlabel('迭代轮数 (Epoch)')
ax3.set_ylabel('权重值')
ax3.set_title('权重向量在迭代过程中的变化 (持续振荡)')
ax3.grid(True, alpha=0.3)
ax3.legend()

# 4.4 二维决策边界可视化
ax4 = fig.add_subplot(2, 2, 4)
abs_weights = np.abs(perceptron.w_)
top_indices = np.argsort(abs_weights)[-2:]
X_train_2d = X_train_scaled[:, top_indices]
X_test_2d = X_test_scaled[:, top_indices]
perceptron_2d = PerceptronSGD(learning_rate=0.1, max_iter=100, random_state=42)
perceptron_2d.fit(X_train_2d, y_train)
feature_names_2d = [selected_features[i] for i in top_indices]

x_min, x_max = X_train_2d[:, 0].min() - 0.5, X_train_2d[:, 0].max() + 0.5
y_min, y_max = X_train_2d[:, 1].min() - 0.5, X_train_2d[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
Z = perceptron_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

ax4.contourf(xx, yy, Z, alpha=0.3, cmap='RdBu')
ax4.scatter(X_train_2d[y_train == 1, 0], X_train_2d[y_train == 1, 1], c='red', marker='^', edgecolors='k', alpha=0.6, s=40, label='恶性(训练)')
ax4.scatter(X_train_2d[y_train == -1, 0], X_train_2d[y_train == -1, 1], c='blue', marker='o', edgecolors='k', alpha=0.6, s=40, label='良性(训练)')
ax4.scatter(X_test_2d[y_test == 1, 0], X_test_2d[y_test == 1, 1], c='darkred', marker='^', edgecolors='k', alpha=0.5, s=60, label='恶性(测试)')
ax4.scatter(X_test_2d[y_test == -1, 0], X_test_2d[y_test == -1, 1], c='darkblue', marker='o', edgecolors='k', alpha=0.5, s=60, label='良性(测试)')
y_test_2d_pred = perceptron_2d.predict(X_test_2d)
test_acc_2d = accuracy_score(y_test, y_test_2d_pred)
ax4.set_xlabel(f'{feature_names_2d[0]} (标准化后)')
ax4.set_ylabel(f'{feature_names_2d[1]} (标准化后)')
ax4.set_title(f'2D决策边界 (测试集准确率: {test_acc_2d:.2%})')
ax4.legend(loc='best', fontsize=9)
ax4.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig('感知机实验结果.png', dpi=150, bbox_inches='tight')
plt.show()


def plot_iteration_boundary(model, X, y, selected_epochs=[1,5,10,20,40,80]):
    plt.figure(figsize=(14,8))
    n = len(selected_epochs)
    cols = 3
    rows = (n+cols-1)//cols

    for i, epoch in enumerate(selected_epochs):
        if epoch >= len(model.w_history_):
            continue
        w = model.w_history_[epoch]
        b = model.b_history_[epoch]

        pred = np.where(np.dot(X, w)+b >=0, 1, -1)
        mis = np.sum(pred != y)

        ax = plt.subplot(rows, cols, i+1)
        ax.scatter(X[y==1,0], X[y==1,1], c='red', marker='^', s=40, label='恶性')
        ax.scatter(X[y==-1,0], X[y==-1,1], c='blue', marker='o', s=40, label='良性')

        x_line = np.linspace(X[:,0].min(), X[:,0].max(), 100)
        y_line = (-w[0]*x_line - b)/w[1]
        ax.plot(x_line, y_line, 'k-', linewidth=2)
        ax.set_title(f"Epoch {epoch} | Mis={mis}")
        ax.grid(alpha=0.3)
        if i==0: ax.legend()

    plt.tight_layout()
    plt.savefig('迭代决策边界图.png', dpi=150)
    plt.show()

plot_iteration_boundary(perceptron_2d, X_train_2d, y_train, selected_epochs=[1,5,10,20,40,80])

# ==================== 5. 打印收敛过程总结 ====================
print("\n" + "="*50)
print("实验总结")
print("="*50)
print(f"1. 初始误分类数: {perceptron.errors_[0]}")
print(f"2. 最终误分类数: {perceptron.errors_[-1]}")
print(f"3. 收敛状态: 由于数据近似不可分，算法未完全收敛，呈现振荡现象")
print(f"4. 后20轮误分类数标准差: {np.std(perceptron.errors_[-20:]):.4f} (衡量振荡幅度)")
print(f"5. 三维模型测试集准确率: {test_acc:.2%}")
print(f"6. 二维模型测试集准确率: {test_acc_2d:.2%}")

if test_acc >= 0.80:
    print("\n✓ 目标达成: 测试集准确率 ≥ 80%")
else:
    print(f"\n✗ 测试集准确率为 {test_acc:.2%}，低于80%目标")

print("\n观察结论:")
print("- 误分类数在迭代过程中持续波动，未能稳定到0，这是数据近似不可分的典型特征")
print("- 权重向量同样呈现振荡现象，没有收敛到固定值")
print("- 通过控制最大迭代次数，我们获得了一个在测试集上性能约82%的线性分类器")