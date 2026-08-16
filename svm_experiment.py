import numpy as np
import matplotlib.pyplot as plt

# 设置 matplotlib 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用于正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
from sklearn.datasets import make_moons, make_circles
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def generate_datasets():
    """生成双月和双环数据集"""
    # 双月数据集
    X_moons, y_moons = make_moons(n_samples=1000, noise=0.1, random_state=42)
    
    # 双环数据集
    X_circles, y_circles = make_circles(n_samples=1000, noise=0.05, factor=0.6, random_state=42)
    
    return X_moons, y_moons, X_circles, y_circles


def plot_dataset(X, y, title, save_path=None):
    """绘制数据集散点图"""
    plt.figure(figsize=(8, 6))
    plt.scatter(X[y == 0][:, 0], X[y == 0][:, 1], c='red', label='Class 0', s=30, edgecolor='k')
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], c='blue', label='Class 1', s=30, edgecolor='k')
    plt.title(title, fontsize=14)
    plt.xlabel('X1', fontsize=12)
    plt.ylabel('X2', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    plt.show()


def plot_decision_boundary(X, y, model, title, save_path=None):
    """绘制决策边界"""
    # 设置网格
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    
    # 预测网格点
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # 绘制决策边界和样本点
    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdBu')
    plt.scatter(X[y == 0][:, 0], X[y == 0][:, 1], c='red', label='Class 0', s=30, edgecolor='k')
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], c='blue', label='Class 1', s=30, edgecolor='k')
    plt.title(title, fontsize=14)
    plt.xlabel('X1', fontsize=12)
    plt.ylabel('X2', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    plt.show()


def compare_kernels(X, y, dataset_name):
    """比较不同核函数的效果"""
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    # 定义不同的核函数
    kernels = {
        'linear': {'kernel': 'linear', 'C': 1.0},
        'poly': {'kernel': 'poly', 'degree': 3, 'C': 1.0},
        'rbf': {'kernel': 'rbf', 'gamma': 'scale', 'C': 1.0},
        'sigmoid': {'kernel': 'sigmoid', 'gamma': 'scale', 'C': 1.0}
    }
    
    results = []
    
    print(f"\n{'='*60}")
    print(f"{dataset_name}数据集 - 不同核函数对比")
    print(f"{'='*60}")
    
    for name, params in kernels.items():
        # 训练 SVM
        model = SVC(**params)
        model.fit(X_train, y_train)
        
        # 预测
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # 计算准确率
        acc_train = accuracy_score(y_train, y_pred_train)
        acc_test = accuracy_score(y_test, y_pred_test)
        
        results.append({
            'kernel': name,
            'acc_train': acc_train,
            'acc_test': acc_test,
            'model': model
        })
        
        print(f"\n核函数：{name}")
        print(f"  训练集准确率：{acc_train:.4f}")
        print(f"  测试集准确率：{acc_test:.4f}")
        print(f"  支持向量数：{model.n_support_.sum()}")
    
    # 找出最佳核函数
    best = max(results, key=lambda x: x['acc_test'])
    print(f"\n最佳核函数：{best['kernel']} (测试准确率：{best['acc_test']:.4f})")
    
    return results


def main():
    """主函数"""
    print("="*60)
    print("实验五：非线性 SVM 与核函数")
    print("="*60)
    
    # 生成数据集
    print("\n1. 生成数据集...")
    X_moons, y_moons, X_circles, y_circles = generate_datasets()
    print(f"双月数据集：{X_moons.shape[0]} 个样本")
    print(f"双环数据集：{X_circles.shape[0]} 个样本")
    
    # 可视化数据集
    print("\n2. 可视化数据集...")
    plot_dataset(X_moons, y_moons, '双月数据集 (Moons)', 'moons_dataset.png')
    plot_dataset(X_circles, y_circles, '双环数据集 (Circles)', 'circles_dataset.png')
    
    # 比较不同核函数
    print("\n3. 比较不同核函数...")
    moons_results = compare_kernels(X_moons, y_moons, '双月')
    circles_results = compare_kernels(X_circles, y_circles, '双环')
    
    # 绘制最佳模型的决策边界
    print("\n4. 绘制决策边界...")
    
    # 双月数据集 - RBF 核
    best_moons = max(moons_results, key=lambda x: x['acc_test'])
    plot_decision_boundary(
        X_moons, y_moons, best_moons['model'],
        f'双月数据集 - {best_moons["kernel"]}核 (准确率：{best_moons["acc_test"]:.4f})',
        'moons_decision.png'
    )
    
    # 双环数据集 - RBF 核
    best_circles = max(circles_results, key=lambda x: x['acc_test'])
    plot_decision_boundary(
        X_circles, y_circles, best_circles['model'],
        f'双环数据集 - {best_circles["kernel"]}核 (准确率：{best_circles["acc_test"]:.4f})',
        'circles_decision.png'
    )
    
    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)
    
    return moons_results, circles_results


if __name__ == "__main__":
    main()
