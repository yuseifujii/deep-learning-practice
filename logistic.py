import numpy as np
import matplotlib.pyplot as plt

# 学習パラメータ
alpha = 0.1
n_epochs = 1000
n_samples = 200
n_features = 2

# 意味のある人工データを作成
np.random.seed(42)

# クラス0のデータ（左下の領域）
X0 = np.random.randn(n_samples//2, n_features) + np.array([-2, -2])
y0 = np.zeros(n_samples//2)

# クラス1のデータ（右上の領域）
X1 = np.random.randn(n_samples//2, n_features) + np.array([2, 2])
y1 = np.ones(n_samples//2)

# データを結合
X = np.vstack([X0, X1])
y = np.hstack([y0, y1])

# データをシャッフル
indices = np.random.permutation(n_samples)
X = X[indices]
y = y[indices]

print(f"Dataset created successfully:")
print(f"Samples: {n_samples}, Features: {n_features}")
print(f"Class 0 count: {np.sum(y == 0)}, Class 1 count: {np.sum(y == 1)}")

w = np.zeros(n_features)
b = 0

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 学習開始前の可視化
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.scatter(X[y == 0, 0], X[y == 0, 1], c='red', alpha=0.7, label='Class 0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', alpha=0.7, label='Class 1')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Original Data Distribution')
plt.legend()
plt.grid(True, alpha=0.3)

# 学習
costs = []
for i in range(n_epochs):
    z = np.dot(X, w) + b
    a = sigmoid(z)
    dz = a - y
    dw = np.dot(X.T, dz) / n_samples
    db = np.sum(dz) / n_samples
    w = w - alpha * dw
    b = b - alpha * db
    
    # コスト（損失）を計算して記録
    if i % 100 == 0:
        cost = -np.mean(y * np.log(a + 1e-8) + (1 - y) * np.log(1 - a + 1e-8))
        costs.append(cost)
        if i % 200 == 0:
            print(f"Epoch {i}: Cost = {cost:.4f}")

print(f"\nTraining completed!")
print(f"Final weights: {w}")
print(f"Final bias: {b:.4f}")

# 学習後の予測
final_predictions = sigmoid(np.dot(X, w) + b)
predicted_classes = (final_predictions > 0.5).astype(int)
accuracy = np.mean(predicted_classes == y)
print(f"Accuracy: {accuracy:.3f}")

# 学習過程の可視化
plt.subplot(1, 3, 2)
plt.plot(range(0, n_epochs, 100), costs)
plt.xlabel('Epoch')
plt.ylabel('Cost (Loss)')
plt.title('Training Progress')
plt.grid(True, alpha=0.3)

# 決定境界の可視化
plt.subplot(1, 3, 3)
plt.scatter(X[y == 0, 0], X[y == 0, 1], c='red', alpha=0.7, label='Class 0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', alpha=0.7, label='Class 1')

# 決定境界を描画（w[0]*x1 + w[1]*x2 + b = 0）
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                     np.linspace(y_min, y_max, 100))
mesh_points = np.c_[xx.ravel(), yy.ravel()]
Z = sigmoid(np.dot(mesh_points, w) + b)
Z = Z.reshape(xx.shape)

plt.contour(xx, yy, Z, levels=[0.5], colors='black', linestyles='--', linewidths=2)
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title(f'Training Result (Accuracy: {accuracy:.3f})')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

