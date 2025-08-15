import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# CSVファイルからデータを読み込み
print("Loading data...")
data = pd.read_csv('student_data.csv')
print("Data shape:", data.shape)
print("First 5 rows of data:")
print(data.head())

# 特徴量とターゲットを分離
X = data[['study_hours', 'practice_problems']].values
y = data['passed'].values

print(f"\nFeature shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Passed: {np.sum(y == 1)}, Failed: {np.sum(y == 0)}")

# 特徴量を正規化（標準化）
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X_normalized = (X - X_mean) / X_std

print(f"\nFeature ranges before normalization:")
print(f"Study hours: {X[:, 0].min():.1f} - {X[:, 0].max():.1f}")
print(f"Practice problems: {X[:, 1].min():.0f} - {X[:, 1].max():.0f}")

# 学習パラメータ
alpha = 0.1
n_epochs = 1000
n_samples, n_features = X_normalized.shape

# 重みとバイアスの初期化
w = np.zeros(n_features)
b = 0

def sigmoid(z):
    # オーバーフローを防ぐ
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

# 学習開始前の可視化
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.scatter(X[y == 0, 0], X[y == 0, 1], c='red', alpha=0.7, label='Failed (0)', s=50)
plt.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', alpha=0.7, label='Passed (1)', s=50)
plt.xlabel('Study Hours')
plt.ylabel('Practice Problems')
plt.title('Original Data Distribution')
plt.legend()
plt.grid(True, alpha=0.3)

# 学習
print(f"\nStarting training...")
costs = []
for i in range(n_epochs):
    z = np.dot(X_normalized, w) + b
    a = sigmoid(z)
    dz = a - y
    dw = np.dot(X_normalized.T, dz) / n_samples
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
final_predictions = sigmoid(np.dot(X_normalized, w) + b)
predicted_classes = (final_predictions > 0.5).astype(int)
accuracy = np.mean(predicted_classes == y)
print(f"Accuracy: {accuracy:.3f}")

# 間違った予測を確認
wrong_predictions = np.where(predicted_classes != y)[0]
if len(wrong_predictions) > 0:
    print(f"\nIncorrect predictions ({len(wrong_predictions)} cases):")
    for idx in wrong_predictions:
        print(f"  Sample {idx}: Study={X[idx, 0]:.1f}h, Practice={X[idx, 1]:.0f} problems, Actual={y[idx]}, Predicted={predicted_classes[idx]} (prob={final_predictions[idx]:.3f})")

# 学習過程の可視化
plt.subplot(1, 3, 2)
plt.plot(range(0, n_epochs, 100), costs, 'b-', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Cost (Loss)')
plt.title('Training Progress')
plt.grid(True, alpha=0.3)

# 決定境界の可視化（正規化されたデータで）
plt.subplot(1, 3, 3)
plt.scatter(X[y == 0, 0], X[y == 0, 1], c='red', alpha=0.7, label='Failed (0)', s=50)
plt.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', alpha=0.7, label='Passed (1)', s=50)

# 決定境界を元のスケールで描画
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 5, X[:, 1].max() + 5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                     np.linspace(y_min, y_max, 100))
mesh_points = np.c_[xx.ravel(), yy.ravel()]
# 正規化してから予測
mesh_points_normalized = (mesh_points - X_mean) / X_std
Z = sigmoid(np.dot(mesh_points_normalized, w) + b)
Z = Z.reshape(xx.shape)

plt.contour(xx, yy, Z, levels=[0.5], colors='black', linestyles='--', linewidths=2)
plt.colorbar(plt.contourf(xx, yy, Z, levels=20, alpha=0.3, cmap='RdYlBu'))
plt.xlabel('Study Hours')
plt.ylabel('Practice Problems')
plt.title(f'Training Result (Accuracy: {accuracy:.3f})')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 新しいデータで予測してみる
print(f"\nPrediction on new data:")
new_data = np.array([[4.0, 30], [2.0, 15], [6.0, 50]])
new_data_normalized = (new_data - X_mean) / X_std
new_predictions = sigmoid(np.dot(new_data_normalized, w) + b)

for i, (hours, problems) in enumerate(new_data):
    prob = new_predictions[i]
    prediction = "Pass" if prob > 0.5 else "Fail"
    print(f"  Study={hours}h, Practice={problems} problems → {prediction} (prob: {prob:.3f})")
