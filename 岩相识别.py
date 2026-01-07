import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import matplotlib.font_manager as fm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import warnings

warnings.filterwarnings('ignore')

# -------------------------- 1. 字体配置 --------------------------
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
plt.rcParams['axes.unicode_minus'] = False

# 字体检测
try:
    system_fonts = fm.findSystemFonts(fontpaths=None, fontext='ttf')
    available_fonts = []
    for font_path in system_fonts:
        try:
            font_prop = fm.FontProperties(fname=font_path)
            available_fonts.append(font_prop.get_name().lower())
        except:
            continue
    chinese_fonts = ["microsoft yahei", "simhei"]
    used_font = next((f for f in chinese_fonts if f in available_fonts), None)
    if used_font:
        print(f"✅ 使用中文字体: {used_font.replace('microsoft yahei', 'Microsoft YaHei').replace('simhei', 'SimHei')}")
    else:
        print("⚠️ 未找到常用中文字体，图表中文可能显示异常")
except Exception as e:
    print(f"⚠️ 字体检测跳过: {e}")

# -------------------------- 2. 配置与参数 --------------------------
selected_features = ['AC', 'SP', 'CAL', 'LLD', 'LLS', 'GR', 'CNL', 'DEN']
file_to_read = r"E:\YJS\project\小论文\岩相识别论文\zhenye1\溱页1三开_with_interp.xlsx"
output_dir = "data"
os.makedirs(output_dir, exist_ok=True)

# 训练参数
seq_length = 15  # 全局序列长度
batch_size = 16
epochs = 300
learning_rate = 0.0005
weight_decay = 1e-4
patience = 30
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔧 深度学习设备: {device}")

# -------------------------- 3. 数据处理 --------------------------
# 读取数据
try:
    training_samples = pd.read_excel(file_to_read)
except Exception as e:
    print(f"\n❌ 读取Excel失败: {e}")
    exit()

# 数据清洗
before_clean_rows = len(training_samples)
before_clean_indices = set(training_samples.index)
training_samples.dropna(subset=[training_samples.columns[-1]], inplace=True)
after_clean_rows = len(training_samples)
deleted_rows = before_clean_rows - after_clean_rows
deleted_indices = sorted(before_clean_indices - set(training_samples.index))

print(f"\n📊 数据清洗结果:")
print(f"删除标签缺失行数: {deleted_rows}")
if deleted_rows > 0:
    print(f"被删除行索引: {deleted_indices}")
print(f"清洗后剩余样本数: {after_clean_rows}")

# 提取特征与标签
X = training_samples[selected_features].copy().values
y = training_samples.iloc[:, -1].values

# 标签编码
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
n_classes = len(np.unique(y_encoded))
print(f"📌 岩相类别数量: {n_classes}")

# 特征标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 数据集划分
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\n📈 数据集划分:")
print(f"训练集: {len(X_train)} 条 ({len(X_train) / len(X_scaled):.1%})")
print(f"验证集: {len(X_val)} 条 ({len(X_val) / len(X_scaled):.1%})")


# 构建时序序列（形状：(样本数, 序列长度, 特征数)）
def create_sequences(data, labels, seq_length):
    sequences = []
    sequence_labels = []
    for i in range(len(data) - seq_length + 1):
        seq = data[i:i + seq_length]
        label = labels[i + seq_length - 1]
        sequences.append(seq)
        sequence_labels.append(label)
    return np.array(sequences), np.array(sequence_labels)


# 创建时序序列
X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_length)
X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_length)

print(f"\n⏳ 时序序列构建完成:")
print(f"训练序列: {X_train_seq.shape} (样本数, 序列长度, 特征数)")
print(f"验证序列: {X_val_seq.shape}")

# 转换为PyTorch张量（形状：(N, T, F)）
X_train_tensor = torch.FloatTensor(X_train_seq).to(device)
y_train_tensor = torch.LongTensor(y_train_seq).to(device)
X_val_tensor = torch.FloatTensor(X_val_seq).to(device)
y_val_tensor = torch.LongTensor(y_val_seq).to(device)

print(f"🔍 张量形状: {X_train_tensor.shape} (N, T, F)")

# 创建数据加载器
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


# -------------------------- 4. 模型定义（新增KNN-Transformer混合模型）--------------------------
#  LSTM模型
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_classes=n_classes, dropout_rate=0.4):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=1, batch_first=True, bidirectional=False
        )
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        h0 = torch.empty(1, x.size(0), self.lstm.hidden_size).to(device)
        c0 = torch.empty(1, x.size(0), self.lstm.hidden_size).to(device)
        nn.init.xavier_normal_(h0)
        nn.init.xavier_normal_(c0)

        out, _ = self.lstm(x, (h0, c0))
        out = self.batch_norm(out[:, -1, :])
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out


# 4. CNN模型
class CNNModel(nn.Module):
    def __init__(self, input_features, seq_length, num_classes):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv1d(input_features, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.fc1_input_dim = 32 * (seq_length // 2)
        self.fc1 = nn.Linear(self.fc1_input_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (N, F, T)
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# -------------------------- 5. 模型初始化 --------------------------
lstm_model = LSTMModel(input_size=len(selected_features)).to(device)
cnn_model = CNNModel(
    input_features=len(selected_features),
    seq_length=seq_length,
    num_classes=n_classes
).to(device)

# 所有模型集合（包含两种混合模型）
models = {
    'CNN': cnn_model,
    'LSTM': lstm_model
}

# -------------------------- 6. 训练函数 --------------------------
def train_model(model_name, model, train_loader, val_loader, criterion, optimizer, epochs, patience):
    best_val_acc = 0.0
    counter = 0
    best_model_path = f"{output_dir}/{model_name}_best.pth"

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)  # 混合模型的内部处理已在forward中实现
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # 计算指标
        train_loss_avg = train_loss / len(train_loader.dataset)
        val_loss_avg = val_loss / len(val_loader.dataset)
        val_acc = accuracy_score(all_labels, all_preds) * 100

        # 早停机制
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"  早停触发：验证准确率连续{patience}轮未提升")
                break

        # 打印进度（每20轮）
        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} - 训练损失: {train_loss_avg:.4f} - 验证损失: {val_loss_avg:.4f} - 验证准确率: {val_acc:.2f}%")

    return best_val_acc, best_model_path


# -------------------------- 7. 模型训练与评估 --------------------------
all_predictions = {}
feature_importances = {}
model_accuracies = {}

#  训练深度学习模型（含两种混合模型）
print(f"\n--- 🚀 深度学习模型训练 ---")
deep_models = {
    'CNN': cnn_model,
    'LSTM': lstm_model,
}

for name, model in deep_models.items():
    print(f"\n正在处理模型: {name}")
    try:
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        print(f"  开始训练，共{epochs}个epoch...")
        best_acc, best_model_path = train_model(
            model_name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            epochs=epochs,
            patience=patience
        )

        model_accuracies[name] = best_acc
        print(f"  ✅ 最佳验证集准确率: {best_acc:.2f}%")

        # 全量预测
        model.load_state_dict(torch.load(best_model_path))
        model.eval()
        with torch.no_grad():
            # 生成全量数据序列
            def create_full_sequences(data, seq_length):
                sequences = []
                padding = np.zeros((seq_length - 1, data.shape[1]))
                data_padded = np.vstack((padding, data))
                for i in range(len(data)):
                    seq = data_padded[i:i + seq_length]
                    sequences.append(seq)
                return torch.FloatTensor(sequences).to(device)

            X_full_tensor = create_full_sequences(X_scaled, seq_length)
            full_outputs = model(X_full_tensor)
            _, full_preds = torch.max(full_outputs, 1)
            all_predictions[name] = full_preds.cpu().numpy()

        feature_importances[name] = None
    except Exception as e:
        print(f"  ❌ 错误: {name} 训练失败: {e}")
        model_accuracies[name] = np.nan
        all_predictions[name] = np.full(len(X_scaled), np.nan)
        feature_importances[name] = None

# -------------------------- 8. 结果可视化与保存 --------------------------
# 1. 模型准确率排名
print(f"\n--- 📊 模型验证集准确率排名 ---")
sorted_accuracies = sorted(model_accuracies.items(), key=lambda x: x[1], reverse=True)
for i, (name, acc) in enumerate(sorted_accuracies, 1):
    if not np.isnan(acc):
        print(f"{i}. {name}: {acc:.2f}%")
    else:
        print(f"{i}. {name}: 训练失败")

# 2. 特征重要性图
print(f"\n--- 📊 生成特征重要性图 ---")

for name, importances in feature_importances.items():
    if importances is not None:
        sorted_idx = np.argsort(importances)[::-1]
        sorted_features = [selected_features[i] for i in sorted_idx]
        sorted_importance = importances[sorted_idx]

        plt.figure(figsize=(10, 6))
        bars = plt.bar(range(len(sorted_features)), sorted_importance, color='#2E86AB', alpha=0.8)

        plt.xticks(range(len(sorted_features)), sorted_features, rotation=45, ha='right', fontsize=10)
        plt.title(f'{name} 特征重要性', fontsize=12, pad=20)
        plt.xlabel('测井曲线', fontsize=10, labelpad=10)
        plt.ylabel('重要性得分', fontsize=10, labelpad=10)
        plt.grid(axis='y', alpha=0.3)

        # 添加数值标签
        for bar, score in zip(bars, sorted_importance):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height + 0.005,
                     f'{score:.3f}', ha='center', va='bottom', fontsize=8)

        img_path = os.path.join(output_dir, f"{name}_feature_importance.png")
        plt.savefig(img_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✅ 已保存至: {img_path}")

# 3. 保存预测结果
final_results = training_samples.copy()
for name, preds in all_predictions.items():
    try:
        if not np.isnan(preds).all():
            valid_preds = preds[~np.isnan(preds)].astype(int)
            decoded = label_encoder.inverse_transform(valid_preds)
            result = np.full(len(preds), np.nan, dtype=object)
            result[~np.isnan(preds)] = decoded
            final_results[f'预测_{name}'] = result
        else:
            final_results[f'预测_{name}'] = np.nan
    except Exception as e:
        print(f"  ⚠️ {name} 预测结果解码警告: {e}")
        final_results[f'预测_{name}'] = np.nan

# 保存到Excel
output_excel_path = os.path.join(output_dir, "岩相识别_所有模型预测结果.xlsx")
try:
    final_results.to_excel(output_excel_path, index=False)
    print(f"\n--- 📁 结果保存完成 ---")
    print(f"✅ 所有数据预测结果已保存至: {output_excel_path}")
    print(f"结果包含列数: {len(final_results.columns)} 列")

    # 预览关键列（包含两种混合模型）
    preview_cols = ['DEPTH', 'interpretion', 'Predict_Random_Forest', 'Predict_KNN', 'Predict_RF_Transformer',
                    'Predict_KNN_Transformer']
    print(f"\n前5行结果预览:")
    print(final_results[preview_cols].head())

except Exception as e:
    print(f"\n❌ 保存Excel失败: {e}")

print(f"\n--- 🎉 程序执行完成 ---")
