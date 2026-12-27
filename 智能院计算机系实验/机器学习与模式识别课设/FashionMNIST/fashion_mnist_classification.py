import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from collections import Counter
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks

warnings.filterwarnings('ignore')

# 设置中文字体（Windows 系统使用 Microsoft YaHei）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 自动检测可用中文字体作为备选
for font_name in ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'WenQuanYi Micro Hei']:
    for f in fm.findSystemFonts():
        if font_name.lower().replace(' ', '') in os.path.basename(f).lower().replace(' ', ''):
            plt.rcParams['font.family'] = fm.FontProperties(fname=f).get_name()
            break
    else:
        continue
    break
else:
    plt.rcParams['font.family'] = 'sans-serif'

# 随机种子，保证结果可复现
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 输出目录
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
REAL_IMAGE_DIR = os.path.join(OUTPUT_DIR, 'real_images')
MODEL_DIR = os.path.join(OUTPUT_DIR, 'saved_models')
os.makedirs(MODEL_DIR, exist_ok=True)

# 类别名称（Fashion-MNIST 10 类）
CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]
CLASS_NAMES_CN = [
    'T恤/上衣', '裤子', '套头衫', '连衣裙', '外套',
    '凉鞋', '衬衫', '运动鞋', '包', '短靴'
]

print("=" * 70)
print("Fashion-MNIST 图像分类实验")
print("=" * 70)
print(f"TensorFlow 版本: {tf.__version__}")
print(f"GPU 可用: {tf.config.list_physical_devices('GPU')}")
print(f"输出目录: {OUTPUT_DIR}")
print("=" * 70)

def load_and_preprocess_data():

    print("\n[1] 数据读取与预处理")
    print("-" * 50)

    # 加载数据集
    (x_train_full, y_train_full), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    print(f"原始训练集大小: {x_train_full.shape}  (样本数: {len(x_train_full)})")
    print(f"原始测试集大小: {x_test.shape}    (样本数: {len(x_test)})")
    print(f"图像尺寸: {x_train_full.shape[1]}×{x_train_full.shape[2]}  通道数: 1 (灰度)")
    print(f"像素值范围: [{x_train_full.min()}, {x_train_full.max()}]")

    # 归一化到 [0, 1]
    x_train_full = x_train_full.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    print(f"归一化后像素范围: [{x_train_full.min():.2f}, {x_train_full.max():.2f}]")

    # 从训练集中划分验证集 (50k train / 10k val)
    from sklearn.model_selection import train_test_split
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_full, test_size=10000/60000,
        random_state=SEED, stratify=y_train_full
    )
    print(f"训练集: {x_train.shape[0]} 样本")
    print(f"验证集: {x_val.shape[0]} 样本")
    print(f"测试集: {x_test.shape[0]} 样本")

    # 为 CNN 添加通道维度 (28, 28) → (28, 28, 1)
    x_train_cnn = x_train[..., np.newaxis]
    x_val_cnn = x_val[..., np.newaxis]
    x_test_cnn = x_test[..., np.newaxis]

    # MLP 需要展平 (28, 28) → (784,)
    x_train_flat = x_train.reshape(x_train.shape[0], -1)
    x_val_flat = x_val.reshape(x_val.shape[0], -1)
    x_test_flat = x_test.reshape(x_test.shape[0], -1)

    # 类别分布统计
    train_dist = Counter(y_train)
    val_dist = Counter(y_val)
    test_dist = Counter(y_test)

    print(f"\n  各类别样本数量统计:")
    print(f"{'类别':<12} {'训练集':<8} {'验证集':<8} {'测试集':<8}")
    print(f"{'-'*40}")
    for i in range(10):
        print(f"{CLASS_NAMES_CN[i]:<10} {train_dist[i]:<8} {val_dist[i]:<8} {test_dist[i]:<8}")

    return {
        'x_train': x_train, 'y_train': y_train,
        'x_val': x_val, 'y_val': y_val,
        'x_test': x_test, 'y_test': y_test,
        'x_train_cnn': x_train_cnn, 'x_val_cnn': x_val_cnn, 'x_test_cnn': x_test_cnn,
        'x_train_flat': x_train_flat, 'x_val_flat': x_val_flat, 'x_test_flat': x_test_flat,
        'train_dist': train_dist, 'val_dist': val_dist, 'test_dist': test_dist,
    }

def exploratory_data_analysis(data):

    print("\n[2] 探索性数据分析 (EDA)")
    print("-" * 50)

    x_train = data['x_train']
    y_train = data['y_train']
    train_dist = data['train_dist']

    #图表1: 每类样本图像展示
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    fig.suptitle('Fashion-MNIST 各类别样本展示', fontsize=16, fontweight='bold', y=1.02)

    for i in range(10):
        ax = axes[i // 5, i % 5]
        idx = np.where(y_train == i)[0][0]  # 取该类的第一个样本
        ax.imshow(x_train[idx], cmap='gray')
        ax.set_title(f'{CLASS_NAMES_CN[i]}\n({CLASS_NAMES[i]})', fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig1_class_samples.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("图1 已保存: fig1_class_samples.png (各类别样本展示)")

    #图表2: 类别分布柱状图
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, dist, title in zip(
        axes,
        [data['train_dist'], data['val_dist'], data['test_dist']],
        ['训练集', '验证集', '测试集']
    ):
        classes = list(range(10))
        counts = [dist[i] for i in classes]
        colors = plt.cm.tab10(np.arange(10))
        ax.bar(classes, counts, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_title(f'{title} 类别分布', fontsize=13, fontweight='bold')
        ax.set_xlabel('类别编号')
        ax.set_ylabel('样本数量')
        ax.set_xticks(classes)
        ax.set_xticklabels([f'{i}' for i in classes], fontsize=8)
        # 添加数值标签
        for j, c in enumerate(counts):
            ax.text(j, c + 5, str(c), ha='center', fontsize=8)

    fig.suptitle('Fashion-MNIST 数据集类别分布', fontsize=15, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig2_class_distribution.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("图2 已保存: fig2_class_distribution.png (类别分布)")

    #图表3: 像素强度分布
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 3a: 全局像素强度直方图
    axes[0].hist(x_train.flatten(), bins=100, color='steelblue', edgecolor='white', alpha=0.8)
    axes[0].set_title('训练集像素强度分布 (归一化后)', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('像素值')
    axes[0].set_ylabel('频次')
    axes[0].axvline(x=0.0, color='red', linestyle='--', alpha=0.5, label='背景')
    axes[0].axvline(x=1.0, color='green', linestyle='--', alpha=0.5, label='前景')
    axes[0].legend()

    # 3b: 各类别平均图像
    mean_images = np.zeros((10, 28, 28))
    for i in range(10):
        mean_images[i] = x_train[y_train == i].mean(axis=0)

    axes[1].imshow(np.hstack([mean_images[i] for i in range(10)]), cmap='viridis', aspect='auto')
    axes[1].set_title('各类别平均图像 (水平拼接)', fontsize=13, fontweight='bold')
    axes[1].set_xlabel(f'各类别: {" | ".join([CLASS_NAMES_CN[i][:2] for i in range(10)])}', fontsize=7)
    axes[1].set_yticks([])

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig3_pixel_analysis.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("图3 已保存: fig3_pixel_analysis.png (像素强度分析)")

    #图表4: 特征相关性热力图（采样）
    # 从每个类别取少量样本，计算像素位置的平均相关性
    sample_size = 200
    indices = np.concatenate([np.where(y_train == i)[0][:sample_size//10] for i in range(10)])
    sampled = x_train[indices].reshape(len(indices), -1)

    # 降采样到 7x7 以便可视化
    reduced = sampled.reshape(len(indices), 28, 28)
    reduced = reduced.reshape(len(indices), 4, 7, 4, 7).mean(axis=(2, 4))  # 降采样到 7x7
    reduced = reduced.reshape(len(indices), -1)

    corr = np.corrcoef(reduced.T)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap='RdBu_r', center=0, ax=ax,
                xticklabels=False, yticklabels=False,
                vmin=-1, vmax=1, square=True, cbar_kws={'shrink': 0.8})
    ax.set_title('像素区域相关性热力图 (降采样至 7×7)', fontsize=14, fontweight='bold')
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig4_correlation_heatmap.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("图4 已保存: fig4_correlation_heatmap.png (特征相关性热力图)")

    print("EDA 完成 (共生成 4 个图表，满足 ≥3 要求)")

def create_mlp(input_shape=784, num_classes=10):

    model = models.Sequential([
        layers.Input(shape=(input_shape,)),
        layers.Dense(512, activation='relu', name='dense_512'),
        layers.Dropout(0.3, name='dropout_1'),
        layers.Dense(256, activation='relu', name='dense_256'),
        layers.Dropout(0.3, name='dropout_2'),
        layers.Dense(128, activation='relu', name='dense_128'),
        layers.Dropout(0.3, name='dropout_3'),
        layers.Dense(num_classes, activation='softmax', name='output'),
    ], name='MLP')
    return model

def create_basic_cnn(input_shape=(28, 28, 1), num_classes=10):

    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1_32'),
        layers.MaxPooling2D((2, 2), name='pool1'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2_64'),
        layers.MaxPooling2D((2, 2), name='pool2'),
        layers.Flatten(name='flatten'),
        layers.Dense(128, activation='relu', name='dense_128'),
        layers.Dropout(0.4, name='dropout'),
        layers.Dense(num_classes, activation='softmax', name='output'),
    ], name='BasicCNN')
    return model

def create_improved_cnn(input_shape=(28, 28, 1), num_classes=10):

    inputs = layers.Input(shape=input_shape, name='input')

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding='same', name='conv1_32')(inputs)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.Activation('relu', name='relu1')(x)
    x = layers.Conv2D(32, (3, 3), padding='same', name='conv2_32')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.Activation('relu', name='relu2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool1')(x)
    x = layers.Dropout(0.25, name='dropout1')(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding='same', name='conv3_64')(x)
    x = layers.BatchNormalization(name='bn3')(x)
    x = layers.Activation('relu', name='relu3')(x)
    x = layers.Conv2D(64, (3, 3), padding='same', name='conv4_64')(x)
    x = layers.BatchNormalization(name='bn4')(x)
    x = layers.Activation('relu', name='relu4')(x)
    x = layers.MaxPooling2D((2, 2), name='pool2')(x)
    x = layers.Dropout(0.25, name='dropout2')(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding='same', name='conv5_128')(x)
    x = layers.BatchNormalization(name='bn5')(x)
    x = layers.Activation('relu', name='relu5')(x)
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)

    # Classifier
    x = layers.Dense(256, activation='relu', name='dense_256')(x)
    x = layers.Dropout(0.5, name='dropout3')(x)
    x = layers.Dense(128, activation='relu', name='dense_128')(x)
    x = layers.Dropout(0.3, name='dropout4')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)

    model = models.Model(inputs=inputs, outputs=outputs, name='ImprovedCNN')
    return model

def train_model(model, x_train, y_train, x_val, y_val,
                learning_rate=0.001, batch_size=128, epochs=30,
                model_name='model', use_data_augmentation=False):

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 回调
    cb_list = [
        callbacks.EarlyStopping(
            monitor='val_loss', patience=8, restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
    ]

    print(f"\n{'='*60}")
    print(f"训练模型: {model_name}")
    print(f"学习率: {learning_rate}  |  批量大小: {batch_size}  |  最大Epoch: {epochs}")
    print(f"数据增强: {use_data_augmentation}")
    print(f"可训练参数: {model.count_params():,}")
    print(f"{'='*60}")

    if use_data_augmentation:
        # 数据增强流水线
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rotation_range=10,          # 随机旋转 ±10°
            width_shift_range=0.1,      # 水平平移
            height_shift_range=0.1,     # 垂直平移
            zoom_range=0.1,             # 随机缩放
            horizontal_flip=True,       # 水平翻转
            fill_mode='nearest',
        )
        datagen.fit(x_train)
        train_generator = datagen.flow(x_train, y_train, batch_size=batch_size)
        history = model.fit(
            train_generator,
            validation_data=(x_val, y_val),
            epochs=epochs,
            steps_per_epoch=len(x_train) // batch_size,
            callbacks=cb_list,
            verbose=1,
        )
    else:
        history = model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=cb_list,
            verbose=1,
        )

    return history

def plot_training_curves(histories, labels, filename):

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

    for history, label, color in zip(histories, labels, colors):
        epochs = range(1, len(history.history['loss']) + 1)

        # Loss 曲线
        axes[0].plot(epochs, history.history['loss'], '-', color=color, linewidth=2,label=f'{label} - 训练')
        axes[0].plot(epochs, history.history['val_loss'], '--', color=color, linewidth=2,label=f'{label} - 验证')

        # Accuracy 曲线
        axes[1].plot(epochs, history.history['accuracy'], '-', color=color, linewidth=2,label=f'{label} - 训练')
        axes[1].plot(epochs, history.history['val_accuracy'], '--', color=color, linewidth=2,label=f'{label} - 验证')

    for ax, ylabel, title in zip(
        axes,
        ['Loss', 'Accuracy'],
        ['训练/验证 Loss 曲线', '训练/验证 Accuracy 曲线']
    ):
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=9, loc='best')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"训练曲线已保存: {filename}")

def evaluate_model(model, x_test, y_test, model_name):

    print(f"\n{'='*60}")
    print(f"模型评估: {model_name}")
    print(f"{'='*60}")

    # 预测
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 计算指标
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}  (weighted)")
    print(f"Recall   : {rec:.4f}  (weighted)")
    print(f"F1-score : {f1:.4f}  (weighted)")

    # 详细分类报告
    print(f"\n  详细分类报告:")
    print(classification_report(
        y_test, y_pred,
        target_names=[f'{CLASS_NAMES_CN[i]}({i})' for i in range(10)],
        digits=4
    ))

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=CLASS_NAMES_CN,
                yticklabels=CLASS_NAMES_CN,
                square=True, cbar_kws={'shrink': 0.8})
    ax.set_xlabel('预测类别', fontsize=12)
    ax.set_ylabel('真实类别', fontsize=12)
    ax.set_title(f'混淆矩阵 - {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f'cm_{model_name}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"混淆矩阵已保存: cm_{model_name}.png")

    return {
        'model_name': model_name,
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        'y_pred': y_pred, 'y_pred_probs': y_pred_probs,
        'confusion_matrix': cm,
    }

def analyze_misclassified(model, x_test, y_test, model_name, num_samples=8):

    print(f"\n[错误样本分析] {model_name}")

    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 找出所有错误样本索引
    misclassified_idx = np.where(y_pred != y_test)[0]
    print(f"总测试样本: {len(y_test)}")
    print(f"错误样本数: {len(misclassified_idx)}")
    print(f"错误率: {len(misclassified_idx)/len(y_test)*100:.2f}%")

    # 为每个错误样本计算置信度（预测概率最大值）
    confidences = np.max(y_pred_probs[misclassified_idx], axis=1)
    # 按置信度排序（取置信度最高的，即模型最"自信"地出错的样本）
    sorted_idx = misclassified_idx[np.argsort(confidences)[::-1]]

    # 展示前 num_samples 个错误样本
    n_display = min(num_samples, len(sorted_idx))
    fig, axes = plt.subplots(2, (n_display + 1) // 2, figsize=(14, 7))
    axes = axes.flatten() if n_display > 2 else ([axes] if n_display == 1 else axes)

    for i in range(n_display):
        idx = sorted_idx[i]
        true_label = y_test[idx]
        pred_label = y_pred[idx]
        confidence = confidences[np.argsort(confidences)[::-1]][i]

        ax = axes[i]
        # 如果 x_test 是展平的（784维），需要先 reshape
        if len(x_test[idx].shape) == 1:  # 如果是1D数组
            image = x_test[idx].reshape(28, 28)
        else:  # 如果已经是2D或3D数组
            image = x_test[idx]

        ax.imshow(image.squeeze(), cmap='gray')

        ax.set_title(
            f'真实: {CLASS_NAMES_CN[true_label]}\n'
            f'预测: {CLASS_NAMES_CN[pred_label]} (置信度:{confidence:.2%})',
            fontsize=9, color='red'
        )
        ax.axis('off')

    # 隐藏多余的子图
    for i in range(n_display, len(axes)):
        axes[i].axis('off')

    fig.suptitle(f'错误样本分析 - {model_name} (共 {len(misclassified_idx)} 个错误)',fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f'misclassified_{model_name}.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"错误样本图已保存: misclassified_{model_name}.png")

    # 分析哪些类别之间容易混淆
    print(f"\n  常见混淆对 (Top-5):")
    confusion_pairs = []
    for idx in misclassified_idx:
        confusion_pairs.append((y_test[idx], y_pred[idx]))

    pair_counts = Counter(confusion_pairs)
    for (true_c, pred_c), count in pair_counts.most_common(5):
        print(f"  {CLASS_NAMES_CN[true_c]} → 误判为 {CLASS_NAMES_CN[pred_c]}: {count} 次")

    return misclassified_idx

def hyperparameter_experiment(x_train, y_train, x_val, y_val, x_test, y_test):

    print(f"\n{'='*60}")
    print("[超参数对比实验] 不同学习率对 CNN 性能影响")
    print(f"{'='*60}")

    learning_rates = [0.01, 0.001, 0.0001]
    lr_histories = []
    lr_results = []

    for lr in learning_rates:
        print(f"\n--- 学习率: {lr}")
        tf.random.set_seed(SEED)
        model = create_basic_cnn()
        history = train_model(
            model, x_train, y_train, x_val, y_val,
            learning_rate=lr, batch_size=128, epochs=25,
            model_name=f'BasicCNN_lr{lr}',
            use_data_augmentation=False,
        )
        lr_histories.append(history)

        # 评估
        result = evaluate_model(model, x_test, y_test, f'BasicCNN_lr{lr}')
        result['learning_rate'] = lr
        lr_results.append(result)

    #可视化对比
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#E63946', '#457B9D', '#2A9D8F']

    for history, lr, color in zip(lr_histories, learning_rates, colors):
        epochs = range(1, len(history.history['loss']) + 1)
        axes[0].plot(epochs, history.history['val_loss'], 'o-', color=color,markersize=4, linewidth=1.5, label=f'lr={lr}')
        axes[1].plot(epochs, history.history['val_accuracy'], 'o-', color=color,markersize=4, linewidth=1.5, label=f'lr={lr}')

    for ax, ylabel, title in zip(
        axes,
        ['验证 Loss', '验证 Accuracy'],
        ['不同学习率 — 验证 Loss 对比', '不同学习率 — 验证 Accuracy 对比']
    ):
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_hyperparam_lr_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("超参数对比图已保存: fig_hyperparam_lr_comparison.png")

    # 打印对比表
    print(f"\n  学习率对比汇总:")
    print(f"{'学习率':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-score':<10}")
    print(f"{'-'*50}")
    for r in lr_results:
        print(f"{r['learning_rate']:<10} {r['accuracy']:<10.4f} {r['precision']:<10.4f} "f"{r['recall']:<10.4f} {r['f1']:<10.4f}")

    return lr_results

def test_real_images(model, model_name):

    print(f"\n[真实图像测试] 模型: {model_name}")

    if not os.path.exists(REAL_IMAGE_DIR):
        os.makedirs(REAL_IMAGE_DIR)
        print(f"已创建 real_images/ 文件夹: {REAL_IMAGE_DIR}")
        return

    image_files = [f for f in os.listdir(REAL_IMAGE_DIR)if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

    if not image_files:
        print(f"real_images/ 文件夹为空。")
        print(f"请将真实服饰图片放入该文件夹后重新运行此函数。")
        print(f"注意: 图片将被转换为 28×28 灰度图以适配 Fashion-MNIST 格式。")
        return

    print(f"找到 {len(image_files)} 张真实图像")
    fig, axes = plt.subplots(2, (len(image_files) + 1) // 2,figsize=(12, 6))
    if len(image_files) <= 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, img_file in enumerate(image_files):
        img_path = os.path.join(REAL_IMAGE_DIR, img_file)

        # 读取图像
        img = tf.keras.preprocessing.image.load_img(
            img_path, color_mode='grayscale', target_size=(28, 28)
        )
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = img_array.astype('float32') / 255.0

        # Fashion-MNIST 图像是白底黑字(暗背景亮前景)
        # 真实照片通常是亮背景暗前景，需要反转
        # 根据平均像素值判断是否需要反转
        if img_array.mean() > 0.5:
            img_array = 1.0 - img_array  # 反转颜色

        # 预测
        if len(model.input_shape) == 2:  # MLP: (None, 784)
            img_input = img_array.reshape(1, -1)
        else:  # CNN: (None, 28, 28, 1)
            img_input = img_array.reshape(1, 28, 28, 1)

        pred_probs = model.predict(img_input, verbose=0)[0]
        pred_class = np.argmax(pred_probs)
        confidence = pred_probs[pred_class]

        # 显示
        axes[i].imshow(img_array.squeeze(), cmap='gray')
        color = 'green' if confidence > 0.6 else 'orange' if confidence > 0.4 else 'red'
        axes[i].set_title(
            f'{os.path.splitext(img_file)[0]}\n'
            f'预测: {CLASS_NAMES_CN[pred_class]}\n'
            f'置信度: {confidence:.2%}',
            fontsize=9, color=color
        )
        axes[i].axis('off')

        print(f"{img_file}: 预测={CLASS_NAMES_CN[pred_class]} "f"({CLASS_NAMES[pred_class]}), 置信度={confidence:.2%}")

    # 隐藏多余子图
    for i in range(len(image_files), len(axes)):
        axes[i].axis('off')

    fig.suptitle(f'真实图像分类结果 - {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, f'real_image_test_{model_name}.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f"真实图像测试结果已保存: real_image_test_{model_name}.png")

def model_comparison_summary(all_results):
    print(f"\n{'='*70}")
    print("模型综合对比总结")
    print(f"{'='*70}")

    # 指标对比表
    print(f"\n  {'模型':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-score':<10}")
    print(f"{'-'*60}")
    for r in all_results:
        print(f"{r['model_name']:<20} {r['accuracy']:<10.4f} {r['precision']:<10.4f} "f"{r['recall']:<10.4f} {r['f1']:<10.4f}")

    # 可视化对比
    model_names = [r['model_name'] for r in all_results]
    metrics = {
        'Accuracy': [r['accuracy'] for r in all_results],
        'Precision': [r['precision'] for r in all_results],
        'Recall': [r['recall'] for r in all_results],
        'F1-score': [r['f1'] for r in all_results],
    }

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(model_names))
    width = 0.2
    multiplier = 0

    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D']
    for (metric_name, values), color in zip(metrics.items(), colors):
        offset = width * multiplier
        bars = ax.bar(x + offset, values, width, label=metric_name, color=color, edgecolor='white')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        multiplier += 1

    ax.set_ylabel('得分', fontsize=12)
    ax.set_title('不同模型性能对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_model_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("模型对比图已保存: fig_model_comparison.png")

def main():
    print("\n" + "=" * 70)
    print("Fashion-MNIST 图像分类实验")
    print("题目二: 衣服图像分类")
    print("模型: MLP | Basic CNN | Improved CNN")
    print("=" * 70)

    #Step 1: 数据加载与预处理
    data = load_and_preprocess_data()

    #Step 2: 探索性数据分析
    exploratory_data_analysis(data)

    #Step 3: 模型训练
    all_histories = []
    all_labels = []
    all_results = []

    #3.1 MLP
    tf.random.set_seed(SEED)
    mlp = create_mlp()
    mlp.summary()
    hist_mlp = train_model(
        mlp,
        data['x_train_flat'], data['y_train'],
        data['x_val_flat'], data['y_val'],
        learning_rate=0.001, batch_size=128, epochs=30,
        model_name='MLP', use_data_augmentation=False,
    )
    all_histories.append(hist_mlp)
    all_labels.append('MLP')
    result_mlp = evaluate_model(mlp, data['x_test_flat'], data['y_test'], 'MLP')
    all_results.append(result_mlp)

    #3.2 Basic CNN
    tf.random.set_seed(SEED)
    cnn = create_basic_cnn()
    cnn.summary()
    hist_cnn = train_model(
        cnn,
        data['x_train_cnn'], data['y_train'],
        data['x_val_cnn'], data['y_val'],
        learning_rate=0.001, batch_size=128, epochs=30,
        model_name='BasicCNN', use_data_augmentation=False,
    )
    all_histories.append(hist_cnn)
    all_labels.append('Basic CNN')
    result_cnn = evaluate_model(cnn, data['x_test_cnn'], data['y_test'], 'BasicCNN')
    all_results.append(result_cnn)

    #3.3 Improved CNN (with Data Augmentation)
    tf.random.set_seed(SEED)
    improved_cnn = create_improved_cnn()
    improved_cnn.summary()
    hist_impr = train_model(
        improved_cnn,
        data['x_train_cnn'], data['y_train'],
        data['x_val_cnn'], data['y_val'],
        learning_rate=0.001, batch_size=128, epochs=40,
        model_name='ImprovedCNN', use_data_augmentation=True,
    )
    all_histories.append(hist_impr)
    all_labels.append('Improved CNN')
    result_impr = evaluate_model(improved_cnn, data['x_test_cnn'], data['y_test'], 'ImprovedCNN')
    all_results.append(result_impr)

    #Step 4: 训练曲线绘制
    print(f"\n[训练曲线绘制]")
    plot_training_curves(all_histories, all_labels, 'fig_training_curves.png')

    #Step 5: 错误样本分析
    print(f"\n[错误样本分析]")
    analyze_misclassified(mlp, data['x_test_flat'], data['y_test'], 'MLP', num_samples=8)
    analyze_misclassified(cnn, data['x_test_cnn'], data['y_test'], 'BasicCNN', num_samples=8)
    analyze_misclassified(improved_cnn, data['x_test_cnn'], data['y_test'], 'ImprovedCNN', num_samples=8)

    #Step 6: 超参数对比实验
    lr_results = hyperparameter_experiment(
        data['x_train_cnn'], data['y_train'],
        data['x_val_cnn'], data['y_val'],
        data['x_test_cnn'], data['y_test'],
    )

    #Step 7: 模型综合对比
    model_comparison_summary(all_results)

    #Step 8: 真实图像测试 (使用最优模型)
    print(f"\n[真实图像测试]")
    best_model = improved_cnn  # 通常 Improved CNN 表现最好
    test_real_images(best_model, 'ImprovedCNN')
    test_real_images(cnn, 'BasicCNN')

    #Step 9: 保存最优模型
    best_model.save(os.path.join(MODEL_DIR, 'best_model_improved_cnn.h5'))
    print(f"\n最优模型已保存至: {MODEL_DIR}/best_model_improved_cnn.h5")

    #打印最终总结
    print(f"\n{'='*70}")
    print("实验完成！生成文件列表:")
    print(f"{'='*70}")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith(('.png', '.h5')):
            print(f"• {f}")
    print(f"\n所有文件位于: {OUTPUT_DIR}")
    print(f"如需测试真实图像，请将图片放入: {REAL_IMAGE_DIR}/")
    print(f"{'='*70}")

    return all_results

if __name__ == '__main__':
    results = main()
