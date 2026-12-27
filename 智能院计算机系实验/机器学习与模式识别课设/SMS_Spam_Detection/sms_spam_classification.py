import numpy as np
import pandas as pd
import os
import re
import warnings
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

from collections import Counter
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,confusion_matrix, classification_report)
from sklearn.pipeline import Pipeline

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 中文字体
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
plt.rcParams['axes.unicode_minus'] = False

#  随机种子 
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

#  路径 
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

#  停用词 (英文常见停用词) 
STOP_WORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
    'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she',
    'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their',
    'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that',
    'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an',
    'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of',
    'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through',
    'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
    'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then',
    'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any',
    'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
    'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can',
    'will', 'just', 'don', 'should', 'now', 'd', 'll', 'm', 'o', 're', 've', 'y',
    'ain', 'aren', 'couldn', 'didn', 'doesn', 'hadn', 'hasn', 'haven', 'isn',
    'ma', 'mightn', 'mustn', 'needn', 'shan', 'shouldn', 'wasn', 'weren', 'won',
    'wouldn', 'also', 'get', 'like', 'go', 'got', 'even', 'still', 'well',
    'know', 'come', 'much', 'really', 'see', 'one', 'would', 'could', 'think',
    'say', 'going', 'back', 'want', 'need', 'make', 'first', 'last', 'new',
}

print("=" * 70)
print("SMS 垃圾短信检测 —— 文本二分类实验")
print("=" * 70)
print(f"TensorFlow 版本: {tf.__version__}")
print(f"输出目录: {OUTPUT_DIR}")
print("=" * 70)

# 1. 数据加载与文本预处理

def load_and_preprocess_data():

    print("\n[1] 数据加载与文本预处理")
    print("-" * 50)

    #  从 UCI 下载数据 
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    local_zip = os.path.join(OUTPUT_DIR, "smsspamcollection.zip")
    local_file = os.path.join(OUTPUT_DIR, "SMSSpamCollection")

    if not os.path.exists(local_file):
        print("正在下载 SMS Spam Collection 数据集...")
        import urllib.request
        import zipfile
        urllib.request.urlretrieve(url, local_zip)
        with zipfile.ZipFile(local_zip, 'r') as zf:
            zf.extractall(OUTPUT_DIR)
        print("下载并解压完成")
    else:
        print("数据集已存在，跳过下载")

    #  读取数据 
    df = pd.read_csv(local_file, sep='\t', header=None, names=['label', 'message'])
    print(f"总样本数: {len(df)}")
    print(f"列名: {list(df.columns)}")
    print(f"标签分布:\n{df['label'].value_counts().to_string()}")

    # 文本清洗函数 
    def clean_text(text):
        text = text.lower()                                    # 统一小写
        text = re.sub(r'<[^>]+>', ' ', text)                  # 去除 HTML 标签
        text = re.sub(r'http\S+|www\.\S+', ' ', text)         # 去除 URL
        text = re.sub(r'\b\d+\b', ' ', text)                  # 去除纯数字
        text = re.sub(r'[^a-z\s]', ' ', text)                 # 去除非字母字符（保留空格）
        text = re.sub(r'\s+', ' ', text).strip()              # 合并多余空格
        return text

    def tokenize(text, remove_stopwords=True):
        tokens = text.split()
        if remove_stopwords:
            tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
        return tokens

    print("\n文本清洗示例:")
    sample_raw = df['message'].iloc[0]
    sample_clean = clean_text(sample_raw)
    sample_tokens = tokenize(sample_clean)
    print(f"原始: {sample_raw[:100]}...")
    print(f"清洗: {sample_clean[:100]}...")
    print(f"分词: {sample_tokens[:15]}...")

    # 清洗全部文本
    df['clean_text'] = df['message'].apply(clean_text)
    df['tokens'] = df['clean_text'].apply(lambda x: tokenize(x, remove_stopwords=True))
    df['tokens_nostop'] = df['clean_text'].apply(lambda x: tokenize(x, remove_stopwords=False))

    # 文本长度统计
    df['msg_len'] = df['message'].apply(len)           # 原始长度
    df['token_count'] = df['tokens'].apply(len)        # 去停用词后词数

    #  1d. 划分训练/验证/测试集 (分层抽样) 
    X = df['clean_text'].values
    y = (df['label'] == 'spam').astype(int).values  # spam=1, ham=0

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15/0.85, random_state=SEED, stratify=y_temp
    )

    print(f"\n  数据划分结果:")
    print(f"训练集: {len(X_train)}  (spam: {y_train.sum()}, ham: {(1-y_train).sum()})")
    print(f"验证集: {len(X_val)}  (spam: {y_val.sum()}, ham: {(1-y_val).sum()})")
    print(f"测试集: {len(X_test)}  (spam: {y_test.sum()}, ham: {(1-y_test).sum()})")

    spam_ratio_train = y_train.mean()
    spam_ratio_test = y_test.mean()
    print(f"\nSpam 占比: 训练集={spam_ratio_train:.2%}, 测试集={spam_ratio_test:.2%}")
    print(f"类别不平衡: Spam 约占 {spam_ratio_train:.0%}，需重点关注 Precision/Recall/F1")

    return {
        'df': df,
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
    }

# 2. 探索性数据分析 (EDA)

def exploratory_data_analysis(data):

    print("\n[2] 探索性数据分析 (EDA)")
    print("-" * 50)

    df = data['df']
    spam_df = df[df['label'] == 'spam']
    ham_df = df[df['label'] == 'ham']

    #  图表1: 类别分布 + 长度分布 
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 类别饼图
    counts = [len(ham_df), len(spam_df)]
    colors_pie = ['#4CAF50', '#F44336']
    axes[0].pie(counts, labels=['Ham (正常)', 'Spam (垃圾)'], autopct='%1.1f%%',
                colors=colors_pie, explode=(0, 0.05), shadow=True, startangle=90,
                textprops={'fontsize': 12})
    axes[0].set_title('短信类别分布', fontsize=14, fontweight='bold')

    # 短信长度直方图对比
    bins = np.linspace(0, 300, 40)
    axes[1].hist(ham_df['msg_len'], bins=bins, alpha=0.7, label='Ham', color='#4CAF50', edgecolor='white')
    axes[1].hist(spam_df['msg_len'], bins=bins, alpha=0.7, label='Spam', color='#F44336', edgecolor='white')
    axes[1].set_xlabel('短信长度 (字符数)', fontsize=11)
    axes[1].set_ylabel('频次', fontsize=11)
    axes[1].set_title('短信长度分布对比', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=11)

    # 1c: 去停用词后词数分布
    axes[2].hist(ham_df['token_count'], bins=30, alpha=0.7, label='Ham', color='#4CAF50', edgecolor='white')
    axes[2].hist(spam_df['token_count'], bins=30, alpha=0.7, label='Spam', color='#F44336', edgecolor='white')
    axes[2].set_xlabel('有效词数 (去停用词)', fontsize=11)
    axes[2].set_ylabel('频次', fontsize=11)
    axes[2].set_title('有效词数分布对比', fontsize=13, fontweight='bold')
    axes[2].legend(fontsize=11)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig1_data_overview.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("图1 已保存: fig1_data_overview.png (数据概览)")

    #  图表2: 高频词统计 
    spam_words = []
    for tokens in spam_df['tokens']:
        spam_words.extend(tokens)
    ham_words = []
    for tokens in ham_df['tokens']:
        ham_words.extend(tokens)

    spam_counter = Counter(spam_words)
    ham_counter = Counter(ham_words)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    #  Spam 高频词 Top-20
    top_spam = spam_counter.most_common(20)
    axes[0].barh(range(len(top_spam)), [c for _, c in top_spam], color='#F44336', edgecolor='white')
    axes[0].set_yticks(range(len(top_spam)))
    axes[0].set_yticklabels([w for w, _ in top_spam], fontsize=10)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('出现次数', fontsize=11)
    axes[0].set_title('Spam (垃圾短信) 高频词 Top-20', fontsize=13, fontweight='bold')

    #  Ham 高频词 Top-20
    top_ham = ham_counter.most_common(20)
    axes[1].barh(range(len(top_ham)), [c for _, c in top_ham], color='#4CAF50', edgecolor='white')
    axes[1].set_yticks(range(len(top_ham)))
    axes[1].set_yticklabels([w for w, _ in top_ham], fontsize=10)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('出现次数', fontsize=11)
    axes[1].set_title('Ham (正常短信) 高频词 Top-20', fontsize=13, fontweight='bold')

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig2_high_freq_words.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(" 图2 已保存: fig2_high_freq_words.png (高频词统计)")

    #  图表3: Spam 独有特征词 
    # 计算 Spam 中频率远高于 Ham 的词（特征词）
    spam_ratio = {}
    for word in set(list(spam_counter.keys())[:200]):
        s = spam_counter.get(word, 0)
        h = ham_counter.get(word, 0)
        if s > 3 and h > 0:
            spam_ratio[word] = s / (h + 1)
        elif s > 3 and h == 0:
            spam_ratio[word] = s  # 仅在 spam 中出现

    top_discriminative = sorted(spam_ratio.items(), key=lambda x: x[1], reverse=True)[:20]

    fig, ax = plt.subplots(figsize=(10, 7))
    words, ratios = zip(*top_discriminative)
    bars = ax.barh(range(len(words)), ratios, color='#FF9800', edgecolor='white')
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Spam 相对频率 (spam_count / (ham_count+1))', fontsize=11)
    ax.set_title('最具判别力的 Spam 特征词 Top-20', fontsize=13, fontweight='bold')

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig3_discriminative_words.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("图3 已保存: fig3_discriminative_words.png (判别力特征词)")

    # 图表4: 词云 
    try:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        wc_spam = WordCloud(width=400, height=400, background_color='white',colormap='Reds', max_words=100, random_state=SEED)
        wc_spam.generate(' '.join([' '.join(t) for t in spam_df['tokens'].values]))
        axes[0].imshow(wc_spam, interpolation='bilinear')
        axes[0].set_title('Spam 词云', fontsize=14, fontweight='bold')
        axes[0].axis('off')

        wc_ham = WordCloud(width=400, height=400, background_color='white',colormap='Greens', max_words=100, random_state=SEED)
        wc_ham.generate(' '.join([' '.join(t) for t in ham_df['tokens'].values]))
        axes[1].imshow(wc_ham, interpolation='bilinear')
        axes[1].set_title('Ham 词云', fontsize=14, fontweight='bold')
        axes[1].axis('off')

        plt.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, 'fig4_wordcloud.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("图4 已保存: fig4_wordcloud.png (词云)")
    except ImportError:
        print("wordcloud 未安装，跳过词云生成 (pip install wordcloud)")

    return spam_counter, ham_counter



# 3. 文本向量化对比实验 (BoW vs TF-IDF)
def vectorization_comparison(data):

    print(f"\n{'='*60}")
    print("[向量化方法对比] Bag-of-Words vs TF-IDF")
    print(f"{'='*60}")

    X_train, y_train = data['X_train'], data['y_train']
    X_val, y_val = data['X_val'], data['y_val']
    X_test, y_test = data['X_test'], data['y_test']

    results = {}

    for vec_name, vectorizer in [
        ('Bag-of-Words', CountVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))),
        ('TF-IDF', TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))),
    ]:
        print(f"\n- {vec_name}")

        # 向量化
        X_train_vec = vectorizer.fit_transform(X_train)
        X_val_vec = vectorizer.transform(X_val)
        X_test_vec = vectorizer.transform(X_test)

        print(f"特征维度: {X_train_vec.shape[1]}")

        # 使用逻辑回归训练
        clf = LogisticRegression(max_iter=2000, random_state=SEED, C=1.0)
        clf.fit(X_train_vec, y_train)

        # 验证集评估
        y_val_pred = clf.predict(X_val_vec)
        val_acc = accuracy_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred)

        # 测试集评估
        y_test_pred = clf.predict(X_test_vec)
        test_acc = accuracy_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_prec = precision_score(y_test, y_test_pred)
        test_rec = recall_score(y_test, y_test_pred)

        print(f"验证集: Acc={val_acc:.4f}, F1={val_f1:.4f}")
        print(f"测试集: Acc={test_acc:.4f}, F1={test_f1:.4f}, "f"Prec={test_prec:.4f}, Rec={test_rec:.4f}")

        results[vec_name] = {
            'vectorizer': vectorizer,
            'X_train': X_train_vec, 'X_val': X_val_vec, 'X_test': X_test_vec,
            'accuracy': test_acc, 'precision': test_prec, 'recall': test_rec, 'f1': test_f1,
        }

    # 对比图
    fig, ax = plt.subplots(figsize=(8, 5))
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(metrics))
    width = 0.35

    for i, (name, res) in enumerate(results.items()):
        values = [res[m] for m in metrics]
        offset = width * i
        bars = ax.bar(x + offset, values, width, label=name, edgecolor='white')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_ylabel('得分', fontsize=12)
    ax.set_title('Bag-of-Words vs TF-IDF (逻辑回归)', fontsize=13, fontweight='bold')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-score'], fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_bow_vs_tfidf.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("对比图已保存: fig_bow_vs_tfidf.png")

    return results

# 4. 模型定义与训练

def train_traditional_models(vec_result, data):

    print(f"\n{'='*60}")
    print("[传统模型训练]")
    print(f"{'='*60}")

    X_train_vec = vec_result['TF-IDF']['X_train']
    X_test_vec = vec_result['TF-IDF']['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    models = {
        'Naive Bayes': MultinomialNB(alpha=0.1),
        'Logistic Regression': LogisticRegression(max_iter=2000, C=1.0, random_state=SEED),
        'SVM (LinearSVC)': LinearSVC(max_iter=2000, C=1.0, random_state=SEED, dual=False),
    }

    results = {}

    for name, model in models.items():
        print(f"\n {name}")
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")
        print(f"(重点关注 Spam 的 Recall={rec:.4f}, F1={f1:.4f})")

        results[name] = {
            'model': model, 'y_pred': y_pred,
            'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        }

    return results


def create_lstm_model(vocab_size, max_len=100, embedding_dim=128):
    model = models.Sequential([
        layers.Input(shape=(max_len,)),
        layers.Embedding(vocab_size, embedding_dim, mask_zero=True),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.3)),
        layers.Bidirectional(layers.LSTM(32, dropout=0.3)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid'),
    ], name='BiLSTM_SpamDetector')
    return model


def train_lstm_model(data):

    print(f"\n{'='*60}")
    print("[深度学习模型训练] BiLSTM")
    print(f"{'='*60}")

    X_train_raw = data['X_train']
    X_test_raw = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    # 从训练集中再分出验证集
    X_train_lstm, X_val_lstm, y_train_lstm, y_val_lstm = train_test_split(
        X_train_raw, y_train, test_size=0.15, random_state=SEED, stratify=y_train
    )

    # 分词器
    max_features = 10000
    max_len = 80

    tokenizer = Tokenizer(num_words=max_features, oov_token='<OOV>')
    tokenizer.fit_on_texts(X_train_lstm)

    X_train_seq = tokenizer.texts_to_sequences(X_train_lstm)
    X_val_seq = tokenizer.texts_to_sequences(X_val_lstm)
    X_test_seq = tokenizer.texts_to_sequences(X_test_raw)

    X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post', truncating='post')
    X_val_pad = pad_sequences(X_val_seq, maxlen=max_len, padding='post', truncating='post')
    X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post', truncating='post')

    vocab_size = min(max_features, len(tokenizer.word_index) + 1)
    print(f"词汇表大小: {vocab_size}")
    print(f"序列最大长度: {max_len}")

    # 类别权重 (处理不平衡)
    n_spam = y_train_lstm.sum()
    n_ham = len(y_train_lstm) - n_spam
    class_weight = {0: 1.0, 1: n_ham / n_spam}
    print(f"类别权重: {class_weight}")

    # 构建并训练模型
    tf.random.set_seed(SEED)
    model = create_lstm_model(vocab_size, max_len=max_len)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )
    model.summary()

    cb_list = [
        callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    history = model.fit(
        X_train_pad, y_train_lstm,
        validation_data=(X_val_pad, y_val_lstm),
        epochs=30, batch_size=64,
        class_weight=class_weight,
        callbacks=cb_list, verbose=1,
    )

    # 评估
    y_pred_probs = model.predict(X_test_pad, verbose=0).flatten()
    y_pred = (y_pred_probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\nBiLSTM 测试结果:")
    print(f"Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")
    print(f"(重点关注 Spam 的 Recall={rec:.4f}, F1={f1:.4f})")

    # 训练曲线
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history['loss'], 'b-', linewidth=2, label='训练 Loss')
    axes[0].plot(history.history['val_loss'], 'r', linewidth=2, label='验证 Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('BiLSTM 训练/验证 Loss', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history['accuracy'], 'b-', linewidth=2, label='训练 Accuracy')
    axes[1].plot(history.history['val_accuracy'], 'r', linewidth=2, label='验证 Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('BiLSTM 训练/验证 Accuracy', fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_lstm_training.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("LSTM 训练曲线已保存: fig_lstm_training.png")

    return {
        'model': model, 'tokenizer': tokenizer,
        'y_pred': y_pred, 'y_pred_probs': y_pred_probs,
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        'history': history, 'X_test_seq': X_test_pad,
    }

# 5. 模型评估

def evaluate_all_models(traditional_results, lstm_result, data):
    print(f"\n{'='*60}")
    print("[模型综合评估]")
    print(f"{'='*60}")

    y_test = data['y_test']

    # 合并所有结果
    all_models = dict(traditional_results)
    if lstm_result is not None:
        all_models['BiLSTM'] = lstm_result

    #  混淆矩阵 
    n_models = len(all_models)
    n_cols = min(2, n_models)
    n_rows = (n_models + 1) // 2
    fig, axes = plt.subplots(n_rows, n_cols * 2,figsize=(8 * n_cols, 5 * n_rows))
    if n_models == 1:
        axes = np.array([[axes]])

    for idx, (name, res) in enumerate(all_models.items()):
        row = idx // n_cols
        col = idx % n_cols

        if n_cols == 1:
            ax_cm = axes[row][0] if n_rows > 1 else axes[0]
        else:
            ax_cm = axes[row][col * 2]

        cm = confusion_matrix(y_test, res['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                    xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'],
                    square=True, cbar=False if idx < n_models else True)
        ax_cm.set_xlabel('预测')
        ax_cm.set_ylabel('真实')
        ax_cm.set_title(f'混淆矩阵{name}', fontweight='bold')

    # 隐藏多余的子图
    for idx in range(n_models, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        if n_cols == 1:
            ax_to_hide = axes[row] if n_rows > 1 else axes
        else:
            ax_to_hide = axes[row][col * 2] if col * 2 < axes.shape[1] else axes[row][col * 2]
        if isinstance(ax_to_hide, np.ndarray):
            for a in ax_to_hide:
                a.axis('off')
        else:
            ax_to_hide.axis('off')

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("混淆矩阵图已保存: fig_confusion_matrices.png")

    #  指标对比表 
    print(f"\n  {'模型':<22} {'Accuracy':<9} {'Precision':<9} {'Recall':<9} {'F1-score':<9}")
    print(f"{'-'*58}")
    for name, res in all_models.items():
        print(f"{name:<22} {res['accuracy']:<9.4f} {res['precision']:<9.4f} "f"{res['recall']:<9.4f} {res['f1']:<9.4f}")

    #  柱状图对比 
    fig, ax = plt.subplots(figsize=(12, 6))
    model_names = list(all_models.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(model_names))
    width = 0.2
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D']

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        values = [all_models[n][metric] for n in model_names]
        bars = ax.bar(x + width * i, values, width, label=metric, color=color, edgecolor='white')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_ylabel('得分', fontsize=12)
    ax.set_title('多模型性能对比 (SMS 垃圾短信检测)', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("模型对比图已保存: fig_model_comparison.png")

    # 打印详细分类报告
    print(f"\n  ╔══════════════════════ 详细分类报告 ══════════════════════╗")
    for name, res in all_models.items():
        print(f"║  {name}:")
        report = classification_report(y_test, res['y_pred'],target_names=['Ham', 'Spam'], digits=4)
        for line in report.strip().split('\n'):
            print(f"║    {line}")
        print(f"║")
    print(f"╚══════════════════════════════════════════════════════════╝")

    return all_models

# 6. 超参数对比实验

def hyperparameter_experiment(data, vec_result):

    print(f"\n{'='*60}")
    print("[超参数对比实验] SVM 正则化参数 C 的影响")
    print(f"{'='*60}")

    X_train_vec = vec_result['TF-IDF']['X_train']
    X_test_vec = vec_result['TF-IDF']['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    C_values = [0.01, 0.1, 1.0, 10.0]
    hp_results = []

    for C in C_values:
        print(f"\n C = {C}")
        model = LinearSVC(max_iter=3000, C=C, random_state=SEED, dual=False)
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")
        hp_results.append({'C': C, 'accuracy': acc, 'precision': prec,'recall': rec, 'f1': f1, 'y_pred': y_pred})

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 折线图
    for metric, color, marker in [
        ('accuracy', '#2E86AB', 'o'),
        ('precision', '#A23B72', 's'),
        ('recall', '#F18F01', '^'),
        ('f1', '#06A77D', 'D'),
    ]:
        values = [r[metric] for r in hp_results]
        axes[0].plot(C_values, values, marker=marker, color=color, linewidth=2,markersize=8, label=metric)
        for cx, vy in zip(C_values, values):
            axes[0].annotate(f'{vy:.3f}', (cx, vy), textcoords='offset points',xytext=(0, 10), ha='center', fontsize=8)

    axes[0].set_xscale('log')
    axes[0].set_xlabel('C (正则化参数)', fontsize=12)
    axes[0].set_ylabel('得分', fontsize=12)
    axes[0].set_title('SVM 不同 C 值性能对比', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # 柱状图
    x = np.arange(len(C_values))
    width = 0.2
    for i, (metric, color) in enumerate(zip(
        ['accuracy', 'precision', 'recall', 'f1'],
        ['#2E86AB', '#A23B72', '#F18F01', '#06A77D']
    )):
        values = [r[metric] for r in hp_results]
        axes[1].bar(x + width * i, values, width, label=metric,color=color, edgecolor='white')

    axes[1].set_xlabel('C 值', fontsize=12)
    axes[1].set_ylabel('得分', fontsize=12)
    axes[1].set_title('SVM 超参数对比', fontsize=13, fontweight='bold')
    axes[1].set_xticks(x + width * 1.5)
    axes[1].set_xticklabels([str(c) for c in C_values])
    axes[1].legend(fontsize=10)
    axes[1].set_ylim(0.85, 1.02)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_hyperparam_svm.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("超参数对比图已保存: fig_hyperparam_svm.png")

    # 打印汇总
    print(f"\n  超参数对比汇总:")
    print(f"{'C':<8} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print(f"{'-'*48}")
    for r in hp_results:
        print(f"{r['C']:<8} {r['accuracy']:<10.4f} {r['precision']:<10.4f} "f"{r['recall']:<10.4f} {r['f1']:<10.4f}")

    return hp_results

# 7. 错误样本分析

def analyze_errors(all_models, data):

    print(f"\n{'='*60}")
    print("[错误样本分析]")
    print(f"{'='*60}")

    X_test = data['X_test']
    y_test = data['y_test']

    for model_name, res in all_models.items():
        y_pred = res['y_pred']

        fn_idx = np.where((y_test == 1) & (y_pred == 0))[0]  # Spam 被误判为 Ham (假阴性)
        fp_idx = np.where((y_test == 0) & (y_pred == 1))[0]  # Ham 被误判为 Spam (假阳性)

        print(f"\n  ┌─ {model_name} ─────────────────────────────┐")
        print(f"│ 总测试样本: {len(y_test)}")
        print(f"│ 错误总数: {len(fn_idx) + len(fp_idx)}")
        print(f"│ 假阴性 (Spam→Ham 漏检): {len(fn_idx)}")
        print(f"│ 假阳性 (Ham→Spam 误报): {len(fp_idx)}")
        print(f"└{'─'*45}┘")

        #展示假阴性样本 (Spam 被漏检，更严重)
        print(f"\n  ▸ 假阴性样本 (Spam 被误判为 Ham) — 重点关注:")
        n_show = min(5, len(fn_idx))
        for i in range(n_show):
            idx = fn_idx[i]
            print(f"\n    [{i+1}] 原文: {X_test[idx][:200]}")
            print(f" 关键词分析: ", end='')
            # 简单分析该短信中可能被模型忽略的垃圾关键词
            spam_indicators = ['free', 'win', 'prize', 'urgent', 'call', 'text', 'stop','claim', 'offer', 'cash', 'now', 'reply', 'send', 'mobile',
'won', 'award', 'bonus', '100%', 'guaranteed', 'order','tone', 'ringtone', 'chat', 'dating', 'subscribe', '£', '€']
            words = set(X_test[idx].lower().split())
            found = words & set(spam_indicators)
            if found:
                print(f"含垃圾特征词: {found}")
            else:
                print(f"未命中常规垃圾特征词，可能依赖上下文/短语模式")

        #展示假阳性样本
        if len(fp_idx) > 0:
            print(f"\n  ▸ 假阳性样本 (正常短信被误判为 Spam):")
            n_show_fp = min(3, len(fp_idx))
            for i in range(n_show_fp):
                idx = fp_idx[i]
                print(f"\n    [{i+1}] 原文: {X_test[idx][:200]}")
                print(f" 可能原因: 含有类似垃圾短信的词汇/句式，或模型对短文本过拟合")

    return

# 8. 停用词处理对模型的影响

def stopword_ablation(data):

    print(f"\n{'='*60}")
    print("[消融实验] 停用词处理对分类性能的影响")
    print(f"{'='*60}")

    X_train_raw = data['X_train']
    X_test_raw = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    configs = {
        '不去停用词': {'stop_words': None, 'max_features': 5000},
        '去英文停用词': {'stop_words': 'english', 'max_features': 5000},
    }

    sw_results = {}
    for name, config in configs.items():
        print(f"\n {name}")
        vec = TfidfVectorizer(**config, ngram_range=(1, 2))
        X_tr = vec.fit_transform(X_train_raw)
        X_te = vec.transform(X_test_raw)
        print(f"特征维度: {X_tr.shape[1]}")

        model = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        print(f"Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")
        sw_results[name] = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}

    # 可视化对比
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(metrics))
    width = 0.35
    colors_bar = ['#E63946', '#457B9D']

    for i, (name, res) in enumerate(sw_results.items()):
        values = [res[m] for m in metrics]
        offset = width * i
        bars = ax.bar(x + offset, values, width, label=name, color=colors_bar[i], edgecolor='white')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=10)

    ax.set_ylabel('得分', fontsize=12)
    ax.set_title('停用词处理对分类性能的影响 (逻辑回归)', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-score'], fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_stopword_ablation.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("停用词消融对比图已保存: fig_stopword_ablation.png")

    return sw_results


# 8b. 不同最大特征数对比实验
def max_features_experiment(data):

    print(f"\n{'='*60}")
    print("[拓展实验] 不同最大特征数对分类性能的影响")
    print(f"{'='*60}")

    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']

    max_features_list = [1000, 3000, 5000, 10000]
    mf_results = []

    for mf in max_features_list:
        print(f"\n max_features = {mf}")
        vec = TfidfVectorizer(max_features=mf, stop_words='english', ngram_range=(1, 2))
        X_tr = vec.fit_transform(X_train)
        X_te = vec.transform(X_test)
        print(f"特征维度: {X_tr.shape[1]}")

        model = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        print(f"Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}")
        mf_results.append({'max_features': mf, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1})

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 左图: 折线图
    for metric, color, marker in [
        ('accuracy', '#2E86AB', 'o'),
        ('precision', '#A23B72', 's'),
        ('recall', '#F18F01', '^'),
        ('f1', '#06A77D', 'D'),
    ]:
        values = [r[metric] for r in mf_results]
        axes[0].plot(max_features_list, values, marker=marker, color=color,
                     linewidth=2, markersize=8, label=metric)
        for mx, vy in zip(max_features_list, values):
            axes[0].annotate(f'{vy:.3f}', (mx, vy), textcoords='offset points',
                             xytext=(0, 10), ha='center', fontsize=8)

    axes[0].set_xlabel('max_features', fontsize=12)
    axes[0].set_ylabel('得分', fontsize=12)
    axes[0].set_title('不同 max_features 性能变化趋势', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0.75, 1.02)

    # 右图: 柱状图
    x = np.arange(len(max_features_list))
    width = 0.2
    for i, (metric, color) in enumerate(zip(
        ['accuracy', 'precision', 'recall', 'f1'],
        ['#2E86AB', '#A23B72', '#F18F01', '#06A77D']
    )):
        values = [r[metric] for r in mf_results]
        axes[1].bar(x + width * i, values, width, label=metric, color=color, edgecolor='white')

    axes[1].set_xlabel('max_features', fontsize=12)
    axes[1].set_ylabel('得分', fontsize=12)
    axes[1].set_title('不同 max_features 性能对比', fontsize=13, fontweight='bold')
    axes[1].set_xticks(x + width * 1.5)
    axes[1].set_xticklabels([str(m) for m in max_features_list])
    axes[1].legend(fontsize=10)
    axes[1].set_ylim(0.75, 1.02)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_max_features.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("最大特征数对比图已保存: fig_max_features.png")

    # 打印汇总
    print(f"\n最大特征数对比汇总:")
    print(f"{'max_features':<14} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print(f"{'-'*54}")
    for r in mf_results:
        print(f"{r['max_features']:<14} {r['accuracy']:<10.4f} {r['precision']:<10.4f} "
              f"{r['recall']:<10.4f} {r['f1']:<10.4f}")

    return mf_results


# 8c. 短文本误判原因分析
def short_text_analysis(all_models, data):

    print(f"\n{'='*60}")
    print("[拓展实验] 短文本误判原因分析")
    print(f"{'='*60}")

    X_test = data['X_test']
    y_test = data['y_test']

    # 计算测试集中每条短信的词数
    test_word_counts = np.array([len(text.split()) for text in X_test])

    short_threshold = 10  # 短文本阈值: <10 词
    is_short = test_word_counts < short_threshold
    is_long = ~is_short

    print(f"\n  测试集文本长度统计:")
    print(f"短文本 (<{short_threshold}词): {is_short.sum()} 条 ({is_short.sum()/len(y_test)*100:.1f}%)")
    print(f"长文本 (≥{short_threshold}词): {is_long.sum()} 条 ({is_long.sum()/len(y_test)*100:.1f}%)")

    # 对每个模型统计短文本/长文本的误判率
    model_names = []
    short_error_rates = []
    long_error_rates = []
    overall_error_rates = []
    short_fn_rates = []
    long_fn_rates = []

    for model_name, res in all_models.items():
        y_pred = res['y_pred']
        errors = (y_pred != y_test).astype(int)

        overall_rate = errors.mean()
        short_rate = errors[is_short].mean() if is_short.sum() > 0 else 0
        long_rate = errors[is_long].mean() if is_long.sum() > 0 else 0
        fn_short = ((y_test == 1) & (y_pred == 0) & is_short).sum() / max(is_short.sum(), 1)
        fn_long = ((y_test == 1) & (y_pred == 0) & is_long).sum() / max(is_long.sum(), 1)

        model_names.append(model_name)
        short_error_rates.append(short_rate)
        long_error_rates.append(long_rate)
        overall_error_rates.append(overall_rate)
        short_fn_rates.append(fn_short)
        long_fn_rates.append(fn_long)

        print(f"\n  {model_name}:")
        print(f"整体误判率: {overall_rate:.2%}")
        print(f"短文本误判率: {short_rate:.2%}  |  长文本误判率: {long_rate:.2%}")
        print(f"短文本漏检率(FN): {fn_short:.2%}  |  长文本漏检率(FN): {fn_long:.2%}")

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    x = np.arange(len(model_names))
    width = 0.3

    # 左图: 短文本 vs 长文本 误判率柱状图
    bars1 = axes[0].bar(x - width/2, short_error_rates, width, label=f'短文本 (<{short_threshold}词)',
                        color='#E63946', edgecolor='white')
    bars2 = axes[0].bar(x + width/2, long_error_rates, width, label=f'长文本 (≥{short_threshold}词)',
                        color='#457B9D', edgecolor='white')

    for bar, val in zip(bars1, short_error_rates):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                     f'{val:.1%}', ha='center', va='bottom', fontsize=9)
    for bar, val in zip(bars2, long_error_rates):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                     f'{val:.1%}', ha='center', va='bottom', fontsize=9)

    axes[0].set_ylabel('误判率', fontsize=12)
    axes[0].set_title('短文本 vs 长文本误判率对比', fontsize=13, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, fontsize=10)
    axes[0].legend(fontsize=10)
    axes[0].grid(axis='y', alpha=0.3)

    # 右图: 折线对比图
    axes[1].plot(model_names, overall_error_rates, 'ko-', linewidth=2, markersize=10, label='整体误判率')
    axes[1].plot(model_names, short_error_rates, 'rs--', linewidth=2, markersize=8, label=f'短文本误判率')
    axes[1].plot(model_names, long_error_rates, 'b^--', linewidth=2, markersize=8, label=f'长文本误判率')

    for i, (ov, sh, lo) in enumerate(zip(overall_error_rates, short_error_rates, long_error_rates)):
        axes[1].annotate(f'{ov:.1%}', (model_names[i], ov), textcoords='offset points',
                         xytext=(0, 12), ha='center', fontsize=8, color='black')
        axes[1].annotate(f'{sh:.1%}', (model_names[i], sh), textcoords='offset points',
                         xytext=(-15, -15), ha='center', fontsize=8, color='red')
        axes[1].annotate(f'{lo:.1%}', (model_names[i], lo), textcoords='offset points',
                         xytext=(15, -15), ha='center', fontsize=8, color='blue')

    axes[1].set_ylabel('误判率', fontsize=12)
    axes[1].set_title('各模型不同长度文本误判率趋势', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'fig_short_text_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("\n短文本分析图已保存: fig_short_text_analysis.png")

    return


# 9. 主函数

def main():
    print("\n" + "=" * 70)
    print("SMS 垃圾短信检测实验")
    print("题目三: 垃圾短信检测 —— SMS Spam Collection")
    print("模型: Naive Bayes | Logistic Regression | SVM | BiLSTM")
    print(f"{'='*70}")

    # Step 1: 数据加载与预处理
    data = load_and_preprocess_data()

    # Step 2: EDA
    spam_counter, ham_counter = exploratory_data_analysis(data)

    # Step 3: 向量化方法对比
    vec_results = vectorization_comparison(data)

    # Step 4: 传统模型训练
    traditional_results = train_traditional_models(vec_results, data)

    # Step 5: LSTM 深度学习模型
    try:
        lstm_result = train_lstm_model(data)
    except Exception as e:
        print(f"\nLSTM 训练出错: {e}")
        print(" 跳过 LSTM，继续执行后续分析...")
        lstm_result = None

    # Step 6: 综合评估
    all_models = evaluate_all_models(traditional_results, lstm_result, data)

    # Step 7: 超参数实验
    hp_results = hyperparameter_experiment(data, vec_results)

    # Step 8: 错误样本分析
    analyze_errors(all_models, data)

    # Step 9: 停用词消融实验
    sw_results = stopword_ablation(data)

    # Step 10: 不同最大特征数对比实验
    mf_results = max_features_experiment(data)

    # Step 11: 短文本误判原因分析
    short_text_analysis(all_models, data)

    # Step 12: 总结输出
    print(f"\n{'='*70}")
    print("实验完成！")
    print(f"{'='*70}")

    # 最佳模型总结
    best_name = max(all_models, key=lambda n: all_models[n]['f1'])
    best = all_models[best_name]
    print(f"\n最佳模型: {best_name}")
    print(f"Accuracy={best['accuracy']:.4f}  Precision={best['precision']:.4f}")
    print(f"Recall={best['recall']:.4f}  F1={best['f1']:.4f}")
    print(f"\n关键发现:")
    print(f"1. TF-IDF 通常优于 Bag-of-Words（能抑制高频无意义词）")
    print(f"2. Spam 类别 Recall 是核心指标（漏检一条垃圾短信 > 误判一条正常短信）")
    print(f"3. 类别不平衡 (spam≈13%) 需用 F1-score 而非 Accuracy 评估")
    print(f"4. 短文本和语义模糊是主要误判来源")

    print(f"\n  生成文件列表:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith('.png'):
            print(f"• {f}")
    print(f"\n  所有文件位于: {OUTPUT_DIR}")
    print(f"{'='*70}")

    return all_models, vec_results


if __name__ == '__main__':
    results = main()