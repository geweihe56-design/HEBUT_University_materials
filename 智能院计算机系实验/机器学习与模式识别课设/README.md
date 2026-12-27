第1组 三人，题目二为主任务，题目三为副任务。
xx班：xx姓名xx学号、xx姓名xx学号、xx姓名xx学号
一个总的README.md包含题目二、题目三的说明。另附每个题目一个README.md，本文件为总的README.md。

题目二：⾐服图像分类 —— Fashion-MNIST | 框架：TensorFlow/Keras

一、项目概述

本项目完成 Fashion-MNIST 数据集的衣服图像分类任务。Fashion-MNIST 包含 10 类服饰的 28×28 灰度图像：

编号 0：T-shirt/top，中文名称：T恤/上衣
编号 1：Trouser，中文名称：裤子
编号 2：Pullover，中文名称：套头衫
编号 3：Dress，中文名称：连衣裙
编号 4：Coat，中文名称：外套
编号 5：Sandal，中文名称：凉鞋
编号 6：Shirt，中文名称：衬衫
编号 7：Sneaker，中文名称：运动鞋
编号 8：Bag，中文名称：包
编号 9：Ankle boot，中文名称：短靴

数据集划分：训练集 50,000 / 验证集 10,000 / 测试集 10,000

二、文件结构

FashionMNIST/
├── fashion_mnist_classification.py   ← 主程序
├── requirements.txt                  ← Python 依赖包
├── README.md                         ← 本文件
├── real_images/                      ← 存放真实测试图片
└── saved_models/                     ← 训练好的模型保存目录

三、运行环境与依赖

Python 版本：>= 3.8
主要依赖：见 requirements.txt

运行方法：（可用IntelliJ IDEA软件，配置虚拟环境。 ！！！注意：因TensorFlow框架需要，Python解释器使用3.10版本，不要高于此，也不要低于3.8。）
1. 配置环境：
   pip install -r requirements.txt

2. 运行程序：
   python fashion_mnist_classification.py

3. 首次运行会自动下载 Fashion-MNIST 数据集（约30MB），请保持网络畅通。

4. 如需测试自己的图片：
   - 将衣服照片放入 real_images/ 文件夹
   - 支持 .png / .jpg / .jpeg / .bmp / .gif 格式
   - 建议使用正方形、背景简单的照片以获得更好的识别效果

四、代码结构说明

0. 全局配置
- 设置中文字体支持（Microsoft YaHei，避免 matplotlib 中文乱码）
- 固定随机种子（SEED=42，保证实验结果可复现）
- 定义输出目录和类别名称（中英文对照）

1. 数据读取与预处理 — load_and_preprocess_data()
- 从 Keras 内置数据集加载 Fashion-MNIST
- 像素值归一化：[0, 255] → [0.0, 1.0]
- 划分训练集/验证集/测试集（50k / 10k / 10k），采用分层抽样
- 为 CNN 模型添加通道维度：(28,28) → (28,28,1)
- 为 MLP 模型展平图像：(28,28) → (784,)
- 统计并打印各类别在三个集合中的样本数量

2. 探索性数据分析 — exploratory_data_analysis()
生成 4 个数据分析图表：
- 图1：每类展示一个样本图像
- 图2：训练/验证/测试集类别分布柱状图
- 图3：像素强度直方图 + 各类别平均图像
- 图4：像素区域相关性热力图

3. 模型定义

MLP（多层感知机）— create_mlp()
网络结构：784 → 512(ReLU+Dropout0.3) → 256(ReLU+Dropout0.3) → 128(ReLU+Dropout0.3) → 10(Softmax)
- 传统全连接网络，作为基线模型
- 参数量：约 670,000

Basic CNN（基础卷积网络）— create_basic_cnn()
网络结构：Conv(32,3×3) → MaxPool → Conv(64,3×3) → MaxPool → Flatten → Dense(128)→Dropout(0.4) → 10(Softmax)
- 两层卷积 + 池化的经典 CNN 结构
- 参数量：约 100,000

Improved CNN（改进卷积网络）— create_improved_cnn()
网络结构：
Conv Block 1: Conv(32,3×3)×2 + BN + ReLU → MaxPool → Dropout(0.25)
Conv Block 2: Conv(64,3×3)×2 + BN + ReLU → MaxPool → Dropout(0.25)
Conv Block 3: Conv(128,3×3) + BN + ReLU → GlobalAveragePooling
Classifier: Dense(256)→Dropout(0.5)→Dense(128)→Dropout(0.3)→10(Softmax)

改进点：
- 5 层 Conv2D，通过堆叠小卷积核获得更大感受野
- 每层卷积后添加 BatchNormalization 加速收敛
- GlobalAveragePooling 替代 Flatten，减少过拟合
- 多层 Dropout 正则化（0.25 / 0.25 / 0.5 / 0.3）
- 参数量：约 250,000

4. 训练函数 — train_model()
- 优化器：Adam（自适应学习率）
- 损失函数：SparseCategoricalCrossentropy
- 回调机制：
  - EarlyStopping：验证损失连续 8 轮不下降则停止，恢复最佳权重
  - ReduceLROnPlateau：验证损失连续 4 轮不下降则学习率减半
- 数据增强（用于 Improved CNN）：随机旋转 ±10°、平移 ≤10%、缩放 ≤10%、水平翻转

5. 模型评估 — evaluate_model()
输出 Accuracy / Precision / Recall / F1-score / 混淆矩阵 / 各类别详细分类报告

6. 错误样本分析 — analyze_misclassified()
- 统计错误样本数量和错误率
- 按置信度排序展示最"自信"的错误样本
- 标注真实类别、预测类别和置信度
- 统计常见混淆对（如 T恤 vs 衬衫）

7. 超参数对比实验 — hyperparameter_experiment()
对比不同学习率（0.01 / 0.001 / 0.0001）对 Basic CNN 性能的影响

8. 真实图像测试 — test_real_images()
自动读取 real_images/ 文件夹中的图片，转换为 28×28 灰度图，自动判断并反转颜色

9. 模型综合对比 — model_comparison_summary()
柱状图对比所有模型的 Accuracy / Precision / Recall / F1-score

五、预期输出

程序运行后生成以下文件：

图表文件：
- fig1_class_samples.png — 各类别样本展示
- fig2_class_distribution.png — 类别分布柱状图
- fig3_pixel_analysis.png — 像素强度分析
- fig4_correlation_heatmap.png — 特征相关性热力图
- fig_training_curves.png — 训练/验证 Loss 和 Accuracy 曲线
- fig_hyperparam_lr_comparison.png — 学习率超参数对比图
- fig_model_comparison.png — 模型性能对比柱状图
- cm_MLP.png / cm_BasicCNN.png / cm_ImprovedCNN.png — 混淆矩阵
- misclassified_MLP.png / misclassified_BasicCNN.png / misclassified_ImprovedCNN.png — 错误样本分析
- real_image_test_ImprovedCNN.png / real_image_test_BasicCNN.png — 真实图像分类结果

模型文件：
- saved_models/best_model_improved_cnn.h5 — 训练好的最优模型

六、课程要求对照

1：图像加载、归一化和数据划分 — 已完成
2：展示每类样本图像 — 已完成
3：统计各类别样本数量 — 已完成
4：至少 2 种模型（MLP、Basic CNN、Improved CNN）— 已完成
5：MLP 与 CNN 的比较 — 已完成
6：超参数对比实验（3 种学习率）— 已完成
7：训练/验证 loss 和 accuracy 曲线 — 已完成
8：Accuracy、Precision、Recall、F1-score 和混淆矩阵 — 已完成
9：错误样本分析（展示 ≥5 个错误分类图像）— 已完成
10：多角度分析不同模型优劣 — 已完成
11：真实图像测试 — 已完成

可选拓展任务（已实现）：数据增强、Dropout + Batch Normalization、不同学习率对比、错误样本可视化、训练时间与模型复杂度分析



题目三：垃圾短信检测 —— SMS Spam Collection | 框架：scikit-learn + TensorFlow/Keras

一、项目概述

本项目完成基于 SMS Spam Collection 数据集的垃圾短信检测任务，属于文本的二分类问题：判断一条英文短信是垃圾短信（spam）还是正常短信（ham）。

数据集特点：
- 总样本约 5,574 条英文短信
- Spam 占比约 13%（类别不平衡问题）
- 短信长度差异大，包含口语化表达、缩写、URL 等
- 来源：UCI Machine Learning Repository

二、文件结构

SMS_Spam_Detection/
├── sms_spam_classification.py   ← 主程序
├── requirements.txt             ← Python 依赖包
├── README.md                    ← 本文件
└── SMSSpamCollection            ← 自动下载的数据集文件

三、运行环境与依赖

- Python 版本：>= 3.8
- 主要依赖：见 requirements.txt

运行方法：（可用IntelliJ IDEA软件，配置虚拟环境。 ！！！注意：因TensorFlow框架需要，Python解释器使用3.10版本，不要高于此，也不要低于3.8。）

1. 安装依赖：
pip install -r requirements.txt

2. 运行程序：
python sms_spam_classification.py

3. 首次运行会自动下载 SMS Spam Collection 数据集（约 0.5MB），请保持网络畅通。

四、代码结构说明

0. 全局配置
- 中文字体自动检测（Microsoft YaHei 优先）
- 固定随机种子（SEED=42）
- 英文停用词定义（约 150 个常见词）
- 输出目录配置

1. 数据加载与预处理 — load_and_preprocess_data()
- 自动从 UCI 下载 SMS Spam Collection 数据集（如本地已有则跳过）
- 解析 tab 分隔的 label + message 格式
- 文本清洗流程：
  - 统一转为小写
  - 去除 HTML 标签
  - 去除 URL 链接
  - 去除纯数字
  - 去除非字母字符（保留空格）
  - 合并多余空格
- 分词（可选去停用词）
- 统计文本长度和有效词数
- 分层抽样划分训练集/验证集/测试集（70% / 15% / 15%）

2. 探索性数据分析 — exploratory_data_analysis()
生成 4 个数据分析图表：
- 图1：类别分布饼图 + 短信长度/有效词数分布对比
- 图2：Spam / Ham 高频词 Top-20
- 图3：最具判别力的 Spam 特征词 Top-20
- 图4：Spam / Ham 词云可视化

3. 向量化方法对比 — vectorization_comparison()
对比两种文本特征提取方法（统一使用逻辑回归评估）：
- Bag-of-Words（CountVectorizer）：统计词频矩阵，max_features=5000
- TF-IDF（TfidfVectorizer）：词频×逆文档频率，自动抑制常见词权重

4. 传统机器学习模型 — train_traditional_models()
训练 3 种分类器（均使用 TF-IDF 特征）：
- 多项式朴素贝叶斯（MultinomialNB）：文本分类经典基线，alpha=0.1
- 逻辑回归（LogisticRegression）：线性模型，可解释性强，C=1.0
- 线性支持向量机（LinearSVC）：适合高维文本特征，C=1.0

5. 深度学习模型 — create_lstm_model() / train_lstm_model()

BiLSTM 架构：
Embedding(128维) → BiLSTM(64, return_seq) → BiLSTM(32) → Dense(64, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)

特点：
- 双向 LSTM 捕捉词语顺序和上下文语义
- 使用类别权重处理不平衡（n_ham / n_spam）
- EarlyStopping（patience=5）+ ReduceLROnPlateau 防止过拟合
- 输出训练曲线（fig_lstm_training.png）

6. 综合评估 — evaluate_all_models()
- 混淆矩阵 + 模型性能对比柱状图
- 详细分类报告（精确率、召回率、F1-score）
- 汇总对比表

7. 超参数对比实验 — hyperparameter_experiment()
对比 SVM 正则化参数 C ∈ {0.01, 0.1, 1.0, 10.0}，输出折线图 + 柱状图

8. 错误样本分析 — analyze_errors()
- 假阴性（FN）：Spam 被漏判为 Ham（更严重），展示 ≥5 条原文 + 关键词分析
- 假阳性（FP）：Ham 被误判为 Spam，展示 ≥3 条原文 + 原因分析

9. 消融实验 — stopword_ablation()
对比停用词处理对性能的影响（不去停用词 vs 去除英文停用词）

五、预期输出

程序运行后生成以下文件：

数据探索与EDA：
- fig1_data_overview.png — 类别分布 + 长度分布
- fig2_high_freq_words.png — Spam/Ham 高频词 Top-20
- fig3_discriminative_words.png — 最具判别力特征词
- fig4_wordcloud.png — 词云可视化

向量化与特征工程：
- fig_bow_vs_tfidf.png — BoW vs TF-IDF 向量化对比

模型训练与对比：
- fig_lstm_training.png — LSTM 训练/验证曲线
- fig_confusion_matrices.png — 各模型混淆矩阵
- fig_model_comparison.png — 多模型性能对比

超参数与消融实验：
- fig_hyperparam_svm.png — SVM 超参数 C 对比
- fig_stopword_ablation.png - 停用词处理vs不处理的影响对比柱状图
- fig_max_features.png - 不同最大特征数

错误分析：
- fig_short_text_analysis.png - 短文本 vs 长文本误判率对比

六、课程要求对照

1：文本清洗（小写化、去标点/符号/数字、URL 移除）— 已完成
2：Spam/Ham 类别比例统计 — 已完成
3：垃圾短信和正常短信高频词分析 — 已完成
4：≥2 种分类模型（NB / LR / SVM / BiLSTM）— 已完成
5：≥1 组超参数对比实验（SVM C 值）— 已完成
6：Accuracy / Precision / Recall / F1-score / 混淆矩阵 — 已完成
7：重点分析 Spam 的 Recall 和 F1-score — 已完成
8：展示并分析 ≥5 条误判短信 — 已完成
9：说明向量化方法对分类结果影响 — 已完成
10：总结难点与改进方案 — 已完成

可选拓展任务（已实现）：BoW/TF-IDF 对比、多模型对比、类别不平衡处理、高频词与判别力分析、停用词消融实验、短文本误判分析、BiLSTM 深度学习模型