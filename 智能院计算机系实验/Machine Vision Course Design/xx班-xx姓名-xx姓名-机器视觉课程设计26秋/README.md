# 机器视觉课程设计：汽车目标检测

xx班　xx姓名（xx学号） - xx姓名（xx学号）

[课程设计报告](xx班-xx姓名-xx姓名-机器视觉26秋.docx)　[公开数据与分区](data/public/README.md)　[实拍与标注](data/real_data/README_data.md)　[AI 使用情况表](ai_usage/AI使用情况表.docx)

## 先看结论

公开测试 60 图、69 辆，校园实拍 51 图、103 辆，其中 10 图无车。评价按分数降序逐车匹配，IoU ≥ 0.5，AP 为精度包络积分。公开图同时给出官方位置还原的窗口和补标的可见框。与实拍比较请看可见框列。原版 Java 评分单独存放。

| 冻结方案 | 公开窗口 F1 | 公开可见框 F1 | 实拍 F1 | 实拍 TP/FP/FN | 主体车命中 / 41 |
|---|---:|---:|---:|---|---:|
| 初版主方法 | 0.8951 | 0.7832 | 0.0252 | 6/368/97 | 0 |
| 双尺度均衡 | 0.9037 | 0.7556 | 0.1783 | 14/40/89 | 11 |
| 传统新均衡 | 0.9173 | 0.6917 | 0.1918 | 14/29/89 | 9 |
| 传统新召回 | 0.9037 | 0.6963 | 0.2013 | 16/40/87 | 11 |
| NanoDet 整图 | 0.5098 | 0.6013 | 0.6082 | 52/16/51 | 40 |
| NanoDet 分块 F1 | 0.5692 | 0.6923 | 0.6329 | 50/5/53 | 38 |

传统主线保留两种基线、困难负样本挖掘前后、纹理副方法及首次实拍评价。扩展包括局部模板、邻窗投票、固定预算自适应搜索、轻量深度检测。NanoDet 使用外部预训练权重。后续调整的参数均在公开验证数据上选择，实拍前后比较共用现有照片。主体指每张有车图的最大标注框。[逐图对照](results/nanodet_tune/per_photo.csv) 中 hit_ids 按各图标签从 1 编号，primary 为主体命中标识，空图留空。

## 免下载复核

从本目录运行。仅需 Python 3.12 标准库，不需要 UIUC 原图、外部权重、GPU 或 Java。

```powershell
python -S src/verify_results.py
```

预期最后一行为 `PASS: 129 archived evaluations ...`。项目提供的是 129 行汇总的复算，包含不同分组和口径。脚本从存档逐框预测独立检查 IoU、精度包络 AP、空图误检、清单分离、补标、模型和参数文件校验值，以及新增选参结果。它不重新计时。重训可能改变模型字节或分数，应在副本中依次重建相关配置和结果。

## 环境与数据准备

原实验使用 Windows 11、AMD Ryzen 9 7945HX、Python 3.12.10 和 CPU 推理。依赖锁定见 [requirements.txt](requirements.txt)。建议在本目录的上一级保存虚拟环境与下载缓存。

```powershell
python -m venv ..\.venv
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\Activate.ps1
```

本机已有环境可直接激活。若不使用激活脚本，把下面的 `python` 换成 `..\.venv\Scripts\python.exe`。只使用附带的传统模型检测实拍时，无需获取公开图像。

```powershell
python src/prepare_data.py --fetch
python src/real_data.py validate
```

第一条从 [UIUC 发布页](https://cogcomp.seas.upenn.edu/Data/Car/) 获取官方包，校验后重建清单。第二条从实拍登记和逐图标签验证并重建清单。`data/public/` 仅含说明、清单、补充标注和分组记录。`data/real_data/` 下的 `images/` 与 `labels/` 一一对应，另有 `capture.csv`、`manifest.json` 和 `README_data.md`。重新标注用 `python src/real_data.py annotate`，修改后重新校验，所有相关实拍结果需重算。

`UIUC_CACHE` 可指定外部缓存目录，默认 `../data/`，内含 `CarData.tar.gz`、`CarData/` 和可选 `object_detection_nanodet_2022nov.onnx`。原始公开图片、外部权重和虚拟环境不随作业打包。NanoDet 首次需要联网，可用下文的 `--fetch`。手动下载时将 [OpenCV Zoo 模型](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx) 放入同一缓存目录，SHA-256 见 [配置](configs/nanodet.json)。原版位置评价另需 Java 运行环境，本机为 OpenJDK 25。

## 单图演示

```powershell
python src/predict_final.py data/real_data/images/scale/scale3.jpg --method recall --output ../hog_demo.jpg
python src/predict_final.py data/real_data/images/scale/scale3.jpg --method f1 --fetch --output ../nano_demo.jpg
```

`balanced`、`recall` 对应表 30 的传统新均衡和新召回。`nano` 对应表 26 的 NanoDet 整图，`f1`、`f2` 对应表 31 的两个分块工作点。省略 `--output` 时只输出坐标和得分。只使用可信项目中的模型文件。

```powershell
python src/run_experiments.py predict --method main --image ../data/CarData/TestImages/test-0.pgm
python src/run_experiments.py rescore --method main --manifest data/public/public_test.json --predictions results/public_test/main_predictions.json
python src/multiscale_experiment.py predict --mode recall --image data/real_data/images/scale/scale3.jpg --output-image ../dual_demo.jpg
```

前两条的 `--method` 可选 `template`、`hog`、`main`、`side`，复评时更换对应的预测文件。第三条使用第十二节方案，`--mode` 可用 `balanced`、`recall`、`previous224`。

## 按顺序重建实验

以下相对路径均以本目录为起点。分步执行，`select` 选参并写入 `configs/`，`evaluate` 用已保存的配置复评。已附推理结果和项目训练的模型，复算前可先做免下载核验。

### 基线、主副方法、参数与消融

```powershell
python src/run_experiments.py baseline
python src/run_experiments.py tune
python src/mining_study.py
python src/run_experiments.py public
python src/error_plate.py
python src/extension_examples.py
python src/run_experiments.py real --manifest data/real_data/manifest.json
python src/real_groups.py
python src/error_plate.py --split real
```

- `baseline` 生成 [基线诊断](results/validation/baseline.json)。`tune` 重训主副方法，生成 [4 组单因素实验](results/validation/parameters.json)、[4 组消融](results/validation/ablations.json)及[阈值重校准](results/validation/ablations_recalibrated.json)。[挖掘上限实验](results/validation/mining_study.json)另列数量影响。四个正式模型在 [models](results/models/)。
- [公开测试](results/public_test/) 保存四法预测、挖掘前预测、NMS 前后、两项扩展、PR 和误例图。`extension_examples.py` 在内存中重建对照，核对归档后绘图。
- [校园实拍](results/real/) 保存四法结果、拍摄条件和属性分组。两套 `examples/` 分别保存单例与诊断记录，组图读取前八例。

### 输入尺度、增强训练和逐阶段追踪

```powershell
python src/scale_normalization.py select
python src/scale_normalization.py evaluate
python src/error_plate.py --split scale_normalization
python src/robust_training.py
python src/multiscale_experiment.py select
python src/multiscale_experiment.py evaluate
python src/multiscale_figure.py
python src/stage_audit.py
```

[输入尺度结果](results/scale_normalization/evaluation.csv)、[双尺度评价](results/multiscale/evaluation.csv)和[漏检阶段](results/stages/summary.csv)对应报告第十一、十二节。`results/stages/objects.json` 可逐车查候选、分数和 NMS 去向。复用追踪文件制图可执行 `python src/stage_audit.py --figure-only`。

### 固定预算、轻量网络、统一可见框及调参

```powershell
python src/budget_study.py select
python src/budget_study.py evaluate
python src/nanodet_study.py select --fetch
python src/nanodet_study.py evaluate
python src/visible_study.py
python src/box_calibration.py select
python src/box_calibration.py evaluate
python src/traditional_tune.py select
python src/traditional_tune.py evaluate
python src/nanodet_tune.py select
python src/nanodet_tune.py evaluate
python src/final_review.py
python -S src/verify_results.py
```

[固定预算](results/budget/evaluation.csv)、[整图 NanoDet](results/nanodet/evaluation.csv)、[可见框与官方窗](results/visible/evaluation.csv)、[边界校准](results/visible/calibration.csv)、[传统调参](results/traditional_tune/evaluation.csv)和[分块调参](results/nanodet_tune/evaluation.csv)对应第十三至十六节。`final_review.py` 生成调参 PR、逐图命中和实拍相似图检查表。各项耗时受负载影响。分组与总表应在同一次运行的预测上计算。

### 可选的原版 Java 位置评价

```powershell
java -version
python src/official_uiuc.py --split scene_val
python src/official_uiuc.py --split public_test
python src/multiscale_official.py
```

[原版评价](results/official_uiuc/)与[双尺度原版结果](results/multiscale/official_uiuc.csv)单列，不用于计算课程 AP。

## 报告和附件

本目录保留实验报告 `xx班-xx姓名-xx姓名-机器视觉26秋.docx`。

[AI 使用表](ai_usage/AI使用情况表.docx)附个人核对事项、模型和日志位置。
