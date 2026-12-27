# 实拍照片、标注与复核

## 最终标注与采集记录

完成 51 张原片的逐图复核。41 张有车图最终保留 103 个可辨认的侧视或近侧视汽车目标，10 张无车图均已确认。与初标的 113 框相比，有 8 张照片共移除 10 个框。双人组要求至少 45 张独立照片、8 张空图、60 个汽车实例以及 3 个不同地点或背景，本组覆盖 5 个地点和 4 类背景，采集已达标。[原图](images/) · [最终逐车标签](labels/) · [数据清单](manifest.json)

| 照片主要条件 | 原片 | 有车图 | 空图 | 车辆框 |
|---|---:|---:|---:|---:|
| normal 常规 | 14 | 12 | 2 | 36 |
| light 光照 | 9 | 7 | 2 | 14 |
| background 背景 | 9 | 7 | 2 | 18 |
| scale 尺度 | 9 | 7 | 2 | 16 |
| occlusion 遮挡 | 10 | 8 | 2 | 19 |
| 合计 | 51 | 41 | 10 | 103 |

每张有车照片使用所在条件目录的英文名加数字，例如 [light/light1.jpg](images/light/light1.jpg)。无车图使用 `no car` 加数字，例如 [background/no car2.jpg](<images/background/no car2.jpg>)。各条件目录分别编号并保留原有编号。每张原片只按一个主要条件归档。

拍摄设备为 vivo X100s。拍摄地点按文件夹记录：background 在 12 教学楼前，light 在电气工程学院和人工智能学院停车场，normal 在实验楼和行政楼周围，occlusion 在行政楼附近，scale 在电气工程学院和智能学院楼附近。画面背景分为学院楼周边铺砖停车位、林荫道路及路侧车位、园区步道与铺装广场、学院楼沿街建筑与路侧车位。按日期分，首批 40 张摄于 2026 年 12 月 8 日，第二批 7 张、第三批 4 张均摄于 12 月 10 日。设备和日期依据拍摄者提供的信息。B1、B2、B3 为三批登记代号。[逐图采集登记](capture.csv)


## 登记和标注

重新核对已有框时，在窗口下方的“框号”中选择图上的编号。对应框会以橙色高亮。点“删除选中框”移除该框；切换照片前可点“恢复刚删的框”放回。多个框有改动时，删除一个后请按画面上的新编号重新选择。点“保存并下一张”写入改动，原框全部正确时直接点“下一张”。

从项目根目录运行下列命令。第一条生成或增补 `data/real_data/capture.csv`，保留已有登记，并从可用 EXIF 填入设备和时间。每张图一行，`filename` 为相对于 `images/` 的路径，`group` 初值取自条件目录。登记项包括 `scene`（地点代号）、`background`（例如绿化、栏杆、建筑）、`group`（normal、light、background、scale、occlusion 或 angle）、`device`、`captured_at` 和 `sequence`（同一连续拍摄过程共用代号）。每张图只指定一个主要条件以便比较，车的视角和遮挡另记在框上。

```powershell
python src/real_data.py register
python src/real_data.py annotate
python src/real_data.py validate
```

标注器按 EXIF 方向显示。在画每个框之前选好视角和遮挡，沿可见汽车的左上和右下边界拖动，包含可见车身、车顶和轮胎，排除地面阴影。每辆侧视、近侧视汽车画一个框。多车重叠时分别画，遮挡处不用推测隐蔽车身的完整长度；可辨别的同一辆车分成几个可见片段时，用一个框包住这些片段。框坐标使用转正原图像素，左上包含、右下不包含。点“保存并下一张”按原图的相对路径写入标注，例如 `labels/light/light4.jpg.json`。确认空场景后同样保存，记录的对象列表为空。

视角取 `side`（侧面）或 `near_side`（近侧面）。遮挡取 `none`、`partial`（可见部分约一半以上）或 `heavy`（可见部分不足一半但仍可识别）。极小或重遮挡但仍可辨认的侧视或近侧视车照常标框。混合场景中仅计入可辨认的目标，无法辨认的片段不作为汽车实例。无车图经单独确认。

校验会检查图数、空图、辆数、地点或背景数、主条件、同内容文件、框边界和照片与标签的对应关系，成功后生成 `manifest.json`。文件校验不能识别同车连拍，请按序列人工去重。任何原片或标签变化后重新校验再评价。

## 实拍结果与复核

初版四种方法均已按公开验证集冻结配置运行。原 640 像素主方法检出 6 辆，漏检 97 辆，产生 368 个误检，F1 为 0.0252，AP@0.5 为 0.0249。在 10 张空图中，主方法共产生 19 个误检。逐图对比与归因写在报告第十节。[初版实拍指标](../../results/real/metrics.json) · [错误组图](../../results/real/error_plate.png)

同一批 51 张原片和 103 个标注已用于后续对照。单尺度 224 检出 12 辆。双尺度平衡阈值检出 14 辆，误检 40 个；偏重召回的阈值检出 18 辆，误检 60 个，41 辆主体车中命中 14 辆。配置、逐图预测和耗时见报告第十一至十二节。[四个工作点](../../results/multiscale/evaluation.csv)

以下命令可从保存的原片和最终标签复算实拍实验。

```powershell
python src/real_data.py validate
python src/run_experiments.py real --manifest data/real_data/manifest.json
python src/real_groups.py
python src/error_plate.py --split real
```

`conditions.csv` 按整图条件分组，`object_recall.csv` 按目标大小、视角与遮挡分组。复算方法及环境详见[项目 README](../../README.md)。