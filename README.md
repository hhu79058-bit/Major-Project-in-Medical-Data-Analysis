# 基于机器学习的胎儿健康状态分类与影响因素分析

本项目使用 UCI Cardiotocography 数据集，对胎儿心率监护（CTG）指标进行统计分析和三分类建模。结局变量 `NSP` 包含正常、可疑和病理三类。

## 研究内容

- 数据质量检查和类别分布分析
- 分组描述统计、Kruskal-Wallis 检验、效应量和 FDR 校正
- 多重共线性检查和多项逻辑回归
- 逻辑回归、决策树、随机森林、支持向量机和梯度提升模型比较
- 未加权与类别加权模型比较
- 独立测试集评估、混淆矩阵和置换特征重要性

## 数据来源

数据来自 [UCI Machine Learning Repository: Cardiotocography](https://archive.ics.uci.edu/dataset/193/cardiotocography)。原始 Excel 中的 `CLASS` 是另一套标签，本项目只使用 `NSP` 作为结局变量，并排除 `CLASS` 以避免目标泄漏。

## 运行方法

```powershell
python -m pip install -e .
ctg-analysis --download
```

当前目录已有原始数据时可直接运行：

```powershell
ctg-analysis
```

运行总测试：

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
```

主要结果写入 `outputs/tables/`、`outputs/figures/`、`outputs/models/` 和 `outputs/analysis_summary.md`。

## 研究边界

本项目用于课程学习。模型结果不构成临床诊断依据，统计关联也不代表因果关系。
