# CTG 分析结果摘要

## 数据质量

- 有效样本：2126 条
- 输入特征：21 个
- 缺失值：0 个
- 完全重复记录：12 条
- 类别分布：正常 1655，可疑 295，病理 176

## 最终模型

- 模型：gradient_boosting
- 类别权重：unweighted
- 测试集准确率：0.951
- 测试集平衡准确率：0.888
- 测试集 Macro-F1：0.915
- 测试集 Macro-AUC OvR：0.984

## 交叉验证前三名

| model | weighting | macro_f1_mean | macro_f1_std | balanced_accuracy_mean | accuracy_mean |
| --- | --- | --- | --- | --- | --- |
| gradient_boosting | unweighted | 0.9050 | 0.0128 | 0.8862 | 0.9465 |
| random_forest | balanced | 0.8923 | 0.0093 | 0.8808 | 0.9388 |
| random_forest | unweighted | 0.8869 | 0.0137 | 0.8623 | 0.9376 |

## 最重要的五个特征

| feature | importance_mean | importance_std |
| --- | --- | --- |
| ALTV | 0.1781 | 0.0163 |
| ASTV | 0.1526 | 0.0185 |
| Mean | 0.1044 | 0.0124 |
| AC | 0.0682 | 0.0147 |
| MSTV | 0.0348 | 0.0070 |

## 解释边界

结果反映该数据集内的统计关联和预测表现，不证明因果关系，也不能直接用于临床诊断。