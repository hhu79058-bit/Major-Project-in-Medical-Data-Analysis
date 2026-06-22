# 数据说明

## 来源

- 数据集：Cardiotocography
- 提供方：UCI Machine Learning Repository
- 数据集编号：193
- 官方页面：https://archive.ics.uci.edu/dataset/193/cardiotocography
- 下载地址：https://archive.ics.uci.edu/static/public/193/cardiotocography.zip
- 许可：Creative Commons Attribution 4.0 International（CC BY 4.0）
- 本地下载日期：2026-06-23

## 本项目使用范围

原始文件为 `data/raw/uci_193/CTG.xls`。项目读取 `Data` 工作表中的 21 个 CTG 数值特征，并将 `NSP` 作为三分类结局：

- `1`：正常
- `2`：可疑
- `3`：病理

原始文件中的 `CLASS` 是另一套分类标签，本项目不将其作为输入特征，避免目标泄漏。

## 数据质量

- 有效样本：2126 条
- 输入特征：21 个
- 缺失值：0 个
- 完全重复记录：12 条
- 类别分布：正常 1655、可疑 295、病理 176

12 条完全重复记录被保留。数据中没有患者标识，无法判断它们是重复录入还是不同病例的相同测量结果。课程报告需要把这一点列为数据限制。

