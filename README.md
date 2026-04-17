# 广告投放因果效应分析项目

本项目基于 Criteo uplift 数据集，研究数字广告投放对用户访问与转化的增量影响。项目的核心任务不是做纯预测，而是分开回答两个问题：

1. 被分到广告组以后，访问率和转化率是否显著提高。
2. 在实验组内部并非所有样本都真正被曝光的情况下，真实广告曝光本身带来的因果增量有多大。

围绕这两个问题，项目完成了数据清洗、描述统计、随机化平衡检验、ITT 估计、工具变量 / 2SLS 估计、协变量调整回归、异质性分析，并整理成了可复现代码、结果表格、图像和 PDF 报告。当前仓库按公开发布的方式组织：保留代码、结果和报告，不直接跟踪超过 GitHub 单文件限制的原始数据包。

## 项目结构

```text
big-project/
├── data/
│   └── README.md
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── summary.json
├── report/
│   ├── final_report.pdf
│   └── final_report.tex
├── scripts/
│   └── download_data.sh
├── slides/
├── src/
│   └── run_analysis.py
└── README.md
```

## 主要内容

### 1. 数据

- 原始数据文件名为 `data/criteo-research-uplift-v2.1.csv.gz`
- 由于压缩包仍超过 GitHub 普通仓库单文件限制，公开仓库不直接跟踪该文件
- 可在项目根目录运行 `bash scripts/download_data.sh` 自动下载数据
- 分析脚本已经配置为直接读取 `.csv.gz` 文件，无需手动解压

### 2. 代码

- 主分析脚本：`src/run_analysis.py`
- 数据下载脚本：`scripts/download_data.sh`
- 主要功能：
  - 全量读取数据并生成描述统计
  - 计算实验组 / 对照组均值差
  - 估计广告分配资格的 ITT
  - 使用 `treatment` 作为 `exposure` 的工具变量估计 LATE
  - 进行协变量调整回归、样本内 2SLS 和异质性分析
  - 导出表格、图像和汇总结果

### 3. 报告

- LaTeX 源文件：`report/final_report.tex`
- PDF 报告：`report/final_report.pdf`

报告正文包含以下核心部分：

- 研究问题论证
- 数据清洗与分析过程描述
- 识别策略与估计设定
- 实证结果
- 结果讨论
- 小组分工

## 主要输出

### 表格

位于 `outputs/tables/`：

- `group_summary.csv`
- `diff_in_means.csv`
- `wald_iv.csv`
- `adjusted_ols.csv`
- `first_stage.csv`
- `sample_iv2sls.csv`
- `heterogeneity_by_risk_decile.csv`
- `balance_table.csv`

### 图像

位于 `outputs/figures/`：

- `balance_smd.png`
- `effect_estimates.png`
- `heterogeneity_conversion.png`

### 汇总文件

- `outputs/summary.json`

## 如何复现

### 运行分析

在项目根目录执行：

```bash
bash scripts/download_data.sh
python src/run_analysis.py
```

脚本会直接读取 `data/criteo-research-uplift-v2.1.csv.gz`，并重新生成 `outputs/` 下的结果。运行过程中会在 `outputs/intermediate/` 下生成抽样数据文件用于回归估计，这个中间文件默认不纳入版本控制。

### 编译报告

在 `report/` 目录执行：

```bash
latexmk -xelatex final_report.tex
```

## 当前项目结论概览

基于现有结果，可以得到三个直接结论：

- 广告分配资格会显著提高访问率和转化率。
- 当把执行不完全问题校正以后，真实广告曝光的边际效应明显大于 ITT。
- 广告收益并不是均匀分布在所有样本上的，而是更集中在高基线转化概率的人群上。

## 说明

- `slides/` 目录保留了项目形成过程中参考过的课件原件。
- `data/README.md` 说明了公开仓库下的数据获取方式。
- `outputs/intermediate/` 中的抽样 parquet 文件属于可再生中间产物，因此默认不纳入版本控制。
