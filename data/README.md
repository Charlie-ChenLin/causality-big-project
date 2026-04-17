# Data Directory

公开仓库不直接跟踪原始数据文件，因为 `criteo-research-uplift-v2.1.csv.gz` 压缩后仍超过 GitHub 普通仓库单文件限制。

在项目根目录执行下面的命令即可重新下载数据：

```bash
bash scripts/download_data.sh
```

脚本会把数据保存为：

```text
data/criteo-research-uplift-v2.1.csv.gz
```
