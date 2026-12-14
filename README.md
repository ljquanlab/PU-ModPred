# PU-ModPred

PU-ModPred 是用于 m6A、m5C 和 A_to_I 位点预测的模型代码。模型使用中心 201 nt、冻结的 RNA-FM 表征和预计算的 RiNALMo 结构矩阵。`main_masked_naive.py` 是掩蔽正样本的 PU 训练入口。

## 目录

| 路径 | 内容 |
| --- | --- |
| `main_masked_naive.py` | PU 训练入口；默认掩蔽 10% 的正样本 |
| `main.py` | 训练与评估主程序；直接运行时默认不启用 PU |
| `data_loader/`、`model/`、`pu/`、`metrics.py` | 数据读取、模型、PU 流程和指标计算 |
| `data/<mod>/{Train,Val,Test}_501.parquet` | 三种修饰各自的训练、验证和测试数据，共九个文件 |
| `environment.yml` | Python 环境依赖 |

其中 `<mod>` 为 `m6A`、`m5C` 或 `A_to_I`。

## 外部文件

RiNALMo 结构缓存单独提供。将解压后的文件放在 `assets/RiNALMo/<mod>/{Train,Val,Test}_201.npy`，或在运行时通过 `--struct_root` 指定缓存根目录。

本项目不包含 RNA-FM 源码和预训练权重。运行时通过 `--rnafm_dir` 指定可用的 RNA-FM 目录；模型中的 RNA-FM 参数保持冻结。

## 环境

```bash
conda env create -f environment.yml
conda activate PU-ModPred
```

## 运行

在 `PU-ModPred` 目录下运行，例如训练 m6A：

```bash
python main_masked_naive.py --target_mod m6A --gpu 0 \
  --struct_root assets/RiNALMo \
  --rnafm_dir /absolute/path/to/RNA-FM
```

`--target_mod all` 会依次运行三种修饰。默认按五个染色体折训练；其他参数可通过 `python main_masked_naive.py --help` 查看。

## 输出

运行结果默认保存在 `runs/<时间戳>_seq201/`，包括各折的测试结果和汇总指标。可用 `--run_root` 指定其他输出目录。
