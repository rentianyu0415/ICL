# Dynamic Rubrics RL for ICL

本项目探索在 ICL（Human-centered Interactive Learning）检索流程中加入一个结构化多模态策略：策略模型读取查询、候选图像和当前检索上下文，输出 JSON 格式的 `accept/reject` 决策及动态属性；接受候选时，将属性反馈重新注入查询，再交给冻结的 ICL-RDE 检索器。训练阶段用 GRPO 对比两种奖励：直接的检索结果奖励，以及同时衡量决策和属性选择的 dynamic-rubric reward。

仓库保留了数据准备、检索状态构建、门控检查、Continued-SFT、两条 GRPO 分支和评测脚本。由于强化学习训练链路复杂且时间有限，本阶段没有取得可报告的性能提升；代码主要用于复现实验设计、检查奖励信号并继续迭代。

## Contents

- `dynamic_rubrics_rl/`: 可安装的 Python 包和训练/评测逻辑
- `scripts/`: 从数据准备到评测的 shell 入口
- `tests/`: 不依赖 GPU 的单元测试
- `pyproject.toml`: 基础依赖及 retrieval/training/test 可选依赖

数据集、外部 ICL/RDE 与 RuscaRL 代码、模型权重和实验输出均不放入 Git。它们应通过本地路径或 Release 资产提供。

## Idea at a glance

1. 冻结官方 ICL-RDE 作为候选检索器。
2. 用 Qwen2-VL 结构化地产生候选接受决策和属性集合。
3. 将属性反馈注入查询，形成可验证的多轮检索动作。
4. 用 outcome-only 与 dynamic-rubric 两个 GRPO 分支做受控对照。

## Setup

需要 Python 3.10+，以及可访问的 Qwen2-VL、官方 ICL LoRA、ICL-RDE 检索器权重和 RuscaRL/VERL 环境。

```bash
pip install -e '.[retrieval,test]'
# 训练时再安装：
pip install -e '.[training]'
```

准备外部资源后，在仓库根目录运行：

```bash
python -m dynamic_rubrics_rl.prepare_data \
  --rstp-zip /path/to/RSTPReid.zip \
  --rda-zip /path/to/RDA_data.zip

python -m dynamic_rubrics_rl.build_states \
  --dataset-root data/RSTPReid \
  --attribute-cache artifacts/attribute_cache.json \
  --icl-repo /path/to/ICL/2025-CVPR-ICL \
  --retriever-config /path/to/configs.yaml \
  --retriever-checkpoint /path/to/best.pth
```

然后依次运行门控、（必要时）Continued-SFT、sanity 和两条 GRPO 分支：

```bash
MODEL_PATH=/path/to/merged_model bash scripts/run_gates.sh
MODEL_PATH=/path/to/merged_model RUSCARL_ROOT=/path/to/RuscaRL-main \
  bash scripts/run_grpo.sh outcome
MODEL_PATH=/path/to/merged_model RUSCARL_ROOT=/path/to/RuscaRL-main \
  bash scripts/run_grpo.sh rubric
```

完整参数可查看各 Python 入口的 `--help` 和 shell 脚本顶部配置。运行基础测试：

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
bash -n scripts/*.sh
```

## Weights

大文件权重不进入普通提交。经过验证的 adapter/checkpoint 可作为 GitHub Release asset 上传，并在 Release 说明中注明：基座模型版本、训练分支、配置文件哈希、数据/状态 manifest 哈希和推理方式。

## License

本仓库代码暂未单独声明许可证；其中使用的 ICL、Qwen2-VL、RuscaRL、数据集及预训练权重分别遵循其原始项目和数据提供方的许可条款。
