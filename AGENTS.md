# LlamaFactory · Agent 说明

项目规范在 `../project-hub/AGENTS.md`，先读它。

## 职责
- 项目的 PT/SFT 训练、预测和模型链（adapter 叠加、合并）。
- conda 环境：`llamafactory`。

## 运行注意事项
- 旧的 `record.md`、`experiment_results.md`、`bricknet-*.md` 原样保留；新的实验登记写到 `../project-hub/experiments.md`，命令写到 `../project-hub/commands.md`。
- 正式实验以最终 YAML 或完整 CLI 为准；WebUI 只用来探索参数。
- 改了 template、thinking、数据版本、`cutoff_len`、packing、像素设置等预处理参数，要换一个新的 `tokenized_path`。
- 其余见 [run-notes.md](run-notes.md)。

## 测试命令
```bash
conda activate llamafactory
make test                       # 全部测试
WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/path/to/test_file.py   # 单个文件
WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/ -k "test_name"         # 按名字筛选
make quality                    # 代码质量检查，不改文件
```

## 上游说明
- 迁移到 `project-hub/` 之前的 agent 说明已改名为 `AGENTS.upstream.md`，原样存档；和项目规范不一致时按项目规范。
- 上游自带的 `CLAUDE.md` 已改名为 `CLAUDE.upstream.md`，它是指向 `.ai/CLAUDE.md` 的软链接。改上游代码时参考它；和项目规范不一致时按项目规范。
