# LlamaFactory 运行注意事项

## 启动方式
- CLI 和 WebUI 最终都进入同一个 `llamafactory-cli train`。WebUI 把表单保存为 `training_args.yaml`，再用 `Popen` 启动 CLI 子进程，不是另一套训练实现。
- 复现以最终 YAML / CLI 参数为准，不凭界面截图或 WebUI 的缓存状态。正式实验保存可版本化的 YAML 或完整 CLI。
- 推荐流程：在 `data/dataset_info.json` 注册数据 → 定下 model、template、dataset、cutoff、packing、thinking、多模态像素和训练超参 → 用 preview/dry-run 检查最终参数 → 启动。
- CLI 调用链：

```text
cli.py::main() -> launcher.py::launch() -> train/tuner.py::run_exp()
-> hparams/parser.py::get_train_args() -> tuner.py::_training_function()
-> train/sft/workflow.py::run_sft() -> sft/trainer.py::CustomSeq2SeqTrainer -> trainer.train()
```

- `run_sft()` 主流程：

```text
load_tokenizer() -> get_template_and_fix_tokenizer() -> get_dataset() -> load_model()
-> SFTDataCollatorWith4DAttentionMask -> CustomSeq2SeqTrainer -> trainer.train()
-> save_model() / save_metrics() / save_state() -> plot_loss()
```

## 模板与 thinking
- `qwen3_5_nothink` 是普通模板；用于 action-only，或把显式 `<think>` 当作普通监督文本的实验，配合 `enable_thinking=false`。
- `qwen3_5` 是 reasoning 模板，只在实验明确研究模型原生 thinking 时使用。
- Stage 2 的 `<think>/<action>` 是项目定义的 assistant label schema，不等于开启 Qwen 原生 thinking。
- 改 template 或 thinking 语义会改变 tokenization 和监督边界，要用新的 tokenized cache 和新的实验编号。

## `tokenized_path` 缓存
- 目录已是有效的 Hugging Face dataset 时直接 `load_from_disk`，其它数据参数不再作用于缓存内容；目录不存在时从原始数据预处理，再 `save_to_disk` 到该路径。相关代码：`src/llamafactory/data/loader.py::get_dataset`、`has_tokenized_data(...)`。
- 下列任一项改变，换一个新的 `tokenized_path`：
  - dataset 或数据版本；
  - model / tokenizer / template；
  - `cutoff_len`、packing、`enable_thinking` 或 loss-mask 语义；
  - 多模态 image/video 像素设置；
  - `max_samples`、采样策略，或影响样本顺序、字段的预处理。
- 目录名写出关键身份（数据版本、模型、模板、长度、图像像素），例如 `BrickNet-MM-SFT-10000_qwen35-08b_nothink_len4096_img589824`。
- 仍被实验引用的 cache 不删除、不复用来"刷新"数据。
- 不设 `tokenized_path` 时不走 `load_from_disk`，但 `dataset.map(...)` 仍可能用 Datasets 自己的 map cache（`load_from_cache_file=(not data_args.overwrite_cache)`），可控性不如显式设置。

## 只预处理与正式训练
- 可以用 `llamafactory-cli train` 关掉训练、评估、预测来只做预处理，不需要 LoRA、学习率、epoch、batch size、optimizer、`save_steps` 等训练参数：

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train \
  --stage sft --do_train False --do_eval False --do_predict False \
  --model_name_or_path Qwen/Qwen3.5-0.8B \
  --preprocessing_num_workers 16 \
  --template qwen3_5_nothink --enable_thinking False \
  --dataset_dir data --dataset BrickNet-MM-SFT \
  --cutoff_len 4096 --max_samples 10000 --packing False \
  --image_max_pixels 589824 --image_min_pixels 1024 \
  --video_max_pixels 65536 --video_min_pixels 256 \
  --report_to none --output_dir saves/preprocess_only --trust_remote_code True \
  --tokenized_path .llamafactory_cache/tokenized_dataset/BrickNet-MM-SFT-10000_qwen35-08b_nothink_len4096_img589824
```

- `run_sft()` 先 `get_dataset()` 再 `load_model()`，所以关掉训练后数据处理完仍可能加载模型、初始化 trainer，不是最轻量的方式；也可以用项目已有的 cache builder 或 launcher preflight。
- 第一次用某个新 `tokenized_path`：原始数据 → 预处理/tokenize → `save_to_disk` → 训练；之后同一路径：`load_from_disk` → 训练。
- 正式训练前确认：
  - loader 实际选中预期的 registry entry 和数据版本；
  - tokenized cache 与当前参数身份一致；
  - processor audit 无错误、没有未经允许的截断；
  - output directory 不会覆盖另一个实验；
  - parent model / adapter 链正确；
  - 实际 GPU 数、micro batch、梯度累积和有效全局 batch 与登记一致。

## 数据版本 v1 / v2
- `bricknet_dataset_version` 默认 `v1`。对已物化的 BrickNet SFT/VAL/RL 数据显式设 `v2` 时，选对应的 `_v2` registry entry，并隔离没有显式版本后缀的 tokenized cache。
- 这个开关只改数据和媒体版本，不改 Stage 2 label schema、output directory 和 adapter。
- PT 没有 official v2 entry，PT 配置继续用 `v1`。
- 数据语义见 `../lego-dochub/topics/data-bricknet-mm.md`。

## SFT 配置
- `train_on_prompt=false`：只监督 assistant response；多轮自定义 mask 要由明确的数据或训练实现验证。
- `packing=false`：用于要保持每条多模态轨迹边界的实验；开 packing 要重新核对 loss 和 attention 边界。
- `cutoff_len`：多模态 image token 也计入上下文，不能只按文本字符估算。
- `freeze_vision_tower` / `freeze_multi_modal_projector` 是实验变量，改了就是新实验。
- LoRA parent 链：在已有 adapter 上继续训练，和"先合并 parent、再新建 adapter"是不同的 treatment，要区分。

## 预测与评测
- 预测配置定下 adapter、VAL 数据版本、seed、temperature、top-p/top-k、最大生成长度和 template。
- 预测完成不等于评测完成；统一 evaluator 的结构、渲染/视觉和 alignment 各层按该实验协议跑完，结果才能登记。
- OOM 时先降 eval batch、worker、renderer 并发，或用项目支持的低显存加载参数；仍失败的单项 metric 留空，不用旧 renderer 或其它数据版本的值补。

## 环境
- 用 `llamafactory` 环境。仓库自己的代码不导入 bricknet，环境里不装 bricknet，也不加激活钩子；需要 bricknet 的步骤由脚本启动 `bricknet` 环境的 python 完成。
- 装了 `liger-kernel`，因为 text8m 的训练 YAML 开了 `enable_liger_kernel`。
- 训练 YAML 写了 `flash_attn: fa2`。换环境后确认 flash-attn 装没装：
  ```bash
  conda run -n llamafactory python -m pip freeze | grep -i -E 'flash|liger'
  ```

## PT-exp2 text8m
- 语料放在 `data/bricknet_pt_exp2/`：`text8m/` 下 31 个分片和 `manifest.json`（约 34 GiB），`val/PT-exp2-text-val1000.jsonl`。
- `text8m_train/` 是只含分片的视图目录，不同步，换机器后重建：
  ```bash
  cd ../BrickNet
  conda run -n bricknet --no-capture-output python data_preprocess/build_bricknet_text8m.py prepare-view
  ```
- 同步后按 `manifest.json` 逐分片核对，期望 `shards 31 rows 7698261 mismatch 0`；作业脚本见 `../lego-dochub/setup.md` 第 2 节第 15 步。
- `manifest.json` 的 `sources` 能看出用的是哪版原始数据：原版 `paths_pt` 是 172,329,009,076 字节，update 版是 170,973,699,906 字节。
- tokenized 缓存（UM 上同类缓存约 65 GB）：launcher 带 `--execute` 时自动构建，也可以先在 CPU 作业里单独建：
  ```bash
  HF_HUB_OFFLINE=1 conda run -n llamafactory --no-capture-output python scripts/build_tokenized_cache_with_length.py \
    --config examples/train_lora/qwen35_08b_bricknet_pt_exp2_text8m.yaml --num-proc 4
  ```
- 开跑前还要处理的事见 `../lego-dochub/handoffs/2026-12-22-nus-text8m-prereqs.md`。

## launcher
- launcher 按直接占卡写（`--gpus 0 1`），在 PBS 下的行为没有验证。
- text8m 的冻结配置是每卡 batch 16、全局 32；改了就是新配置。
- launcher 里 BrickNet 和 ms-swift 的位置从脚本所在的仓库推出（`../BrickNet`、`../ms-swift`），conda 环境的解释器和 HF 缓存按家目录找。训练 YAML 的 `media_dir` 和 `data/dataset_info.json` 的 `file_name` 是相对路径，`llamafactory-cli` 在仓库根目录下运行。
- text8m launcher 的缓存和临时目录默认在家目录下，设 `TEXT8M_RUNTIME_ROOT` 可以换位置。
- `tmp_bash/` 和 `data/` 下各 manifest、审计报告里的旧绝对路径是历史记录，不改。
- launcher 和 cache builder 按 `../lego-dochub/AGENTS.md` 的"不过度防御"处理哈希：只记录，不拦截。脚本里没有写死的哈希常量，不重算大文件哈希，不钉 GPU 号、绝对路径和软链接与否。
- 仍然会拦的：必需的文件和目录不存在、行数或样本数不对、audit 报告有错误或截断、tokenizer 特殊 token 不符、基座 revision 不符、输出已存在。
- tokenized cache 是否可用按字段判断：模型名和 revision、数据集名和 registry 条目、预处理字段、行数、列和长度校验。改了别的预处理参数要换新的 `tokenized_path`。`--refresh-manifest` 已删除。
- registry 条目里的 `file_name` 只比最后两段（所在目录名和文件名），其余字段全比。改路径之前建的 cache、别的机器上建的 cache 不会因为路径写法被判过期。
- 长度的全量核对只在 builder 建完 cache 后做一次，结果记在 cache 的 manifest 里；text8m launcher 启动时看这条记录，不再重扫。要手动重扫，用 `scripts/build_tokenized_cache_with_length.py --check-only --full-length-validation`。
- 下游 launcher 的 `--gpus` 可以填任意卡号。
- rowbal launcher（`scripts/launch_bricknet_pt_exp2_mm_rowbal_cont3.py`）的训练可以用任意张卡，只要求每卡 batch × 梯度累积 × 卡数等于 16，因为后面按 16 算每个 epoch 的 checkpoint 步数；实际拆法记在 run manifest 的 `batch` 里。预测和评测仍然只用一张卡。cache 的逐行长度核对只在 `prepare-cache` 建完 cache 后做一次，启动训练时只看行数和列。
- Stage 8 训练从哪些 adapter 开始，由训练 YAML 的 `adapter_name_or_path` 决定，launcher 只检查它们存在。评测 launcher 里 R1-S、R1-C、R1-B 的 adapter 组合是写在脚本里的实验定义；换起点训练的 Stage 8 是新实验，要在那里加一行。
- Stage 8 的数据和报告是从别的机器同步来的也能用：build report 里记的 Stage 5 报告路径在本机不存在时，评测 launcher 到本机 `../BrickNet` 下的同一相对位置找；token audit 里记的 boundary plan 路径不存在时，训练 launcher 到 audit 报告旁边找同名文件。

## checkpoint 与 adapter
- 只做 adapter 推理：带 `adapter_config.json` 和 `adapter_model.safetensors` 即可。
- 续训：要完整 checkpoint（adapter、optimizer、scheduler、RNG、trainer state），重建 tokenized cache 后用 `resume_from_checkpoint` 继续。
- UM 上主链 adapter 在 `saves/Qwen3.5-0.8B-Thinking/lora/` 下的 `train_PT_exp0_qwen35_08b_ep3_bs2_ga8_lora64` 和 `train_exp3_qwen35_08b_pt_sft1w_ep3_bs2_ga8_lora64`。
- UM 上 `data/BrickNet-MM_{PT,SFT,VAL}.json` 和 `data/images` 是指向 `../../BrickNet/outputs_preprocess/BrickNet-MM/...` 的相对软链接，换机器时一起重建。
