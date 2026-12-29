---
name: classification-finetune
description: 在 LLM-Factory 中根据用户文本、标签和预训练模型微调分类、多标签或回归任务，适配 GPU xFormers、昇腾 NPU Fusion Attention 或显式请求的 FlashAttention，支持评估、预测和恢复训练。
---

# 分类微调全流程（run_classification.py）
## 必须先检查数据隔离

任何试跑、训练、续训或评估前，先执行 [数据隔离红线](references/data-isolation.md)。严禁验证集、测试集、OOT 及其衍生样本进入训练。OOT 仅限方案冻结后独立评估。发现泄漏或关键划分不明时停止并报告。此规则优先于下文和新手示例。

首次使用、用户说“带我训练”或只描述业务目标时，完成隔离检查后读并执行 [新手引导](references/beginner.md)，试跑使用独立目录，以该指南为准。
## 从文本开始

用户只需描述任务并给出数据、预训练模型位置。例如「用 /data/comments.jsonl 的 text 和 label 微调 /models/base 做三分类，自动选加速」。从仓库根目录执行，先看 configs/example_cls.yaml 和 run_classification.py。报告数据规模、标签分布、模型类型及运行环境，只追问无法从输入确定的信息。

- 检查空文本、缺失标签、重复文本跨集泄漏、各类样本数。只有无标签文本时先确认监督信号。单文件按用户认可的规则划分验证集，记录随机种子，按实体或时间隔离有依赖的样本。保留原文件。
- 显式设置 text_column_names 和 label_column_name；分类用整数类别，列表标签用 JSON 数组，连续目标设置 do_regression: true。浮点标签需确认语义，默认分类逻辑会转整数。确认 tokenizer 能处理给定文本或 token。
- 训练前执行 [后端选择和模型适配](references/attention.md)。仅交付代码时无需权重，说明待验证项。预测和恢复优先复用已保存的模型实现及标签映射。
- 交付任务 YAML、适配代码位置、实际验证结果、启动命令和输出路径。只要求生成方案时停在交付；要求训练时遵循用户的试跑选择，再按实际可见卡数启动。


按顺序执行下列环节。跳步是训练任务翻车的主要来源——配置错误往往要等到
第一个 epoch 结束才爆，浪费的是小时级时间。

## 1. 先确认三件事（缺一就问，不要猜）

1. **目标**：训练新模型 / 只出预测 / 只评估已有 checkpoint？
2. **数据**：路径 + label 形态。label 是整数 → 单标签分类；浮点 → 确认是否回归；
   列表 → 多标签。这决定 problem_type 与指标，猜错整个任务就错了。
3. **模型**：只加载用户指定的预训练模型。缺路径就询问，缺权重就停止微调。禁止使用模板默认模型、自动下载替代模型或随机初始化主干。新任务头可按任务初始化。

## 2. 编写配置

- **从最接近的模板复制改**，不要从零写：
  - `configs/sft_cls_full.yaml` — 训练完整版（含 8 卡生产参数注释，推荐起点）
  - `configs/example_cls.yaml` — 训练精简示例
  - `configs/predict_only.yaml` — 纯预测最小配置（另有 `predict_cls_full.yaml` 全字段版）
  - 多验证集：任一训练模板 + `validation_files` 写逗号分隔路径即可
- CLI 参数优先级高于 YAML：临时实验参数走 CLI，验证有效后再沉淀进 YAML。
- 按模式核对必填项：

| 模式 | 必填 | 可省 |
|---|---|---|
| 训练 | `train_file` + `validation_files`（无豁免，缺了直接报错） | `test_file` |
| 纯预测 | `do_predict: true` 且 `do_train`/`do_eval: false` 且**不写** `train_file` | test 可不带 label 列，label 从 ckpt 的 config.label2id 读 |

- `metric_for_best_model` 必须与 `metric_name` 匹配：单验证集 `eval_auc`；
  多验证集必须带 split 前缀 `eval_validation_0_auc`。格式不符起跑后才报错。
- 回归任务配 `load_best_model_at_end` 时记得 `greater_is_better: false`（mse 越小越好）。

## 3. 由用户选择是否试跑

已明确选择时直接遵循。未说明且准备启动时问一次：「要先试跑吗？可以选先试跑再正式训练、只试跑、直接正式训练。试跑能提前发现配置问题，也能估算验证需要多久。」等待选择期间可检查数据和配置。所有模式都要执行数据隔离检查。直接正式训练时跳过额外训练和测速，使用正式运行中的观测更新估计。

选择试跑时，沿用正式入口和硬件，使用独立配置、独立输出目录和有代表性的小样本。按新手指南跑两步并触发验证和保存。两步只能检查流程；需要测速时向用户说明额外开销，采集稳定训练步和有代表性的验证批次。只试跑则交付结果和正式命令后停止。先试跑再训练时检查通过后使用正式配置和全新正式目录。

## 训练耗时预估

按 [分阶段耗时估算](references/runtime.md) 调用 scripts/estimate_time.py。启动前说明可用依据，启动后分开计算纯训练、周期验证、额外末尾评估和保存。首次验证与保存完成后更新预计完成时间。进度条仅作参考。

注意 UNK 检查的行为：脚本自动对 raw_datasets 里**所有 split** 各采样 100 条，
UNK 占比超 10% 直接终止并标注 split 名。这几乎总是 tokenizer 与数据语言不匹配
（如英文 tokenizer 配中文数据）——正确动作是核对用户模型配套的 tokenizer 和输入格式，与用户确认后修正。

## 4. 默认使用全部可见加速卡

先执行 [单机多卡启动](references/distributed.md)。在实际训练节点检测所选设备类型的可见卡数，默认全部用于训练，常见为 8 张，按实测数设置 NUM_DEVICES。NPU 采用 Fusion Attention 和 HCCL，GPU 采用 xFormers 和 NCCL；FlashAttention 遵循显式请求规则。同一次训练使用一种设备类型。用户明确指定卡数、卡号或调度器限制时遵循这些限制。

多卡由 torchrun 启动，每卡一个进程，由 Trainer/Accelerate 按 LOCAL_RANK 绑定设备。试跑与正式训练采用相同的卡数和分布式方式。只有一张可见卡时直接用 Python 启动。检测不到可用加速卡时说明情况，由用户决定是否使用 CPU。

- 启动前告知设备类型、实际卡数、每卡批量、梯度累积和有效总批量。
- 训练日志自动写入 output_dir/train.log。核对 WORLD_SIZE 等于实际卡数，各 rank 已绑定不同的卡并进入训练。
- 不要用管道或缓冲包装 stdout；保留进度显示。验证、保存和预计完成时间按多卡实测更新。

## 5. 监控与恢复

- 看进度：`tail -f <output_dir>/train.log` 或 TensorBoard
  `tensorboard --logdir <output_dir>/runs`。
- 中断后重跑同命令会尝试恢复最新 checkpoint，并核对 run_manifest.json。缺少记录的旧实验需要核实来源后迁移记录，数据或模型改变则使用新实验目录。
- 多卡无 INFO 日志是正常的（非 rank0 只输出 ERROR）。

## 6. 指标解读（重要语义）

- **AUC/KS 自 2026-11 起在 softmax 概率上计算**（更早版本在 raw logits 上算）。
  与历史实验数字不可直接比较——对比旧实验必须同版本重跑，不要混表。
- 二分类 `metric_name: auc` 自动附带 ks；ks 仅支持二分类。
- 多标签的 auc/ks 按标签逐个输出：`auc_{label}`、`ks_{label}`。
- 多验证集指标形如 `eval_validation_0_auc`，逐 split 独立，别只看汇总。

## 7. 预测输出

- 输出 `output_dir/predict_results.csv`，保留原始非文本列（移除 label 和显式排除列），预测字段按任务区分
  （二分类 = 正类概率；多分类 = prediction_label 与 prediction_prob；多标签 = 各标签的 {label}_prob；回归 = 预测值）。
- 多测试集（`test_file` 逗号分隔）→ `predict_results_test_0.csv`、`predict_results_test_1.csv` ...

## 8. 调优与排障

显存不够、太慢、padding 与注意力后端（`pad_to_max_length` × 模型侧
`unpad_inputs`/`use_memory_efficient_attention`）如何搭配 → 读
`references/config-guide.md`。

数据格式细节（CSV/JSON 列要求、多标签写法）与既有排错表 → 仓库根
`CLAUDE.md` 的「数据格式 / 常见问题 / 故障排查」章节，不要凭记忆写数据文件。

## 9. 边界

- **多分类**（整数 label 且类别 > 2）优先用专用脚本 `run_multiclass_classification.py`
  （eval 同时输出 accuracy + AUC，无需 metric_name 二选一），配置参考
  `configs/mc_cls_example.yaml`；本 skill 同时覆盖这两个分类入口，试跑和正式训练保持同一入口。
- MLM 继续预训练（run_mlm.py）不在本 skill 范围。
- `run_classification_official.py` 是 HF 原版参考副本，不用于日常训练。
- 修改训练脚本本身（加功能/改逻辑）不是本 skill 的用途——那是代码任务。

## 工作空间与实验约束

技能随项目使用。先从技能位置或当前工作目录向上定位同时包含 run_classification.py 和 configs 的仓库根目录，再在该目录运行。禁止依赖 71 的路径或解释器。检查当前 Python、torch、Transformers、驱动、扩展库、可见卡和磁盘余量，优先使用团队已有环境。

禁止擅自替换用户模型、修改原数据、为提高指标删除难例、覆盖旧产物或改变公共依赖。ignore_mismatched_sizes 只允许明确的新任务头变化，必须逐项核对主干权重。每次实验保存配置、数据来源、标签映射和模型来源。训练未结束时报告实际状态。

多分类专用入口为一般任务显式设置 auc_mode: ovr，使用 macro OVR AUC。兼容旧任务的 auto 模式在四分类时沿用 ID 0 对其余类别的业务 AUC，只有用户确认该语义时使用 merged_zero。记录 AUC 定义后再比较实验。
