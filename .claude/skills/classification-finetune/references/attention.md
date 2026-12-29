# 在训练节点选后端

从仓库根目录用训练进程的 Python、容器和可见卡运行。71 等登录机的结果只代表本机。先从模型配置读取 head_dim 和精度，替换下面示例值。

    python .claude/skills/classification-finetune/scripts/attention.py --head-dim 64 --dtype float16

默认优先可用 NPU → torch_npu.npu_fusion_attention，其次 CUDA → xformers.ops.memory_efficient_attention。双设备尊重用户指定的 --device cuda 或 --device npu。只有用户明确指定 FlashAttention（包括 flash-attenion）才加 --flash --device cuda。不要因依赖已安装自动选择 FA2。这里控制的是显式调用的 API，xFormers 内部自行调度内核。

以退出码 0 且最后 JSON tested=true 为算子测试通过。CPU eager 仅用于功能调试。失败时报告设备、解释器、包和报错，检查驱动、torch 与扩展版本、精度和 head_dim；先征得同意再更换环境或回退。V100 使用 fp16，仓库 FA2 要求 sm80+。

后端确定后，按 [单机多卡启动](distributed.md) 读取实际可见卡数并默认使用全部卡。算子探测本身为单进程，训练启动采用对应的分布式方式。

## 改造给定模型

1. 读取用户模型 config.json、auto_map、原始 modeling 和配置类。确认 run_classification.py 的 AutoModelForSequenceClassification 能加载它。保留原 tokenizer、位置编码、分类池化、投影参数名和形状。仅为可信且审查过的自定义代码开启 trust_remote_code。
2. 在独立任务目录复制用户模型代码和配置，运行时让 model_name_or_path 指向含用户权重的适配目录（可本地链接权重和分片索引），tokenizer_name 指向原目录。保持 auto_map 与实际模块对应；原生 HF 模型新增自定义类时验证 AutoConfig 和分类类解析。不要覆盖共享模型或直接替换整个架构。
3. 三个参考实现分别是 models/gte-new/modeling.py（xFormers）、models/gte-new-orig-npu/modeling.py（NPU）、models/gte-new-fa2/modeling.py（显式 FA2）。只移植适用的 attention 逻辑。NPU 示例的 BSND + length 需要验证跨样本隔离，FA2 示例可能静默走 SDPA。
4. 普通双向等头自注意力可将 scripts/attention.py 复制到任务模型目录，使用相对导入 from .attention import attention。在位置编码后、输出投影前调用 attention(q, k, v, valid, self.dropout.p if self.training else 0.0, backend)，backend 固定为探测结果字符串。输入连续 BSND，valid 为原始二维 1/0 mask 转 bool，True 表示有效，禁止直接转换加性 mask。输出同布局，保留原 padding 输出处理。此实现使用标准缩放和显式 padding；长序列注意二次方 mask 开销。GQA、局部窗口、相对偏置、特殊缩放、预先打包或要求 attention 权重时需单独适配，无法保持语义时向用户说明。
5. 用 output_loading_info=True 检查加载，只有预期新增任务头或移除预训练头可接受。核对实际加载类和代码路径。在同权重 eval 下比较原版与适配版有效位置及 logits；覆盖混合长度、改变另一条样本、改变 padding 和单样本。用调用计数确认目标函数实际执行，用户选择试跑时再做两步训练、评估、保存及独立进程重载预测，核对 loss、梯度和标签映射。跳过试跑时不额外执行训练或测速，利用正式训练观测验证。独立算子探测仅在需要适配和用户授权的资源范围内执行。算子探测仅验证合成输入。缺少用户权重时只做独立算子测试，停止微调。
