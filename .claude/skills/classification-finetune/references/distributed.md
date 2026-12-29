# 单机默认使用全部可见卡

在实际训练环境中选择并激活 Python，核对 torch、Accelerate、设备驱动及通信后端。默认使用所选类型的全部可见设备。8 卡仅为常见配置，禁止直接假设机器总有 8 卡。保留调度器与用户设置的可见设备限制，检测到某卡已有其他任务时报告占用并遵循已有资源分配。

## 读取实际卡数

选择 GPU 后，在启动训练的同一 shell 和 Python 环境执行：

```bash
NUM_DEVICES=$(python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.device_count())')
```

选择 NPU 后，先按团队环境加载 CANN，再执行：

```bash
NUM_DEVICES=$(python -c 'import torch, torch_npu; assert torch.npu.is_available(), "NPU unavailable"; print(torch.npu.device_count())')
```

检查探测命令成功退出且 NUM_DEVICES 为正整数，然后启动。CUDA_VISIBLE_DEVICES、ASCEND_RT_VISIBLE_DEVICES 等限制由对应运行时解释，以实际查询结果为准。禁止覆盖现有卡号限制以扩大范围。双设备机器按 attention.md 或用户选择确定一种设备类型，再读取该类型卡数。缺库或检测失败先排查环境。

## 启动

例如检测到 8 卡时，NUM_DEVICES 为 8。每卡一个进程，脚本按任务选择 run_classification.py 或 run_multiclass_classification.py。

```bash
torchrun --standalone --nnodes=1 --nproc-per-node="$NUM_DEVICES" run_classification.py my_config.yaml
```

torchrun 必须属于训练 Python 环境。为明确使用当前 Python，也可执行等价入口：

```bash
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$NUM_DEVICES" run_classification.py my_config.yaml
```

单卡直接执行 python run_classification.py my_config.yaml。单机 standalone 自动建立 rendezvous，避免手动固定端口。已处于外部启动器的 worker 进程时直接运行训练入口，禁止嵌套 torchrun。多机场景使用用户的节点拓扑与启动约定。

配置中 GPU 使用 ddp_backend: nccl，NPU 使用 ddp_backend: hccl。确认环境的 torch_npu、CANN、Accelerate 与 HCCL 兼容。沿用 Trainer/Accelerate 的进程组和 LOCAL_RANK 设备绑定，不额外手写初始化。不能把所有 rank 固定到设备 0。故障时检查 rank 日志、设备映射和通信环境，不能静默改成单卡。

## 批量、试跑和时间

有效训练批量 = per_device_train_batch_size × WORLD_SIZE × gradient_accumulation_steps。每卡 8 条、8 卡、累积 2 步时总批量为 128。保留用户指定的目标总批量，按实际卡数调整每卡批量或累积；无法整除时报告实际值。没有指定总批量时用模板和显存确定参数并告知结果，禁止仅因卡数增加就自动线性放大学习率。

用户选择试跑时，同样采用全部所选可见卡与正式分布式方式，选择足够执行两次优化器更新并满足指标要求的训练和验证样本，独立保存产物。单进程算子探测只检查算子，分布式通信和设备绑定通过选择的试跑或正式训练验证。跳过试跑时利用正式运行观测。

启动后核对 WORLD_SIZE、LOCAL_RANK、设备利用率，以及每个 rank 已进入训练。GPU/NPU 设备工具用于辅助观察，进程信息和 Trainer 状态共同确认。评估与保存通常使利用率波动。按实际训练状态重新计算优化器步数、评估与保存次数，禁止用单卡测时直接除以卡数估算多卡总耗时。

参考 [PyTorch torchrun](https://docs.pytorch.org/docs/stable/elastic/run) 与 [昇腾多卡启动](https://www.hiascend.com/document/detail/zh/Pytorch/710/ptmoddevg/trainingmigrguide/PT_LMTMOG_0074.html)。
