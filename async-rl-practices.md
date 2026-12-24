## Frameworks & Industry Practices

同一道题采样 8 次，7 条回答已拿到奖励，最后一条还在等沙箱。此时成品队列可能为空，前 7 条回答却在随训练更新变旧。[Beam 图 35](https://reflection.ai/documents/beam-model-tech-report.pdf#page=69) 汇总了 12 个生产作业，发现同组回答之间的版本差贡献最大。碰到这种情况，缩短成品队列帮不上多少忙。

**判断异步程度，先看三件事。** 生成下一批时，训练器能否同时更新？换权时，未完成的请求如何处理？训练取数时，系统凭什么接受或丢弃一个样本？

| 调度方式 | 训练期间谁在生成 | 旧策略数据从哪里来 | 代表实践 |
| --- | --- | --- | --- |
| 同步、每轮一次更新 | 主流程先生成再训练 | 同一权重下仍可能有训推数值差异 | [verl `sync`](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html) |
| 一批多次更新 | 无须和生成重叠 | 靠后的 mini-batch 使用更早采集的数据 | [ProRL §3.2](https://arxiv.org/html/2505.24864v1#S3.SS2) |
| 同步主循环 + 部分续算 | 主池轮换，未完成任务跨轮 | 长回答的前缀来自前几轮 | [Kimi K2 §3.3.4](https://arxiv.org/html/2507.20534v1#S3.SS3.SSS4) |
| 错开一批 | 采样器预取下一批，训练器消费上一批 | 预取时还没有本轮更新后的权重 | [DeepCoder 图 9](https://www.together.ai/blog/deepcoder) |
| 持续异步 | 生成池不断补位，训练池凑够数据就更新 | 在途换权、等待同组响应、奖励和排队都可能增加滞后 | [GLM-5 §4.1](https://arxiv.org/html/2602.15763v1#S4.SS1) |

#### 一条轨迹到底旧了几步

记 token 的滞后为 Δ = n − k，用**同一套策略版本号**计数。n 是训练消费时、更新前的版本，k 是生成某个 token 时实际使用的权重版本。一次下发可能包含多次梯度更新，记录时应保留版本到 optimizer step 的映射。

> 一条回答依次用 v10、v11、v12 生成，v13 时奖励返回且同组收齐，v15 时被训练。三段 token 的 Δ 分别是 5、4、3。只记末段会把最旧部分的滞后从 5 低估为 3。

记最早使用的权重版本为 k₀，末次解码完成时训练侧版本为 e，整组可训练时版本为 r。假设例中末次解码完成时训练侧也在 v12，则最旧 token 的滞后可以拆成三项。

**n − k₀ = (e − k₀) + (r − e) + (n − r) = 2 + 1 + 2。**

第一项包含开始采样时已有的版本差和生成期间的更新，第二项是生成后等同组或奖励的更新数，第三项是就绪后排队的更新数。缩短成品队列主要改变第三项。[RLinf 的分段统计](https://rlinf.readthedocs.io/en/latest/rst_source/guides/async_agentic.html) 和 [prime-rl 的版本定义](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/docs/algorithms.md#L177-L189) 可供对照。

**阅读口径**　下文区分论文实现、公开框架配置和建议实验。调研截至 2026-12-23，按[Mao Song 原文](https://maosong.website/blog/async-rl/#frameworks--industry-practices)的三个小节编排，源码链接固定到核对时的提交。文中性能数字来自原作者，算例另行标明。

### Open-Source Frameworks

#### 五个常用框架如何处理在途请求

表中只描述指定模式。区分**调度器约束的对象**和**损失函数校正的对象**很重要。一个框架可以按 prompt 组限流，同时按 token 记录行为概率并做校正。

| 框架与模式 | 部署与取数 | 权重更新与续算 | 滞后控制与观测 |
| --- | --- | --- | --- |
| [PipelineRL](https://arxiv.org/html/2509.19128v1) | vLLM、预处理、DeepSpeed 三级并行，通过 Redis 传递数据 | 论文实现每个优化步触发[权重广播](https://huggingface.co/blog/ServiceNow/pipelinerl)，短暂停顿接收 NCCL 数据，保留旧 KV 续写 | 论文分析逐 token 滞后。[调度器](https://github.com/ServiceNow/PipelineRL/blob/58d393458625ad63ed539f2dcd072c85700c557f/pipelinerl/actor.py#L510-L531)按样本预算换算组数，训练端对超限批次[计数](https://github.com/ServiceNow/PipelineRL/blob/58d393458625ad63ed539f2dcd072c85700c557f/pipelinerl/finetune_loop.py#L679-L684) |
| [AReaL](https://arxiv.org/html/2505.24298v1) | 独立 rollout 与训练池，控制器协调奖励，buffer 中的训练数据只用一次 | 论文中断生成、丢弃旧 KV，按新权重重算前缀。[配置](https://github.com/areal-project/AReaL/blob/f5abfc05552b19eeffb27fae8d735dff5d2a7c46/areal/api/cli_args.py#L1606-L1613)支持 `xccl`、`disk`、`awex` | [`max_head_offpolicyness`](https://github.com/areal-project/AReaL/blob/f5abfc05552b19eeffb27fae8d735dff5d2a7c46/docs/zh/algorithms/async.md) 限制派发，0 为同步。另有可选的[逐 token 屏蔽](https://github.com/areal-project/AReaL/blob/f5abfc05552b19eeffb27fae8d735dff5d2a7c46/areal/api/cli_args.py#L3629-L3644) |
| [verl V1](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html) | `colocate_async` 共卡分阶段补位，`separate_async` 独立池持续生成，可借用训练卡 | 分离模式用 checkpoint engine，如 NCCL、NIXL、Mooncake。中断后保留 token 和 logprob，重建 KV | TransferQueue 按 prompt 组管理。水位控制补位，总量限制积压，按派发版本决定 `drop` 或 `wait` |
| [slime v0.4.0](https://github.com/THUDM/slime/releases/tag/v0.4.0) | `train.py` 搭配 [fully async](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/examples/fully_async/README.md) 持续采样，完整组出队，含中断样本的组回填 | [分池全量同步](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/docs/en/advanced/rl-systems.md)可用 NCCL 或磁盘。换权时暂停接新任务，保留在途工作 | 按样本[最早权重版本](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/utils/staleness.py#L10-L30)统计滞后均值和最大值，版本不明的样本单独计数 |
| [OpenRLHF 0.10.2](https://openrlhf.readthedocs.io/en/latest/async_training.html) | `--train.async_enable` 下，vLLM 独占生成卡。训练侧模型可以共卡 | 官方示例用 NCCL。加 `--train.partial_rollout_enable` 后可暂停请求、换权并续写 | `--train.async_queue_size` 默认 1。[批次名额](https://github.com/OpenRLHF/OpenRLHF/blob/69686e5d108af8dfa7f8bcdbd9b5f741b1591a71/openrlhf/trainer/ppo_trainer_async.py#L206-L232)在训练取走数据时归还，未限制逐 token 年龄 |

#### 两组实验说明了什么

**换权后是否要重算 KV？** [PipelineRL §5.1、图 7](https://arxiv.org/html/2509.19128v1#S5.SS1) 在 Qwen2.5-7B 上模拟最大 lag 32 的混合策略生成，沿用旧 KV 相较重算只略微增加分布偏差。AReaL 论文与 verl V1 选择重算，付出额外 prefill 时间。重算能消除旧缓存状态，已经采出的前缀 token 仍来自旧策略。

**能否只放宽滞后上限？** [AReaL 表 2](https://arxiv.org/html/2505.24298v1#S7.SS4) 的 1.5B 数学实验中，最大滞后 η = 4 时，普通目标和解耦目标在 AIME24 上分别为 23.3 和 42.2，同步基线为 42.0。取消上限后，解耦目标降至 36.9。窗口大小应与训练目标一起验证。

**版本提示**　slime v0.4.0 已移除旧的 `train_async.py`。表中写的是 fully async 路径，复现实验还需核对[中断组回填逻辑](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/rollout/fully_async_rollout.py#L261-L278)。

#### 五种补充实现与背压策略

队列深度只能描述某一个位置的积压。生成中的请求、已完成但还缺同组回答的请求、等待奖励的组，以及已就绪的组，都可能在下一次更新后变旧。比较背压机制时，先确认它在哪个环节停止派发。

| 框架与模式 | 部署与权重同步 | 控制的对象与越界行为 |
| --- | --- | --- |
| [ROLL Flash §§4.2–4.3](https://arxiv.org/html/2510.11345v1#S4) | EnvManager 持续写入 SampleBuffer。AsyncController 每步暂停收集、广播新权重、恢复收集 | 论文按样本起始版本约束差值 α，推得缓存上界 (1 + α)B。[使用指南](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/docs_roll/docs/User%20Guides/Advanced%20Features/async_training.md#L9-L24)用 `async_generation_ratio` 表示提前生成量，0 为同步 |
| [RLinf Agentic](https://rlinf.readthedocs.io/en/latest/rst_source/guides/async_agentic.html) | actor 和 SGLang 分卡。每步可选择 `retract` 重算 KV、`in_place` 留 KV 或 `drain` 等待完成 | `max_inflight_groups` 限在途组，`max_buffered_groups` 限在途与已缓存总量。另设 `max_actor_accept_staleness` 才启用超龄丢组 |
| [NeMo RL 单控制器](https://docs.nvidia.com/nemo/rl/guides/single-controller) | 以分离式 GRPO 为例，生成和训练各自推进，控制器协调权重 refit。支持集合通信等传输方式 | `in_order` 绑定目标步，`weight_fifo` 优先较老版本，`windowed` 淘汰窗口外的组。`ready_first` 限制提前派发，仍可接纳迟到组 |
| [TRL Async GRPO](https://huggingface.co/docs/trl/en/async_grpo_trainer) | 训练进程连接独立 vLLM 服务，每隔 `weight_sync_steps` 个训练步经 NCCL 换权 | 根据上步用量估计在途和队列的 token 预算，取数时丢弃超过 `max_staleness` 的样本。另按 KV 占用调节并发 |
| [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/docs/overview.md) | 编排器管理环境与推理服务。训练器默认用 NCCL 广播，部分配置走文件系统 | [`max_staleness`](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/docs/algorithms.md#L177-L189) 可屏蔽过旧 token。严格模式再按派发版本取消超龄在途组或丢弃排队轨迹，约束前缀 KV 的年龄 |

#### 为什么把队列设为 1 仍然会拿到旧数据

以独立限制生成和成品队列的系统为例。每批消费 32 个 prompt 组，成品队列只能放 1 批，同时另有 96 组在生成或等工具。即使成品队列一直为空，也可能在训练更新了几版后才收齐一个慢组。如果训练器消费很慢，这 96 组还会陆续完成并占用上游存储或阻塞生产者。

**先限制总量，再处理极端长尾。** 对上述系统可分别设在途上限 F 和未消费总量上限 C。待发、在途、待奖励和就绪组按互斥状态记账。派发时预留名额，训练接收或明确淘汰时释放。慢组仍可能被后来的快组反复超过，需要额外的版本阈值或等待机制。

[RLinf 的 GLM 参考实验](https://rlinf.readthedocs.io/en/latest/rst_source/guides/async_agentic.html)给出了一个反例。把在途上限从 77 组提高到 160 组后，吞吐没有增加，平均滞后却从约 1.3 升到 2.0。此时应该先查推理引擎内部排队和 KV 压力。

#### 同一条慢轨迹，哪些框架会拒收

设一个 prompt 组在 v10 派发，慢回答先后用 v10、v11、v12 解码，v15 时训练器准备取数。为隔离计数规则，假定每次优化都发布一个新版本，派发步与版本编号相同，各框架相应的年龄参数都填 5。这是用于读源码的构造案例，不代表推荐配置。

| 实现路径 | 计量方法 | 这条慢轨迹会怎样 |
| --- | --- | --- |
| [verl V1](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/streaming_dataloader.py#L1108-L1137) | 从派发到取数，首尾两步都计入，跨度为 15 − 10 + 1 = 6 | `drop` 对已完成组判断 6 > 5，整组淘汰。若采用 `wait`，v14 时仍在途就会挡住取数，不一定走到 v15 |
| [slime](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/utils/staleness.py#L10-L30) | 当前版本减样本最早记录版本，年龄为 5 | 该函数返回 5，用于统计。它本身没有拒收逻辑，也没有在此处设置阈值的接口 |
| [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/docs/algorithms.md#L177-L189) | 严格模式按派发计龄，非严格模式按 token 计龄 | 5 未超过上限。若改为 4，严格模式会排除这条轨迹，非严格模式只屏蔽 v10 的动作，后两段仍可训练 |
| [Open Instruct / MILES](https://github.com/allenai/open-instruct/blob/0f765fff8a7bbb07b85bfe9ea1120d8ca7b525ee/docs/miles/async-pipeline.md#L74-L101) | refresh 模式按全组最早动作的优化步计龄，假定同组没有更老动作 | 5 仍合格。上限改为 4 则淘汰整组，可由重试逻辑重新生成。重建前缀 KV 不会重置行为年龄 |

##### 控制派发量能保证单组年龄吗

[SkyRL 一步异步](https://docs.skyrl.ai/docs/tutorials/one_step_off_async)通过生成与训练之间的握手限制预取。[持续异步](https://github.com/skyrl-project/SkyRL/blob/2a28271887f041a8438873f6f41434cfb745742b/skyrl/train/fully_async_trainer.py#L127-L145)改为按组补位，限制提前生产的总量。慢组若反复被快组超过，仍可能越界。该版本[取数代码](https://github.com/skyrl-project/SkyRL/blob/2a28271887f041a8438873f6f41434cfb745742b/skyrl/train/fully_async_trainer.py#L1208-L1220)告警并累加 `async/staleness_violation_count`，随后继续拼批。若业务需要硬上限，应检查取数或损失处是否另有过滤。

[AReaL](https://github.com/areal-project/AReaL/blob/f5abfc05552b19eeffb27fae8d735dff5d2a7c46/areal/infra/staleness_manager.py#L99-L113) 也同时看并发余量和版本预算。设当前训练版本 v = 10，允许提前 η = 2，消费批量为 32 个调度单位，累计已接受 350 个，仍运行 50 个，并发上限 80 个。并发余量是 30，版本余量是 (10 + 2 + 1) × 32 − 350 − 50 = 16，因此还能发 16 个。可选的 `mask_stale_tokens` 只改变训练损失。

**另一个易混字段**　[PipelineRL 的派发端](https://github.com/ServiceNow/PipelineRL/blob/58d393458625ad63ed539f2dcd072c85700c557f/pipelinerl/actor.py#L510-L531)把 `max_lag` 当样本数。每题 8 条、`max_lag=32` 时，初始可多发 4 组。[训练端](https://github.com/ServiceNow/PipelineRL/blob/58d393458625ad63ed539f2dcd072c85700c557f/pipelinerl/finetune_loop.py#L679-L684)在该检查点只统计超龄样本。[广播间隔](https://github.com/ServiceNow/PipelineRL/blob/58d393458625ad63ed539f2dcd072c85700c557f/pipelinerl/finetune_loop.py#L936-L948)也用已处理样本数计量。把 32 解读为 32 次优化更新会高估允许的积压量。

### Model Technical Reports

#### 长尾可以移到下一轮，也可以移到另一组设备

一次采样需要同一个 prompt 的多条回答。假如其中一条要调用慢速沙箱，等待会从单条轨迹传导到整个组，再传导到整批训练。Kimi 系列逐步改变了暂停时机和恢复方式，Seed1.5-Thinking 则为未完成的工作单独分配资源。

| 报告 | 调度与数据复用 | 训练时需要留意的边界 |
| --- | --- | --- |
| [Kimi k1.5 §§2.6.2–2.6.3](https://arxiv.org/html/2501.12599v1#S2.SS6) | 每轮限制输出 token 预算。长回答存入 replay buffer，下轮复用前缀继续生成，其他 worker 可以处理短题 | 训练可以排除部分片段的损失。这里明确的是 worker 异步与跨轮续写，主池训练和推理分阶段运行 |
| [Kimi K2 §§3.3.1–3.3.4](https://arxiv.org/html/2507.20534v1#S3.SS3) | 同步共卡，checkpoint engine 逐参数广播并按需取分片。重型环境服务化，多路请求覆盖等待，尾部任务下一轮恢复 | 逐参数传输减少全量权重的暂存需求。任务级并发和 partial rollout 可以在同步 RL 里独立使用 |
| [Kimi K2.5 附录 D](https://arxiv.org/html/2602.02276v1#A4) | 每个 Agent 任务是可递归启动子任务的协程，Rollout Manager 最多编排 10 万个并发任务 | 采用 Token-in-Token-out 并记录推理 logprob。并发任务数描述环境调度规模，无法据此确定训练器的版本滞后 |
| [Kimi K3 §4.1.2](https://arxiv.org/html/2607.24653v2#S4.SS1.SSS2) | 共卡主循环，完成比例达到 λ 后暂停其余轨迹，下轮优先恢复。按请求数、排队和 KV 占用动态限流 | 同题的 K 条回答齐备后才送优化。跨轮轨迹用逐 token 正则化处理。[长上下文](https://arxiv.org/html/2607.24653v2#S5.SS3.SSS1)还要考虑恢复时集中 prefill 的开销 |
| [Seed1.5-Thinking §§5.1–5.2](https://arxiv.org/html/2504.13914v3#S5.SS2) | 共卡 Hybrid Engine 搭配独立流式资源。SRS 用 α 表示最新策略完成的比例，剩余部分交给带版本的快照异步续算 | 在主池等待和额外推理资源之间取舍。α 表示样本比例，与 ROLL Flash 的版本差上限量纲不同 |

**为什么要同时统计轨迹完成率和整组就绪率？** 假设 100 道题，每题 8 条回答，λ = 0.75 时已有 600 条完成。若每题恰好完成 6 条，可用于整组训练的题目为 0。若完成量集中在 75 道题，则有 75 组可用。这里用构造示例说明两种统计量的差距，实际调度还会受跨轮续算影响。

#### 哪些报告只能确认使用了旧策略数据

[Qwen3 §4.2](https://arxiv.org/html/2505.09388v1#S4.SS2) 在 Reasoning RL 中披露了大 batch、每题多次采样和 off-policy 训练，并监控熵。报告没有给出该阶段训推重叠的时序、同步间隔或队列上限。小模型的 off-policy 蒸馏属于另一训练阶段。

[ProRL §3.2](https://arxiv.org/html/2505.24864v1#S3.SS2) 用 verl，每题采样 16 次，batch 为 256，mini-batch 为 64，每轮 rollout 对应 4 次梯度更新。若整批来自同一初始策略，按优化步计，四次更新前的滞后依次为 0、1、2、3。仅凭这组数字无法判断下一批是否已在并行生成。

#### 训练与生成持续重叠时，谁来限制策略偏移

**DeepCoder 给出了一步预取的参照。** [团队工程文章图 9–10](https://www.together.ai/blog/deepcoder)中，首轮只采样，之后训练消费上一轮数据，采样端同时生成下一批。每条回答一完成就执行测试。8 张 A100 上的 1.5B 对照实验报告数学和代码任务分别约 1.4×、2× 加速。代码场景还隐藏了测试执行时间，不能把全部收益归给提前一批采样。

##### Magistral　用阻塞队列和更新频率控制滞后

[基础设施 §3](https://arxiv.org/html/2506.10910v1#S3) 中，生成器连续工作，训练器聚合验证后的样本组，通过 NCCL 回推权重。未完成序列继续解码，旧 KV 保留。训练变慢时，有固定容量的阻塞队列限制积压。团队报告单次广播低于 5 秒，这个数字取决于模型、网络和并行布局。

[§6.3 图 6](https://arxiv.org/html/2506.10910v1#S6.SS3) 固定 4,096 条并发序列，在 3B 数学实验中观察到每批拆成超过两个 mini-batch 后效果下降。最终采用并发序列数与采样批量之比不超过 2，且 batch 等于 mini-batch。这个比值衡量并发压力，无法保证每个 token 最多落后两步。

##### GLM-5　先处理异常轨迹，再控制参与梯度的 token

[Agentic RL §4.1](https://arxiv.org/html/2602.15763v1#S4.SS1) 将生成和训练放在不同设备上。中心编排器分配编码、搜索等任务的采样比例，收齐一批即送训，每 K 次梯度更新回推权重。报告还披露每次给推理端换权后重置优化器，这是该配方的特定选择。

轨迹记录经过的权重版本，最早版本距当前超过阈值就丢弃。沙箱故障单独剔除。TITO 网关保留原始 token ID，训练用 rollout logprob 表示采样动作的行为概率。概率比落在信任区间外的 token 不参与梯度，环境返回也不计入策略损失。

##### INTELLECT 系列　同一框架下的两套配置

| 项目 | [INTELLECT-3 §§2.1、3.3](https://storage.googleapis.com/intellect-3-paper/INTELLECT_3_Technical_Report.pdf#page=17) | [INTELLECT-4 §§2.1、3.4.1](https://arxiv.org/html/2612.35428v1#S2.SS1) |
| --- | --- | --- |
| 生成与训练 | 44 个推理节点、16 个训练节点，每节点 8 张 H200。每批 256 题，每题 16 条 | 264 张推理卡、192 张训练卡，在途 rollout 超过 2 万。根据解码吞吐和排队比例调并发 |
| 新鲜度 | [在途换权](https://storage.googleapis.com/intellect-3-paper/INTELLECT_3_Technical_Report.pdf#page=6)，按轨迹经历的策略数量过滤，`max_off_policy_steps` 设为 8 | 按派发版本计龄，超过 64 步整条丢弃，连前缀 KV 的年龄一起约束 |
| 报告结果 | 65,536 上下文配置下约 1,500 秒/步。关闭在途换权后，步时超过原来的两倍 | [稳定性实验](https://arxiv.org/html/2612.35428v1#S3.SS4.SSS1)配合采样支持集回放、IcePop、精确分数中心化（exact score centering）和路由回放，在超过 1,000 步的运行中，mismatch KL 低于 0.007 |

两代配置的计数起点、训练目标和负载都不同。将 8 改成 64 不能复现第二套结果，框架当前默认值也不能反推出历史训练配置。

#### 长任务卡在哪一步，怎样让它继续

同样是“没有等到最后一条”，调度器可能结束整轮生成，也可能只让一部分任务先训练，或给最慢的请求加速。关键区别在于谁决定本轮何时结束，以及慢任务是否还有机会参加训练。

##### Ring-2.6 用总 token 预算结束一轮

[《Ling and Ring 2.6》§4.2.1](https://arxiv.org/html/2606.15079v1#S4.SS2.SSS1) 中，ASystem 边接收结果边派发任务。全局生成量达到 Φ 后，在途轨迹连同 KV 缓存指纹写入跨版本缓冲区。已收集的批次做一次优化，再换权续写。系统标注每段的生成版本，限制进入池中的工作量，并淘汰过旧的片段。保存指纹只能说明系统记录了缓存标识，无法由此断定旧 KV 会直接用于新权重。

与 Kimi K3 按完成比例暂停相比，token 预算让每轮的生成工作量更可控，但一条长轨迹可以耗去很多预算。若训练要求同题齐组，两种方案都要另看本轮收齐了多少组。

##### MiniMax Forge 先允许有限乱序，再加速阻塞队首的轨迹

[Forge §3.1](https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm) 让调度器在派发顺序的一段窗口内选取已完成任务。队首任务被消费后，窗口才向前移动。这样限制了快题插队的范围，也保留了队首慢任务造成阻塞的可能。

> 假设 A、B、C、D、E 按顺序派发，A 最慢，其余均已就绪。每次取两组，窗口宽 3。严格按序会等 A，按完成顺序可能连续取走 B、C、D、E。窗口策略先取 B、C，只要 A 还卡在队首，D、E 就不能继续越过它。这里的 3 表示任务位置数，与 3 次优化更新含义不同。

[MiniMax M4 的 Forge V2](https://www.minimax.io/blog/forge-v2) 在主池训练时留出少量算力继续解码和调用工具。调度器结合剩余轮数、输出长度、工具耗时及阻塞程度，优先处理同组最后一条或堵住窗口的请求。团队报告长尾轨迹推理耗时下降约 60%，端到端 rollout 加速 1.2–1.3 倍，测量范围止于采样阶段。

##### Beam 发现同组进度差比成品排队更值得排查

[Beam 第 30 页](https://reflection.ai/documents/beam-model-tech-report.pdf#page=30) 的 Agent 专家训练中，轨迹耗时中位数约 12 分钟，约 2% 超过一小时。团队按任务设截止时间，丢弃超时轨迹，完成数足够才保留组。每次优化后发布新权重，[推理实例通过 NIXL 接收并独立校验](https://reflection.ai/documents/beam-model-tech-report.pdf#page=68)，同一时刻可能运行不同版本。

[图 35](https://reflection.ai/documents/beam-model-tech-report.pdf#page=69) 把版本差拆成轨迹内部、组内不同回答、同任务不同组和消费前剩余差距。12 个作业里贡献最大的是第二项。图中纵轴按总体均值归一化，无法直接读成绝对步数。实践中可同时记录同组最早和最晚完成时间，再找出拖慢最后一条的解码、工具或判分环节。

#### 采样器和损失函数分别过滤什么

一个 prompt 可能因为超时而缺少回答，因为全对或全错而没有相对优势，也可能因为概率偏差太大而只有部分动作参与梯度。三类损失要分开统计，否则“训练吞吐下降”无法指向具体原因。

##### Olmo 3 把补样目标定为有学习信号的批量

[Olmo 3 §4.4.3、图 17](https://www.datocms-assets.com/64837/1765558567-olmo_3_technical_report-4.pdf#page=48) 用 DeepSpeed 训练器和 vLLM 采样器，两侧用任务队列与结果队列连接。空出的生成槽立即补位。对按组相对奖励训练的任务，过滤组内奖励无差异的题目后继续补采，直到收齐目标批量。在报告举例的训练中，每步约 1,000 秒，训练计算只占约 125 秒并与生成重叠，继续优化训练计算的收益有限。

##### FireFlash 把版本限制落到每一轮对话

[FireFlash 工程说明](https://agenteconomics.org/posts/agentic-rl-recipe) 把 GPU 均分给 BF16 训练和 FP8 生成，每步经 NCCL 更新，每题尝试 12 次。超过 6 个权重版本的对话轮次不参与梯度。作者观察到版本差从 1 增至 4–6 时，训推 logprob 差距从 0.065 增至 0.08。这个差距同时包含精度和策略变化的影响。

##### 保留下来的 token 怎样参与更新

记 μ 为采样时该动作的条件概率，p 为训练步开始时重算的近端策略概率，π 为当前待优化策略概率。三者都必须对应相同的动作和前缀。以下为不同训练配方，不宜把多个比率未经推导叠乘。

| 方案 | 如何使用行为概率 | 对异常动作的处置 |
| --- | --- | --- |
| [AReaL 解耦 PPO，式 5](https://arxiv.org/html/2505.24298v1#S5.SS2) | p/μ 修正采样偏移，π/p 进入 PPO 目标 | PPO 围绕近期策略裁剪更新幅度，论文每步重算 p |
| [GLM-5 §4.1.2](https://arxiv.org/html/2602.15763v1#S4.SS1.SSS2) | 先按最老版本过滤轨迹，再用 rollout logprob 算动作概率比 | 比率在双侧区间外时屏蔽该 token 的梯度 |
| [FireFlash](https://agenteconomics.org/posts/agentic-rl-recipe) | 将训推概率比截到 [0.5, 2.0]，另用采样器 top-32 做分数中心化 | 越界时保留截断后的权重，报告约 1%–3% 的 token 触及边界 |
| [Beam 第 30 页](https://reflection.ai/documents/beam-model-tech-report.pdf#page=30) | 采样使用 top-p = 0.99，逐步保存实际候选集合 | 训练在同一集合上重新归一化，避免把采样截断造成的差异算成策略漂移 |

**一个数值例子**　若 μ = 0.10、p = 0.15、π = 0.24，则 π/μ = 2.4。解耦时分成 1.5 与 1.6，分别用于采样校正和更新约束。FireFlash 的截断权重为 2。若某个掩码方案的上界低于 2.4，该动作的梯度贡献为零。

### Practical Tuning Guidelines

#### 根据瓶颈选调度方式

**先用固定总卡数跑同步基线。** 把生成、工具与奖励、凑组、训练、换权的时间分开。异步能覆盖其中一部分等待，但分卡也会缩小每个阶段可用的资源。以下是基于前述机制的实验建议，具体值需要在目标任务上验证。

| 观察到的现象 | 优先验证 | 验证时保留的对照 |
| --- | --- | --- |
| 资源刚够装下一套模型，输出短且均匀 | Sync RL，共卡轮换。先优化装卸、packing 与批内负载均衡 | 每批一次更新，记录同版本训推误差 |
| 大部分请求很快，少数长 CoT 拖住整批 | 共卡 partial rollout，或将少量尾部交给独立资源 | 保持长度上限不变，比较长题留存率、重算 token 和整组就绪率 |
| 生成和训练耗时接近，能放下两套实例 | One-step off-policy，先只预取下一批，按条触发奖励 | 固定每批更新次数，确认提前一批对应多少优化步 |
| 多轮 Agent、沙箱耗时方差大，分池后仍可满载 | 分离式持续异步，独立控制生成、环境、验证并发 | 按任务类型统计进入训练的比例，防止快任务挤占慢任务 |

#### 先配平卡数，再增加队列

固定题目分布、每题回答数、长度、过滤和训练轮数。设 g 为生成侧每卡每秒交付的**可训练组数**，t 为训练侧每卡每秒消费的同口径组数，分别在供给充足且无下游阻塞时测量。N 张卡中有 I 张用于生成，忽略独立瓶颈并假设局部近似线性扩展。

**稳态处理率 ≈ min(I × g, (N − I) × t)**。令两边相等，有 **I / (N − I) ≈ t / g**，即 **I ≈ N × t / (g + t)**。

> 算例　共 64 张卡，g = 0.25 组/秒/卡，t = 0.75 组/秒/卡。候选分配是 48 张生成、16 张训练，两端均约 12 组/秒。若独立验证器只能处理 8 组/秒，系统上限随之降到 8 组/秒。此时多给生成卡只会增加等待。

将计算结果对齐到完整的 TP、PP 和副本布局，试相邻可行切分。若工具池已饱和，先扩环境并发或减少无效重试。再按短响应阶段和长响应阶段分别复测，判断是否值得临时借用训练卡。

#### 队列容量与最大滞后分开扫描

1. **锁定批量与更新节奏。** 沿用前文 B 表示序列数，另记 B_g 为每批 prompt 组数，K 为每组回答数。完整采样时 B = B_g × K，实际参与损失的 token 数还受长度、工具掩码和过滤影响。先固定每批更新次数，避免把算法变化混入系统对比。
2. **先找足以覆盖等待的最小容量。** 对按组计数且含在途的缓冲区，可从 C = 2B_g 做对照。若 F 组在途和 B_g 组就绪需要共存，测试 C ≥ F + B_g。其他框架先换算单位。[RLinf 指南](https://rlinf.readthedocs.io/en/latest/rst_source/guides/async_agentic.html)给出了这两种情形。
3. **再放宽版本上限。** 以同步为基线，在支持相应语义的实现上试 τ_max = 1、2、4。逐档记录滞后 P95、过期丢组率和验证分数。若吞吐已持平或质量恶化，保留更小窗口。积压组数除以 B_g 只能粗估排队批次，不能担保最老轨迹的版本差。

#### 用 verl V1 区分水位、容量和版本阈值

[官方 V1 指南](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)给出 `separate_async` 的批量约束。下面是一组便于核算的示例，字段节选自 V1，组合用于说明量纲。实际运行还需要模型、数据和并行配置。

| 字段 | 示例值 | 含义 |
| --- | --- | --- |
| `data.train_batch_size` | 64 | 每个全局步消费 64 个源 prompt |
| `actor_rollout_ref.actor.ppo_mini_batch_size` | 16 | 控制器每次取 16 个源 prompt |
| `trainer.v1.separate_async.parameter_sync_step` | 4 | 64 = 16 × 4。每 4 个局部批次同步一次 |
| `actor_rollout_ref.rollout.n` | 8 | 每个 prompt 启动 8 个会话 |
| `trainer.v1.separate_async.watermark_batches` | 2 | 目标在途量为 2 × 64 × 8 = 1,024 个会话 |
| `trainer.v1.separate_async.max_outstanding_batches` | 4 | 最多 4 × 64 = 256 个未消费组，包含尚未取走的完成组 |
| `trainer.v1.sampler.max_off_policy_threshold` | 8 | 按首尾都计入的版本跨度判定，可配 `drop` 或 `wait` |

**何时停止补位？** 如果已有 240 组未消费，还有 160 个空闲会话槽，水位允许再发 160 ÷ 8 = 20 组，总量限制只剩 256 − 240 = 16 组。本轮最多派发 16 组。[补位代码](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/streaming_dataloader.py#L1157-L1182)按完整组向下取整。

**何时等，何时丢？** [取数条件](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/streaming_dataloader.py#L1108-L1137)用跨度 s = 取数步 − 派发步 + 1。阈值为 8 时，v10 派发的组到 v17 跨度为 8。`wait` 遇到仍在途的该组会等待，`drop` 此时允许已完成的该组入选，直到 v18 跨度为 9 才因超龄淘汰。这里假设没有触发其他过滤规则。

**如何核对更新频率？** 这里的 4 次局部取数只有在每批一次优化等条件下才对应 4 个 optimizer step。保留版本与实际更新步的映射，尤其要核查多轮 PPO 和多轨迹展开。

**重启后怎么办？** [V1 恢复逻辑](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/docs/advance/v1_async_trainer.md#L391-L397)在 TransferQueue 支持检查点时恢复已完成会话，只重发未完成会话。重启后若发现老样本占比上升，先核对同组保留下来的旧会话与新会话，再检查水位。

#### 性能数字的分母是什么

[官方四节点对比](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/docs/advance/v1_async_trainer.md#L399-L422)使用 Qwen3.5-35B-A3B、Megatron、vLLM、DAPO-Math-17k 和 Decoupled PPO，最大响应 32,768 token。下表为前 150 步的报告值，与上面的配置算例分开看。

| 模式 | 资源分配 | 150 步耗时 | 聚合 tokens/s | 平均回答长度 |
| --- | --- | --- | --- | --- |
| `sync` | 4 节点共卡 | 22.79 h | 12,053 | 12,720 |
| `colocate_async` | 4 节点共卡 | 14.72 h | 18,852 | 12,854 |
| `separate_async` | 2 混合 + 2 独立生成 | 14.10 h | 18,829 | 12,288 |

从同步改为分离异步，固定步数耗时减少 38.1%，相当于每小时完成的步数增加约 61.6%。表中聚合 token 吞吐只增加 56.2%，因为平均回答长度也变了。两种异步模式的吞吐仅差约 0.12%，没有重复运行的波动范围，难以认定谁的吞吐更高。

##### 哪些结果能回答“学得更快”

| 证据与对照 | 原作者的观察 | 解读限制 |
| --- | --- | --- |
| [PipelineRL 图 5](https://arxiv.org/html/2509.19128v1#S5)，Qwen2.5-7B 数学训练 | 48 张卡生成、80 张卡训练，相较 G = 32 的传统方案约一半时间达到相同训练奖励 | 传统方案吞吐由小规模测量外推，训练奖励也未必等于留出集质量 |
| [RLinf 参考运行](https://rlinf.readthedocs.io/en/latest/rst_source/guides/async_agentic.html)，第 2–19 步 | 同步 278.6 秒/步，异步 139.0 秒/步，训练计算从 93.3 秒变为 91.7 秒 | 异步仍有 46 秒在等数据。短窗口步时主要反映重叠收益 |
| [Olmo 3 Think 7B，第 47 页](https://www.datocms-assets.com/64837/1765558567-olmo_3_technical_report-4.pdf#page=47) | 初版约 15 天，新基础设施复跑约 6 天达到相近性能 | 同时引入 PipelineRL 和截断重要性采样等改动，无法单独归因给调度 |

##### 设计一次可归因的对照

1. **固定数据和评测预算。** 记录每类任务的派发、超时、无信号、超龄和最终入训组数。跨窗口未完成组单列，避免把尚未返回的长题记作丢弃。
2. **先测系统，再测算法。** 固定每组回答数、每批更新数、学习率与损失，比较同步、一步预取和持续异步。选择一个异步配置后，再单独改变滞后窗口或校正方式。
3. **画两条学习曲线。** 同一评测分数分别对墙钟时间、已训练的有效动作 token 作图。前者衡量交付速度，后者检查处理同样多数据的收益。若更快但耗卡更多，同时报告总卡时。

#### 如何判断异步训练真的更快

假设短任务与长任务各派发 100 组，最终分别有 90 组和 30 组接受训练。即使总吞吐上升，长任务在训练集中的占比也从派发时的 50% 降到 25%。先按同一批派发 ID 等待结算，区分超时、过期和零优势过滤，再分别评测长短任务。

##### 建议保留的三类记录

| 记录粒度 | 关键字段 | 用途 |
| --- | --- | --- |
| prompt 组 | 任务、组 ID、派发 / 完成 / 奖励 / 就绪 / 消费时间和当时版本、丢弃原因 | 分解等待，检查长题、难题或特定任务是否被系统性过滤 |
| 轨迹与片段 | token ID、分段权重版本、行为 logprob、采样参数、动作掩码、续算及 KV 处理方式 | 重建最旧和最新滞后，检查工具返回、重复前缀与策略动作的边界 |
| 训练与资源 | optimizer step、发布版本、各副本加载完成时间、训练等待、同步停顿、总卡数、参与损失的动作 token 数 | 区分发布与生效，计算端到端吞吐，定位验证器、传输或计算瓶颈 |

**把同版本误差单独拿出来。** 对实际采样动作，在采样和训练概率定义一致时，记录 log ρ = log π_train − log μ_rollout。按 Δ = 0、1、2–3、4–7、8+ 分桶，比较 log ρ 分位数、clip 或 mask 比例和有效 token 留存。先在同权重、同前缀且 KV 重建的样本上检查 token 对齐、温度、采样截断和数值精度。旧 KV 也能让新版本 token 出现偏差。[prime-rl 的分桶实现](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/docs/algorithms.md#L177-L189)提供了相近的诊断方法。

##### 从信号定位下一次实验

| 同时看到的信号 | 优先检查 | 只改变一项进行验证 |
| --- | --- | --- |
| 训练频繁等数，成品队列空 | 区分解码饱和、等工具、等同组最后一条和补位不足 | 引擎空闲时提高在途水位。引擎已满时尝试增加生成副本 |
| 生成端阻塞，就绪后排队持续增长 | 训练消费速率、packing、奖励结果突发返回 | 减小总量上限，或单独测试增加训练卡 |
| 最早 token 很旧，最新 token 很新 | 超长轨迹、换权跨度与恢复时的 prefill | 固定并发，对照保留 KV 和重算 KV 的开销与偏差 |
| 吞吐升高，长任务占比或质量下降 | 超龄淘汰、超时和完成顺序导致的选择偏差 | 分桶核对派发与训练占比，对照等待慢组或任务配额 |
| Δ = 0 时概率比也大幅波动 | 训推概率口径、分词、路由、量化和缓存 | 固定同一条轨迹逐 token 回放，校验后再扩大窗口 |

**最终判据**　固定总卡数、评测集、解码预算与评测频率，报告达到同一验证分数所需的墙钟时间和总卡时。辅报有效动作 token 吞吐，即首次被训练且参与策略损失的动作 token 总数除以全作业总卡秒，排除 padding、工具返回及重复 epoch。若某组未达目标，报告相同时间预算下的分数和多次运行的波动。
