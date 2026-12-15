# LLM–KG 协同推理实验

本项目提供两条独立的实验流程。evidence 先在图上执行候选路径，再让 Qwen 从执行结果中选答案。pilot、core 和 full 保留原有的逐跳关系预测模型。两条流程都使用已链接的起点实体，各自训练 WebQSP 和 CWQ 模型。训练和推理不需要 SPARQL。

## 用训练问答的关系链补充候选

已有完整 evidence_full 验证结果时，在仓库目录执行下面的命令。脚本复用旧的逐题判断，无需再次训练排序器或加载 Qwen。

~~~bash
bash scripts/transfer.sh evidence_full
~~~

原始文件保持不变。每个数据集先处理训练题，再对验证题重放关系链并核对得分。第一次运行需要读取完整训练图，主要占用 CPU。E5 沿用本地缓存和默认 CUDA 设备。没有 CUDA 时可加 DEVICE=cpu，首次 CPU 编码可能较慢。进度见 logs/evidence_full_transfer_validation_{webqsp,cwq}.log。训练路径缓存在各标签的 transfer/train 目录。更换数据、图谱或算法时使用新标签。

每道训练题提取从已链接主题到已标注答案的最短有向关系链，受原搜索深度限制。每个起点最多枚举 64 条不同链，每题保留执行质量最高的 16 条。返回集合与训练答案的 F1 衡量执行质量。检索时移除问题中可直接匹配的起点名称，用冻结的 E5 检索有路径的 16 道近邻，排除相同问句及同母题。训练集实体不作为新题的候选。模型把近邻关系链放到当前题图谱中执行，跳过空结果和仅返回起点的路径。

相同答案集合从同一训练题最多获得一次支持，取这道题上对应链的最高质量。按余弦相似度的 softmax 加权，温度为 0.02。无法执行的近邻仍计入分母。若最高支持度大于 0.20，采用其完整集合，否则沿用原来的 Qwen 选择。支持度是检索分数。k、温度与阈值来自小规模验证集上的探索。验证标签仅用于事后评分。

结果位于 runs/evidence_full/<数据集>/transfer/validation/graph_scores.csv。graph 表示原模型，transfer 表示新方法，transfer-graph 给出配对差值、95% 区间以及逐题改善和退步数。rank 直接取排序首位。only_cases 只用关系链迁移，无候选时返回空集。cases_rank 在支持不足时采用排序首位。closed 仅接受落在原前十个候选中的高支持结果，否则保留原模型判断。path_graph_scores.csv 将回退基线替换为逐路径监督模型，文件内部的 graph 指代该基线。evidence.jsonl 保存关系链及训练题来源，graph_decisions.jsonl 保存各题各种子的判断。

验证集关系链核查为可选项，需要本地 ChatKBQA 原始数据。固定配置并完成原流程的测试后，可复用测试预测。各阶段分开保存。

~~~bash
.venv/bin/python -m evaluation.transfer_chains runs/evidence_full/webqsp --origin /path/to/ChatKBQA/data
.venv/bin/python -m evaluation.transfer_chains runs/evidence_full/cwq --origin /path/to/ChatKBQA/data
# 已有原流程的完整测试结果且已锁定配置时使用
bash scripts/transfer.sh evidence_full test
~~~

## 执行结果排序与大模型选择

已有 Linux 环境可直接更新代码。首次安装见下节。两张卡分别处理一个数据集，单卡可设 `GPUS=0`。Qwen2.5-7B-Instruct Q4_K_M 和 multilingual-e5-base 保持冻结。小型排序网络在 CPU 训练，E5 首次编码与 Qwen 选择使用 GPU，命中本地缓存时不重复推理。两套实验的输出分开保存。

```bash
git -c http.version=HTTP/1.1 pull --ff-only
mkdir -p logs
nohup bash scripts/lab.sh evidence > logs/evidence_v1_console.log 2>&1 < /dev/null &
bash scripts/lab.sh watch evidence_v1
```

默认读取各自前 1,024 道训练题，验证取前 256 道或整个划分中较小者。种子为 13、37、73。验证顺序固定，子集的指标用于开发。每个阶段会显示题数和预计剩余时间。完成后查看 `runs/evidence_v1/{webqsp,cwq}/validation/scores.csv`，各行采用 0 至 1 的值。mean 表示三个种子的均值，paired 行是同题相减。默认生成下列对照。

| 条件 | 比较内容 |
|---|---|
| semantic | 用 E5 语义与关系词重叠得分选择首组 |
| binary | 只要执行结果包含任一答案，就把整组作为正例 |
| path | 逐路径用执行结果 F1 加权训练，推理时累加同组路径概率 |
| set | 按返回实体集合合并路径，使用集合 F1 分配训练权重 |
| names | 给 Qwen 展示 set 的候选实体预览 |
| graph | 在相同顺序的候选中同时展示起点、有向关系和返回实体，Qwen 选择一组 |
| semantic_graph、path_graph、binary_graph | 换用对应排序器，保持与 graph 一致的选项数上限和 Qwen 图谱提示 |

每条路径形成一个完整实体集合。推理从各个起点出发，最多四跳，每层、每个起点保留至多 12 个不同的非空前沿，排除立即反向走同一关系和只返回起点的路径。搜索依据为原问题和移除起点名称后问题的 E5 关系相似度，经子图内标准化后取均值，再加关系末段的词重叠得分。相同前沿只扩展一次。候选生成不访问答案。归并后保留组内得分最高的路径用于展示。

每条路径用 20 维特征表示，包括各跳语义、方向、关系重叠、路径长度、实体集合大小和多起点支持度等。MLP 为 20→32→1，隐藏层使用 tanh，共 704 个参数。组得分为组内路径分数先取指数、再求均值、最后取对数。对每个训练问题，令 u 为各组答案 F1。set 的目标权重为 max(u) × u / sum(u)。没有组命中答案的题跳过，其余按题计算加权交叉熵。使用 AdamW，学习率 0.01，批量 32，固定 30 轮。二值对照将正的 u 换为 1，因此同时改变了组间相对权重与整题权重。

最多展示 10 组，每组按实体名字典序预览至多 5 项，较大的集合同时标出总数。Qwen 以温度 0 选择一个合法编号。只有一组选项时直接采用，空候选计零分。评分对所选**完整实体集合**与 RoG 数据的 a_entity 做精确集合匹配，按题平均。pool_recall 为候选并集对答案的召回率，best_available 为用标准答案在候选中择优的诊断上限。禁止将后两项当成模型的最终答案 F1。置信区间通过逐题平均种子后做 10,000 次配对自助抽样得到。CWQ 按问题 ID 中的 WebQSP 母题归组。每组对照单独估计区间。

```bash
# 原图重放和逐题复算，生成 decisions.csv
.venv/bin/python -m evaluation.verify_outcomes runs/evidence_v1/webqsp
# 选取首轮开发之后的验证题做补充分析
.venv/bin/python -m evaluation.outcomes runs/evidence_v1/cwq --start 160
# 可选。用原始标注核查已保存的验证集关系链，路径指向 ChatKBQA 下的 data 目录
.venv/bin/python -m evaluation.chains runs/evidence_v1/webqsp --origin /path/to/ChatKBQA/data
```

关系链核查从原版 WebQSP.train.json 和 ComplexWebQuestions_dev.json 按验证题号读取参考查询。限制为单起点、可解析为单条无分支链的查询。只忽略标准语言条件和排除相同实体的过滤条件，跳过复杂过滤、排序和聚合。WebQSP 同时要求标注质量合格且起点名称一致。CWQ 依赖单一已链接实体与查询中唯一常量的对应。报告起点和有向关系序列完全一致的比例，允许命中任一有效参考。该指标考察链结构，无法检查全部约束语义。

### 追踪参考链与搜索消融

下面的命令读取已完成的验证集实验。第一条命令在有原始标注时使用，第二条命令只需要候选、冻结的检查点和原子图。可以把各选项放在同一条命令中。

```bash
.venv/bin/python -m evaluation.trace runs/evidence_v1/cwq --origin /path/to/ChatKBQA/data
.venv/bin/python -m evaluation.trace runs/evidence_v1/cwq --search
```

stages.csv 按最短参考链长度分层，列出原子图可执行、候选生成、执行结果入选、代表链展示和最终选择五个阶段的参考链保留率。各列使用同一分母。search_controls.csv 保持检查点固定，在推理时对比原搜索宽度、加倍宽度、允许沿同一关系立即反向遍历的效果。追加 `--qwen` 可在原宽度下复核两种方向策略对最终答案的影响。放宽方向限制时仍去掉只返回起点的路径。对照不修改主实验模型和预测。若需单独保存允许反向遍历的完整预测，使用 `TAG=evidence_reverse ALLOW_REVERSE=1 bash scripts/lab.sh evidence`。该选项只改变验证与测试搜索，维持训练候选不变。

### 完整训练和独立测试

```bash
TAG=evidence_full TRAIN_N=0 VALID_N=0 nohup bash scripts/lab.sh evidence >logs/evidence_full_console.log 2>&1 < /dev/null &
bash scripts/lab.sh watch evidence_full
# 完整验证完成并确定配置后再运行
TAG=evidence_full bash scripts/lab.sh evidence-test
```

evidence-test 载入同一标签下的冻结模型。中断后以原命令续跑，已完成的文件和已生成的选项会复用。修改抽样范围、模型或算法时请换标签。不要同时运行写入同一数据集选择缓存的多个进程。若只需单项对照，可在已装好模型、程序和数据的机器上调用 `python -m kgqa.outcomes webqsp --tag quick_check --limit 256 --eval-limit 64 --seeds 13 --prompts graph names`。完全省去 LLM 时将 `--prompts` 放在命令末尾并留空。

### 复查旧版 pilot

```bash
for ds in webqsp cwq; do
  .venv/bin/python -m evaluation.replay "runs/pilot_1024/$ds"
done
# 如果要补齐与 V 监督相同的 E 和 F 组，并复用原来十组 1,024 题的结果
TAG=pilot_1024 PILOT_LIMIT=1024 PILOT_EPOCHS=10 ALL_ARMS=1 MATCHED=1 bash scripts/lab.sh pilot
```

replay 另写 validation/replay.csv，区分第一条路径的集合指标与前 K 条路径并集指标。旧结果中按实体标识字典序计算的 Hits1 不用于论文。新输出将首条路径返回集合的精确率明确命名为 FirstSetPrecision。原版 F1 和 RecallK 的定义不变，均基于并集。E 组保留原问句，F 组加入问句视图，两组均关闭图谱反馈并使用与 V 一致的监督。

## Linux 双卡快速运行

推荐两块 RTX 3090，Linux x86_64，Python 3.12 或 uv。使用同一台机器的本地磁盘，提前预留模型、缓存和运行日志空间。请先用 nvidia-smi 检查分配给任务的卡。安装脚本在仓库内建立独立环境，无需 sudo。

```bash
git clone https://github.com/ijinge/ijinge-kg-llm.git
cd ijinge-kg-llm
bash scripts/setup.sh
bash scripts/lab.sh smoke
```

安装脚本默认从[清华 PyPI 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)安装通用 Python 依赖，并将这个源用于 uv 创建环境时的种子包。已有的项目环境会复用。脚本不写入全局 pip 配置。临时切回 PyPI 官方源可用 `KGQA_PYPI_INDEX=https://pypi.org/simple bash scripts/setup.sh`。日志中的第 2 步使用 PyPI 镜像，第 3 步使用独立的 PyTorch CUDA 源。模型与数据由单独的下载脚本处理。

默认 PyTorch 2.8.0 使用 cu128。可按服务器驱动调整 TORCH_INDEX。视图提取使用 llama-server。已有程序可设 LLAMA_SERVER 为可执行文件的绝对路径，或放在 PATH。也可以单独运行 `bash scripts/ensure_llama.sh`。需要 C++ 编译器和带 nvcc 的 CUDA Toolkit，缺少的 CMake 和构建工具会安装到项目虚拟环境。脚本校验并解压固定版本 b7550 的源码归档，按 RTX 3090 的 CUDA_ARCH=86 编译。编译内存不足可设 BUILD_JOBS=2。若驱动已装好但没有 CUDA 编译器，可先运行 `bash scripts/setup.sh --check-only`，再配置已有的 llama-server。

### 已下载模型但找不到 models/llama

运行 `bash scripts/lab.sh smoke`。启动器先核对两组视图缓存，仅在需要生成视图时检查本机程序或构建一次 llama-server。构建记录在 logs/ensure_llama.log。直接运行 `kgqa.local` 不会自动编译。无网络时，请提前准备好程序或完整视图缓存。若只有源码下载失败，可以把校验过的 b7550 源码压缩包放到 models/llama-b7550.tar.gz 后再运行。发布包、源码和视图缓存均不提交到 Git。

下载脚本默认从 Hugging Face、GitHub 下载公开数据，使用大小及 SHA-256 校验，支持续传。环境需要镜像时可设 HF_ENDPOINT。若文件内容不一致，先确认版本。训练、验证、测试题号清单分别来自同一 RoG 转换版本。测试数据按需下载。权重、子图、问答内容和运行结果不随 Git 上传。

### 驱动与 CUDA 初始化

安装在第 4 步停止时，运行 `.venv/bin/python tools/check.py --diagnose`。若 nvidia-smi 报 Driver/library version mismatch，先请管理员核对宿主机正在运行的内核模块、磁盘模块和用户态库。可以用 `modinfo -F version nvidia` 查看当前内核的磁盘模块版本。驱动刚升级且磁盘模块与新库匹配时，管理员可在维护窗口重启加载新模块。若磁盘模块仍旧或缺失，应先修复驱动安装。参阅 [Ubuntu 驱动排错说明](https://documentation.ubuntu.com/server/how-to/graphics/install-nvidia-drivers/#driver-library-version-mismatch-error)。

维护期间可单独运行 `.venv/bin/python tools/download.py schema train validation e5 qwen` 下载公开文件。这一步无需 GPU。修复后重新运行 `bash scripts/setup.sh`，已有且通过校验的文件会复用。请勿同时启动两个下载进程写入相同路径。

### 训练分片缺失时

在项目根目录运行 `bash scripts/lab.sh smoke`。启动器在分配 GPU 之前统一检查训练、验证、图谱模式与模型文件，按清单补齐缺失项并校验 SHA-256。smoke 和默认 pilot 只需两个数据集各自的首个训练与验证分片，共约 400 MiB，不含模型。core 与 full 会补齐全部 24 个训练及验证分片。首次完整执行 setup.sh 仍按原计划下载全量训练和验证数据。请勿同时启动写入相同文件的下载任务。

```bash
# 查看小样本文件状态，不访问网络
.venv/bin/python tools/download.py train validation e5 qwen --first-shard --check
# 只补齐训练与验证的首个分片
.venv/bin/python tools/download.py train validation --first-shard
# 禁止启动器下载，缺少文件时列出清单并退出
KGQA_OFFLINE=1 bash scripts/lab.sh smoke
```

清华 PyPI 源只提供 Python 包。若服务器不能直接访问 Hugging Face，可在运行命令前设置 HF_ENDPOINT。传入离线文件时，请保持 configs/files.json 中的相对路径和文件名。仅有 .part 临时文件不能用于训练。运行前仍需具备可用的 CUDA 环境与 llama-server，已有完整视图缓存时可跳过启动 llama-server。

## 逐跳关系预测实验（v2）

`bash scripts/lab.sh pilot` 默认运行 v2，写入 `runs/pilot_v2`。已有 `runs/pilot` 和原日志仍可查看。复用 Qwen 视图和 E5 向量，按新的邻域特征格式重新建立训练状态缓存。使用自定义 TAG 时需选新名称。脚本不更新实验室服务器上的代码，先在服务器执行 `git -c http.version=HTTP/1.1 pull --ff-only`。

### 两项改动

1. 每步在同一关系前缀的全部实体轨迹上，统计各候选关系可用的轨迹比例、扩展边中未回到当前轨迹的比例和可扩展轨迹的平均出度。出度先加一取对数。三个特征经可学习的线性变换加到两路关系得分上，初值为 (0, 1, 0)。每个语义条目与各候选关系的非负余弦相似度乘以前两项比例，最大值经可学习的系数加入条目注意力得分。终止头使用当前去重实体数加一的对数和全部扩展边的新实体比例。共增加 6 个可训练标量。原有属性核验仍按记录执行，邻域统计不会将语义条件标成满足。搜索及独立前缀重放均从图谱重新计算这些统计，推理时不使用答案。
2. 同一起点和答案下，先保留同时通过两项阈值的候选。启用两项筛选且该组没有路径同时通过时，对通过其中一项的候选以组权重 0.25 训练。此权重是待验证的初值。两项都未通过、不可达或执行被截断的组跳过。对每个不同的关系前缀，只比较经过此前缀的候选。关系一致时标注关系和继续，均终止时标注终止，继续但关系不同则只标注继续，终止和继续混合则跳过该位置。分叉后仍可在各分支上取局部标签。前缀权重为经过此前缀的候选数除以该组保留路径数，再乘组权重。只有一条路径经过的前缀也可贡献监督，其标签属于弱监督。

### 如何看结果

比较同一批问题的 `runs/pilot_v2/{webqsp,cwq}/validation/scores.csv`。F1 等指标是 0 到 1 的小数，差值乘 100 后为百分点。单个种子的区间只反映问题抽样波动。D-13/stats.json 中，train_questions 统计实际含标签的题数，rescued_questions 统计依靠降权候选补回的题数，postfork_questions 统计至少有一项分叉后标签的题数。structural_contrast_questions 统计在有关系标签的步骤中，至少有两个候选关系的结构特征不同的问题数。这一值表示可区分的输入，实际预测和准确率变化需看对照组。

```bash
# 首轮保持和旧 pilot 相同的样本规模与训练轮数
bash scripts/lab.sh pilot
# 同一配置只补 B、C、V
ALL_ARMS=1 bash scripts/lab.sh pilot
# 另开扩大实验，保持验证集的 64 题不变，需全量训练和验证分片
TAG=pilot_v2_512 PILOT_LIMIT=512 PILOT_EPOCHS=6 bash scripts/lab.sh pilot
# 原方法可以用 METHOD=v1 重放，原标签有结果时会复用
METHOD=v1 TAG=pilot_legacy_check bash scripts/lab.sh pilot
```

单独调用 Python 模块时默认保留 v1 行为，新方法需显式附加 `--method=v2`。测试和独立前缀重放从保存的配置读取方法版本。

### 先做少量运行，再决定是否扩大

| 命令参数 | 每个数据集的任务 | 使用范围 |
| --- | --- | --- |
| smoke | 12 道训练题，4 道验证题，1 轮，4 组 | 检查各阶段和输出格式 |
| pilot | 256 道训练题，64 道验证题，最多 3 轮，7 组 | 检查覆盖率、训练损失和耗时 |
| core | 全量训练与验证，A、D、S、U，3 个种子 | 主要机制对照，两个库共 24 次 |
| full | 全量训练与验证，十组，3 个种子 | 完整交叉实验，两个库共 60 次 |
| test | 加载指定矩阵保存的最佳权重 | 锁定配置后的留出测试，不重训 |

```bash
bash scripts/lab.sh pilot
TAG=main_v2 bash scripts/lab.sh core
# 需要完整交叉对照时才运行下一行，沿用同一 TAG 只补 B、C、V、P、R、T
TAG=main_v2 bash scripts/lab.sh full
# 完成验证集选型后，才能运行下一行
TAG=main_v2 bash scripts/lab.sh test
```

默认 GPU 0 运行 WebQSP，GPU 1 运行 CWQ，使用不同的本地端口。GPUS="2 3" 可更换编号，GPUS=0 会按顺序在一张卡上运行。进程独立，显存不合并。DRY_RUN=1 bash scripts/lab.sh core 可预览分配。服务器由调度器分配卡时要将 GPUS 设置成获准使用的实际设备编号。日志见 logs/标签_数据集.log。两组数据独立运行，较小的数据集通常先完成。

## 实时监控

前台启动时默认自动显示双卡进度条。设置 LIVE=0 可关闭自动显示。另开终端使用 watch 时，Ctrl+C 只退出独立监控。在训练所在的前台终端按 Ctrl+C 会中断训练。监控只读取日志和已有结果，使用 nvidia-smi 读取整卡的利用率和显存。无需新增依赖、开端口或启动第二份训练。

```bash
# 监控指定标签，按 Ctrl+C 退出监控，训练继续
bash scripts/lab.sh watch smoke_v2
# 查看一次
bash scripts/lab.sh status pilot_v2
# 使用自定义 TAG 时填标签名
bash scripts/lab.sh watch main_v2 --interval 10
# 不指定标签时使用 TAG 环境变量，未设置时选最近更新的启动器日志
bash scripts/lab.sh watch
```

想断开 SSH 后继续跑，可以用以下命令启动一次小样本实验。已有同标签任务运行时直接监控即可。

```bash
mkdir -p logs
nohup bash scripts/lab.sh pilot >logs/pilot_v2_console.log 2>&1 < /dev/null &
bash scripts/lab.sh watch pilot_v2
```

- 界面默认每 2 秒刷新。阶段进度条反映当前处理的题数，总进度条反映已保存的组别和种子数。长阶段每隔约 2 秒在一题或一个批次结束时写入日志。百分比和 ETA 只针对当前阶段。Qwen 进度包含复用的缓存。若长时间无更新，查看对应日志和 GPU 利用率。单道大图遍历和模型加载期间也可能没有新输出。
- 启动器日志记录下载校验和编译过程。训练日志分别保存在 `logs/<TAG>_webqsp.log` 和 `logs/<TAG>_cwq.log`。A-13 表示 A 组、种子 13。loss 为当前轮截至该批的平均损失，val_F1 和 best 来自已完成的验证。已保存计数包含同标签复用的结果。测试模式只统计 heldout.json。
- 旧版本启动的任务只能读取原有日志与结果。进程状态、阶段进度和新增计数以新版启动的任务为准。监控不会自动重启任务。
- D 组展示一份训练集统计。显存峰值为已完成训练任务中 PyTorch 分配量的最大值，不含独立 Qwen 服务。可映射条件为含可执行谓词的问题数。监督位置可判定为有标签的前缀中至少有一条记录的合取结果为满足或违反的问题数。关系掩码生效为有关系标签的前缀中至少一条记录移除一次性条件的问题数。两项均在随机视图屏蔽前统计，不能据此推断实际排序变化。仅继续标签按起点和非起点分别计数，单位为标签。旧统计缺字段时显示问号。
- 若 pilot 中非起点标签仍稀少，可另用 `TAG=pilot_extra1 EXTRA=1 bash scripts/lab.sh pilot` 对照候选范围。若可判定题数很少，先核查 `configs/freebase.json` 的规则和子图属性。不要把小样本的计数当作正式性能结果。

## 省去重复训练的比较方案

| 组 | 网络 | 监督 |
|---|---|---|
| A | 原问句与关系历史 | 未筛选的全路径 |
| B | 原问句与关系历史 | 选择性前缀，含分叉继续 |
| C | 视图、属性核验与邻域反馈 | 未筛选的全路径 |
| D | 视图、属性核验与邻域反馈 | 选择性前缀，含分叉继续 |
| S | 视图与历史，关闭属性核验和邻域反馈 | 与 D 相同 |
| U | 与 D 相同 | 只去掉分叉继续损失 |
| V | 与 D 相同 | 筛选后的全路径 |
| E | 原问句与关系历史 | 与 V 相同 |
| F | 视图与历史，关闭属性核验和邻域反馈 | 与 V 相同 |
| P | 保留属性核验，关闭邻域反馈 | 与 D 相同 |
| R | 与 D 相同 | 严格筛选，原有公共前缀监督 |
| T | 与 D 相同 | 严格筛选，分叉后保留局部标签 |

D−P 估计新增邻域反馈的作用。D−R 考察两项监督改动的合计影响，T−R 考察分叉之后的局部监督，D−T 考察降权补回的作用。D−S 估计执行反馈的作用。D−U 检验分叉继续标签。A 与 D 给出整体变化。扩展时用 C、V、U、D 区分筛选、前缀标注与继续标签的作用。A 在 EXTRA=0 时是同骨干的最短路径监督对照。上述内部对照不应冠以其他论文完整方法的名称。

另有一组无需训练的 E5 路径检索。它按问题和有向路径描述的余弦相似度做束搜索，不读取标注答案或生成视图。与学习模型比较时统一 H、束宽和 K。该基线只比较至少走过一跳的路径，学习模型允许在起点停止。无需额外训练其他大模型。

```bash
.venv/bin/python -m kgqa.frozen webqsp --tag e5_probe --limit 64
.venv/bin/python -m kgqa.audit cwq --limit 256 --extra 0
.venv/bin/python -m kgqa.audit cwq --limit 256 --extra 1
```

只跑原问句基线时，可在完成 --check-only 后下载 train、validation、e5，跳过 llama.cpp 和 Qwen。

```bash
.venv/bin/python tools/download.py train validation e5
.venv/bin/python -m kgqa.run webqsp --tag base_probe --arm A --views off --extra 0 --limit 64 --eval-limit 16 --epochs 1
```

### 验证与缓存

实验脚本从 H=4、EXTRA=0、QX=0.25、QY=0.25 起步。EXTRA 取 1 会纳入比最短路径多一跳的候选。QX 和 QY 分别表示返回集合中标注答案占比、问题与路径余弦相似度的训练分位点。取 0 关闭相应筛选。两项阈值仅从训练集计算。按验证集 F1 选择配置，同分优先保留更多有效步骤。每次修改参数、代码、数据或视图规则须用新 TAG；相同 TAG 会跳过已完成的配置，训练中断的单组从头运行，旧目录按时间保留。模块入口 kgqa.run 单独调用时 extra 默认 1，和实验脚本对照时请显式指定 --extra 0。

原始问句视图写入 data/views，按问句、链接起点及提示词缓存。模型或生成版本变化时应另存旧缓存再生成。冻结向量与训练前缀保存在本地 SQLite。网络文件系统建议先转到本地盘。图谱模式由 ChatKBQA 的 reverse_properties 和 fb_roles 构建，仅归并一一对应的反向关系。两条格式不完整的类型表行跳过。属性映射是 configs/freebase.json 中的初始规则，缺失或歧义条目只参与语义打分。执行不完整的组不标注。推理越过访问上限会显式报错，不能静默截断答案。

输出位于 runs/标签/数据集/组别-种子。stats.json 中的 root 和 later 分别是起点、非起点仅继续标签数。predicate_questions 为能映射到谓词的题数，observable_questions 为候选记录中出现确定合取结果的题数，不能替代独立标注的前缀评价。若 later 很少，应把结论限定在起点判断。仅有答案指标不足以说明推理路径可靠。epochs.jsonl 保存损失与验证指标，best.pt 保存最佳权重。矩阵的 validation/scores.csv 先按题平均种子，再以问题做配对重采样。正式评价默认 10,000 次。延迟只计编码后搜索。

### 领域数据与独立前缀

在 data/domain 下准备 train.jsonl、validation.jsonl、test.jsonl。每行应有 id、question、seeds、answers、graph、cluster。节点与关系键为字符串，graph 为头实体、关系、尾实体组成的三元组列表。同一原问题的改写共享 cluster 且必须归到同一划分。按本领域模式补充 configs/domain.json 的 aliases 和 predicates。先用 python tools/check.py --domain 核查划分，再用 python -m kgqa.local domain 和 python -m kgqa.matrix domain --tag domain_v2 --arms A D S U P R T --method=v2 运行。没有领域数据时不产生领域结果。

kgqa.prefix 用已保存的模型重放独立标注的位置。参考 JSONL 每行包含 dataset、qid、pid、start、prefix、depth、action、forced、relations、stratum。prefix 为定向关系数组，action 为 go、end、mixed 或 unknown，forced 为 none、dead 或 limit，relations 为允许的关系集合。将 D、S、U 三组各个种子的 decisions 文件合并，再交 evaluation/process_eval.py。参考查询与人工判断不进入训练。

## 数据与模型出处

[RoG WebQSP](https://huggingface.co/datasets/rmanluo/RoG-webqsp) · [RoG CWQ](https://huggingface.co/datasets/rmanluo/RoG-cwq) · [ChatKBQA](https://github.com/LHRLAB/ChatKBQA) · [Qwen2.5 GGUF](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) · [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) · [llama.cpp](https://github.com/ggml-org/llama.cpp)

## Windows

已有本地环境可从项目根目录运行下列命令。无需重新下载已校验文件。

```powershell
.\.venv\Scripts\python.exe tools\check.py
.\scripts\smoke.ps1 -Dataset webqsp -Tag smoke_win
```

