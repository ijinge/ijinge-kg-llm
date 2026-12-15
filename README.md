# LLM–KG 协同推理实验

用冻结的 Qwen2.5-7B-Instruct Q4_K_M 提取问句视图，用冻结的 multilingual-e5-base 编码文本。训练部分只更新 GRU 关系预测网络、视图融合层和终止头。WebQSP 与 CWQ 分开训练。训练标签取自问答节点与图谱路径，模型不读 SPARQL。全量运行前建议先验证可执行条件和非起点分叉的覆盖率。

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

## 新版实验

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

