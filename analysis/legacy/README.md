# 蛋白质距离预测中的三种评测陷阱｜复核说明

本包支持对应中文短文的 4 页正文及 1 页附录。研究对象为公开分子模拟中的 **三个片段中心距离**，不是完整三维构象、结合或功能预测；没有新增湿实验或新分子模拟。任务是给定一条已经观察到一段时间的轨迹，预测未来距离。跨蛋白不表示只给氨基酸序列、不提供轨迹就能预测。原 A100 归档没有更改，本次增加的拟合均在本地 CPU 完成。

## 快速核对

解压后进入含本文件的 `ATLAS_evaluation` 目录。在 Python 3 中运行 `python3 quick_check.py`，不需第三方包和网络。它检查文件哈希、四折分组及逐轨迹记录与摘要的一致性，打印分割实验和九尺度结果。该命令不重新训练。表格重算后，若只检查数字可用 `python3 quick_check.py --tables-only`。不要使用 `python -O`，否则会跳过断言。

读表时 `ps=100/1000/5000` 对应 0.1/1/5 ns；MAE 单位 Å，MSE 单位 Å²。`gain` 是逐条目计算 100×(1−候选 MAE/参照 MAE) 后的等权平均，正数表示候选更准。先平均种子预测，再计算单条轨迹、每个时距所有起点和三个距离的 MAE；再在条目内平均测试折，最后配对。百分数不可直接相减。`lo`、`hi` 为固定预测下按**条目**配对重抽 50,000 次得到的 2.5%、97.5% 分位数（种子 20261221）；不模拟复训，不能解释为外部总体或训练过程的完整不确定性。组内训练共享、各折训练集重合，`fold0..3` 另给四个条目组的结果；只在跨蛋白任务中对应独立留出的测试组，不是四次独立试验。

## 论文与文件对照

- **表 1、表 A1**：`paired.csv` 是历史单轨迹比较（主要组 `new` 24 项、前期组 `old` 8 项），`short_by_entry.csv` 和 `summary_100ps.json` 新增两条轨迹合训、绝对量消融。`H` 保持当前、`A` 最近 12 帧均值、`M` 多层感知机、`P` 含历史位置编码的 Transformer、`U` 无位置编码版本、`L`/`OLS1` 含截距完整线性模型、`Diff1` 仅用历史差值，后缀 2 指两条轨迹合训。两条轨迹训练的 neural 分数和选轮在 `dual/`。**单轨迹**比较保留原先的 9979 个起点、标签组合和三个初始化。双轨迹神经网络先从未涉及测试曲线的两次互换验证记录选出每个种子的步数，再在打乱混合的两条训练轨迹上训练；验证曲线来自此前单轨迹同任务记录，实际测试轨迹的损失不参与选步。
- **表 2**：`split_demo.csv` 用完全相同测试起点，比较不应采用的随机交错、时间隔离、跨轨迹三种训练来源。只在演示交错划分时允许测试目标帧出现在训练输入。`target_in_train_history` 是交错方式下的比例（0–1），训练和测试起点均相对连续 12 帧输入的首帧。另一条轨迹对照使用相同训练时间索引，在两个候选训练轨迹上独立拟合、取两次测试 MAE 的均值。组间还可能相差时间漂移等，不把全部差距归因于泄漏。
- **第 4 节**：`batches.csv` 每个起点比较 MLP 与均值的三通道平均绝对误差之差，先合并同一测试轨迹的两种训练角色的损失，再对每条轨迹按 50/200/500 个连续起点分块；尾部不足整块的舍去。以块均值样本标准差除以块数平方根得到 `block_se`，以等长序列的逐点标准差除以起点数平方根得到 `iid_se`；方差等效数 `n/(block_se/iid_se)^2`。报 96 条轨迹的中位数，仅针对这一特定均值，块间可能还有依赖，未声称已达到平台。
- **图 1、附录 A.2**：`linear.csv` 给出拟合内和测试 MAE、MSE、相对训练标准差的均值位移、偏离 Mean12 的平方项和交叉项（两项相加等于测试 MSE 差）。`association_points.csv` 的 x=100(1−A/M)，y=100(1−P/M)；`association.csv` 对比组别、删一法、剔除五个点名条目、改用绝对差；`split_correlations.csv` 的两轴由不同测试轨迹计算，但仍共享蛋白与部分拟合数据。`neural_gap.csv` 含逐折训练与测试 MAE、超出各通道历史范围的比例。相关性不是因果证据。
- **表 3**：`ns_by_entry.csv` 与 `ns_by_replica.csv` 分别按条目和轨迹列出结果，`ns_pairs.csv` 配对。`local` 在每个条目用两条轨迹拟合，对第三条轨迹测试，轮换三次。`transfer` 为四折未见蛋白预测，`split.csv` 列出所属组，折 q 的测试组为 q，验证组为 (q+1) mod 4，另外两组拟合。分组只用来源面板、链长及 CATH 拓扑，`assign.py` 以 `topology.csv` 重建。四项缺 CATH 资料，在分组中各作单例。`selection.csv` 给出网络超参网格及入选标记，`classic_scores.csv` 和 `smoothers.csv` 给出传统模型及窗口参数。`smoothers.csv` 的 `validation_*` 在 local 是训练侧评分，transfer 为验证组评分；均未使用测试集。空白表示不适用，不是 0。
- **图 2、第 7 节**：`matched_by_entry.csv`、`matched_replica.csv`、`matched_pairs.csv`、`matched_selection.csv` 比较匹配历史的网络、等权、短窗和九尺度组合，`mode=mae` 取所有起点，`sparse_mae` 为每条轨迹从第一个起点开始，每 1001 帧取一次，共 9 次，最长 501 帧历史至未来 500 帧之间不重叠；不保证统计独立。`matched/*.json` 存训练组、验证组、测试组、权重和分数。长权重矩阵为 9 行（宽度递增）× 3 列（0.1/1/5 ns）。

## 纳秒任务细节

每条轨迹按 10 ps 一帧记录。移除时刻 0 后有 10,000 帧，取零基索引 500 至 9499 为预测起点；每个目标为未来第 10、100、500 帧的真实距离。测试含每条轨迹全部 9,000 个起点，跨蛋白训练和验证每十个取一个（43,200/21,600 个），不跨轨迹拼接窗口。各测试蛋白只用起点当下及更早的历史，不计算其全程标准化参数。原 100 ps 比较的起点、标签和参数选择与纳秒任务不完全一致。

- `Hold` 当前距离，`A` 12 帧均值；`Short` 在 1/3/6/12 帧中选一，`Long` 扩到 24/50/100/200/501 帧（总计 9 个）。`Equal` 直接等权平均 9 个均值。`Mix4`、`Mix` 在训练数据上用最小二乘拟合 4、9 个均值的非负且和为 1 的组合，每个时距共享一个三通道通用的权重向量。基于 SciPy SLSQP，检查单纯形约束及一阶最优性。没有对测试蛋白重新估权。
- `VAR` 为直接多步、含截距的 12 阶向量自回归，将特征改写为当前距离和 11 组相对历史差值，预测位移；`DVAR` 去掉绝对量，仅保留差值。`OU` 只拟合独立通道、以训练均值为中心的线性条件均值，逐时距将系数裁剪到 [0,1]，不是完整随机方程估计。`EDMD` 在常数、3 个一次和 6 个二次项上拟合直接滞后 Koopman 算子，读取一次项。`MSM` 对标准化三维距离做 k-means++ 初始化的 32 状态聚类（40 轮），对每个时距直接计数、行归一化、输出状态中心的条件均值。三者只给当前帧，不是等历史对照。没有作可逆性、隐含时间尺度或 Chapman–Kolmogorov 检验。其在此点预测任务的表现不能推论一般动力学建模能力。
- `M` 和 `P` 用 12 帧预测 Mean12 以外的残差；`M0/P0` 置零标准化当前距离，仅保留差值，并非无位置编码。`M9/P9` 则只读九个窗口均值之间的信息：八种较长的均值相对当前的差值由长到短排列，前补三个零常量，当前槽也为零以重用网络形状；输出加回 12 帧均值，因而最终预测含当前水平。填充槽未做掩码，位置编码仍存在，不代表网络最优配置。MLP 5351 参数，T+ 5355 参数。三个种子 11、29、47，批量 1024，AdamW 权重衰减 0.01，MSE 训练，学习率按余弦降至初始值的 5%。跨蛋白每一折、架构、特征版本从两个初始学习率 (0.001/0.003) 与三个检查点 (3/6/12 轮) 中按三个初值集成后的平均验证 MAE 选一个组合，覆盖九个输出。local 网络固定 6 轮、初始学习率 0.001。比较条件不同，不能将两个任务的误差差直接解释为跨蛋白代价。

## 复现步骤

本轮使用 Python 3.12.16，NumPy 2.5.5、SciPy 1.18.1、PyTorch 2.16.0，macOS arm64 CPU，海量窗口不作为独立生物样本。旧档细节见 `prior_README.md` 和 `protocol.md`。请在解压目录的副本中操作，脚本会更新派生表、权重或运行时间。其他平台或版本的优化器、线性代数库和聚类实现可能带来末位差异。

```sh
# 复算论文所用的已存结果。前六个 Python 脚本只需 NumPy/SciPy。
. ./settings.sh
python3 assign.py
python3 diagnose.py
python3 classic.py
python3 aggregate.py
python3 verify.py
python3 quick_check.py --tables-only
# 读入多尺度训练日志并重新汇总；此脚本导入 torch
python3 multiscale.py --summary
```

`verify.py` 不依赖 PyTorch，单独以 NumPy 双精度正向复算所有新增入选模型，核验旧档及划分、原始任务双轨迹选步、跨蛋白选中检查点的验证误差、测试分数、凸组合权重约束。均值以从近到远逐帧求和复核，不用训练代码的累积和差。`verified.json` 为本轮记录：1,224 组种子权重，2,880 项集成测试 MAE（不含额外稀疏比较），复算差异最大约 4.32×10⁻⁸ Å。对未选网络只保留验证分数，不在 `verify.py` 中重训未选权重。原 A100 网络复核见 `audit.json` 与 `audit.py`。可选的 CPU 全部重训：

```sh
. ./settings.sh
python3 train_revision.py dual
python3 train_revision.py transfer
python3 train_revision.py invariant
python3 local_nn.py
python3 aggregate.py
python3 multiscale.py
python3 verify.py
```

`dual/` 与 `local/` 各有 576 组种子权重，`transfer/`、`invariant/`、`matched/` 各 24 组入选权重；每个 NPZ 含三个初值，内部 JSON 记录参数选择及逐项测试误差。`manuscript.py` 和 `styles.py` 是稿件排版源，`bash render.sh` 需要 macOS 系统字体、ReportLab、Pillow、Poppler、NumPy、SciPy。叙述中的数字与文字是固定论文稿，不会随重新训练自动改写。`revision_protocol.md` 是看过原结果后、本轮计分前的内部计划，`supplement.md` 和 `matched.md` 标记追加对照，均非预注册。重新训练也不会把已经探索过的 32 项自动变成独立外部验证集。

## 许可、来源与变换

Vander Meersche Y, Cretin G, Gheeraert A, et al. ATLAS: protein flexibility description from atomistic molecular dynamics simulations. Nucleic Acids Research. 2024;52(D1):D384-D392. https://doi.org/10.1093/nar/gkad1084 。原始数据：https://www.dsimb.inserm.fr/ATLAS/ ，按 CC BY-NC 4.0（https://creativecommons.org/licenses/by-nc/4.0/）非商业使用。研究者选择 32 项，移除零时刻，按序列近似三等分提取 Cα 几何中心间距，并复用拓扑标注及模拟链信息。没有重发全原子轨迹。`sources.csv` 包含来源、下载包和三条轨迹哈希；`panel.csv`、`topology.csv` 记录条目与元数据。数据提供者未参与或背书本研究。未投递，未经同行评议。
