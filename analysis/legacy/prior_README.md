# 蛋白质片段间距离的短时预测：配套数据和复算程序

这是一项未发表的计算比较，不是新做的分子动力学模拟。新增组有 24 个 ATLAS 条目，旧组有 8 个条目，登录号不重复。每个条目各自训练、验证和测试，不是把在 8 种蛋白质上学到的模型直接应用于另外 24 种。模型只预测三个距离的变化；没有原子级构象预测、功能评估或实验验证。

## 先读哪张表

- `panel.csv`：条目标识、模拟链长、来源与 UniProt 信息。`new` 为新组，`old` 为前期组。`protocol.md` 是计算新组误差前确定的内部方案，不是公开预注册；`extra_controls.md` 说明主方案之外的补充对照。
- `by_protein.csv`：32 个条目 × 3 个时距。`M` 为 MLP，`P` 为加历史位置编码的 Transformer（T+），`U` 为无历史位置编码的 Transformer（T0），`A` 为 12 帧均值，`L` 为普通最小二乘，`H` 为保持当前值。后缀 `_A` 表示距离单位 Å，`_pct` 为百分数；例：`PM_pct` 为 100 × (1 − T+ 的 MAE / MLP 的 MAE)，正值表示 T+ 误差更低。`winner_MAP` 只在 M、A、P 三者中取最优，`winner_all` 比较全部六种方法。`reverse` 是逆序输入后重新计分，`change` 是交换前后预测结果的平均绝对差，`reverse_penalty` 正值表示逆序后误差上升。
- `means.csv`：各分析组和时距的等权均值。`paired.csv`：逐项配对后求平均，`delta_A` 是候选方法减参照方法的绝对量差值（负值有利于候选）；`gain_pct` 则为相对降幅（正值有利于候选）。`lo_pct/hi_pct` 是分组内按条目重采样得到的中心 95% 区间。`omit_` 是逐一去掉条目的均值范围。`win` 以条目计，`trajectory_wins` 先合并同一测试轨迹的两折再计；不将后者当作独立样本。`gain_11` 等是在不集成时对各随机种子单独计分。`all` 为合并组；按链长分层仅为探索。
- `audit.csv`：逐折、逐神经网络、逐时距的 1 728 行记录。`fold` 依次表示训练、验证、测试的轨迹号。`mae` 和 `np_mae` 分别为 A100 结果和独立 NumPy 复算结果。另含三种距离单独的 MAE、初值分数及选轮。`controls.csv` 包含逐折的简单参照。`audit.json` 为复算检查，`crosscheck.json` 为另用 biotraj 读取最短与最长新增条目的交叉检查。

## 仅复核结果，无需 GPU 和联网

保持目录结构不变，进入解压后的 `ATLAS32`，使用 Python 3.12 或更高版本与 NumPy 2.x。计算前可先在 macOS 或 Linux 执行 `shasum -a 256 -c SHA256SUMS`。校验清单是交付时的状态，重新运行会更新运行时间等字段。

```sh
python3 controls.py
python3 stats.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 audit.py
```

第一步从三距离序列重新拟合最小二乘基线并计算保持当前值、移动平均。第二步读取两份 A100 归档和 `controls.csv`，重新生成三张汇总表。第三步不用 PyTorch，独立重建窗口与标准化，用双精度复算所有入选权重的验证及测试结果，核查选轮、逆序输入与 T0 排列不变性。预定义数值容差为 0.000001 Å。也可仅运行 `python3 audit.py 1nh2_B` 测试单个条目，产生单独的 sample 文件。不要在 `python -O` 下运行，否则断言会被跳过。

## 归档结构与来源

- `Expanded_ATLAS_A100.zip`：本次 24 条的原始导出。内含 `signals/标识.npz`（双精度数组 `D`，轴为 3 条轨迹 × 10 000 帧 × 3 个距离，顺序 AB、BC、AC，单位 Å）及同名 JSON（原始压缩包、三条 XTC、提取数据的校验码和数据检查记录）。新档 SHA-256：`e558aecef1b502f5c37b39a18b38764608e516b999187451e2576294f03774fd`。
- `Temporal_ATLAS_A100.zip`：原 8 条目的前期同方案结果，未额外训练。对应的距离和记录在 `original_signals/`。旧档 SHA-256：`fda3bb26aa7b74b35440c35aa2caed987b96a22bcff1c5886d8852c5017e0cfa`。
- 两份归档中的 `experiment.json` 记录环境、设置、逐项测试和逆序结果；`条目/123_M.npz` 等包含三个种子的权重及 60 轮的验证误差。每项有 3 个架构 × 3 个初值 × 3 条训练轨迹 = 27 次独立优化，交换验证和测试角色时共用优化路径但分别按验证集选轮，故每项有 54 组入选权重。32 项共 864 次优化、1 728 组入选权重，其中 648 次优化来自本次新增组。每项 6 折 × 3 时距 × 4 种主要方法 = 72 项集成或基线测试 MAE，总计 2 304 项。
- `cohort.py`：数据读取与一致性检查。`models.py`：两次 Colab 运行共用的模型与训练代码。`experiment.json` 的 `plan` 字段是 `panel.csv`、`protocol.md`、`models.py` 按该顺序逐字节拼接的 SHA-256，核验前不要用电子表格软件重新保存 CSV 文件或改变换行格式。
- `crosscheck.py`：可选的原始轨迹交叉检查，需另装 biotraj 1.2.2 和 NumPy，并按 `sources.csv` 中的网址取得新组最短和最长两条模拟链的归档，分别命名为 `1nh2_B.zip` 和 `5dje_B.zip` 后执行 `python3 crosscheck.py 原始归档所在目录`。另一个读取程序提取 Cα 坐标，然后以分段权重矩阵计算距离，核对两条链、六条轨迹的 180 000 个数值。其余条目未逐个用第二种解码器复查。

## 从头复训（可选，会消耗 GPU 计算单元）

两个 `.ipynb` 各含实际运行过的代码，已移除输出，不含凭据。分别在全新的 Colab A100 运行时打开 `ATLAS_new24.ipynb` 或 `ATLAS_original8.ipynb`，依次运行两格。第一格从 ATLAS 官网读取压缩包（新增组约 5.08 GB，旧组另计），第二格训练并下载结果。确认输出完整后释放运行时。仅离线复算无需运行笔记本。新组的运行环境为 Python 3.13.18、PyTorch 2.14.1+cu130、NumPy 2.4.6，设备为 NVIDIA A100-SXM4-40GB。硬件、软件和并行实现的不同可能导致复训值末位不同；重新打包还会改变时间戳和文件哈希。

训练输入为 3 个当前距离和 11 × 3 个相对当前的历史差值。按训练轨迹标准化，历史共用滞后尺度。一个模型同时输出 3 个距离 × 3 个时距的变化量，用均方误差训练，以验证平均绝对误差选轮。汇总时先对三个种子的预测取平均，再算测试 MAE；先按条目平均 6 折，再计算各条目相对差异，最后按条目等权平均。请勿把相邻窗口、重复使用的轨迹、折或种子当成独立生物学样本。

## 数据许可与引用

原始模拟与条目信息：Vander Meersche Y, Cretin G, Gheeraert A, et al. ATLAS: protein flexibility description from atomistic molecular dynamics simulations. Nucleic Acids Research. 2024;52(D1):D384–D392. https://doi.org/10.1093/nar/gkad1084 。来源：https://www.dsimb.inserm.fr/ATLAS/ ，数据许可 CC BY-NC 4.0（https://creativecommons.org/licenses/by-nc/4.0/）。本包用于非商业复核。保留原作者署名；所做变换为筛选条目、移除零时刻、按序列分段、计算几何中心间距离及模型比较，不包含整套原子轨迹。`sources.csv` 给出各项来源和哈希。原始数据提供者并未参与本分析或为本报告背书。
