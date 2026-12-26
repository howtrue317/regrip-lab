<h1 align="center">ReGrip Lab</h1>

<p align="center"><strong>多物体操作与主动视觉恢复</strong><br>
机械臂抓空了，怎样找准指定物体？什么时候值得再看一眼？</p>

<p align="center">
  <a href="https://howtrue317.github.io/regrip-lab/targets.html"><strong>在线演示 · 播放与逐条复盘 ↗</strong></a> ·
  <a href="../README.md">English</a> ·
  <a href="target/README.md">复现指南</a> ·
  <a href="target/LOG.md">实验日志</a> ·
  <a href="../results/target">逐条记录</a>
</p>

<p align="center">
  <a href="https://github.com/howtrue317/regrip-lab/actions/workflows/checks.yml"><img src="https://github.com/howtrue317/regrip-lab/actions/workflows/checks.yml/badge.svg?branch=main" alt="GitHub Actions 自动化测试"></a>
</p>

**第一次抓空后，只能重试一次。** 给 Fetch 机械臂一张色卡，它要从多个物块中抓起指定目标，放到距目标点 24 毫米以内，同时避免误抬或推走邻物。在遮挡方向会变化的 MuJoCo 连续操作测试中，按需补拍让两件都放好的任务从 **416/480 提升到 473/480**。

[![四物体对照。左边按预测面积判断，误碰邻物。右边结合不确定性补看背面和侧面，把紫色目标放到距目标点 1.3 毫米的位置。点击播放。](media/targets/four.png)](https://howtrue317.github.io/regrip-lab/targets.html#clip-four)

[播放四物体对照](https://howtrue317.github.io/regrip-lab/targets.html#clip-four) · [连续放好两件](https://howtrue317.github.io/regrip-lab/targets.html#clip-sequence) · [看补拍造成的退步](https://howtrue317.github.io/regrip-lab/targets.html#clip-loss) · [自己换色卡](https://howtrue317.github.io/regrip-lab/targets.html#case-8030921-0)

## 什么情况下值得补拍？

| 独立仿真测试 | 对照 | 开发集选出的策略 | 额外读帧 | 配对提升与 95% 区间 |
|---|---:|---:|---:|---|
| [三物体，指定一件](../results/target/test.json) | 正面 3,384 / 3,600 | **3,571 / 3,600** | 497 | +5.19 个百分点 [+4.50, +5.94] |
| [连续两件，中途不重置](../results/target/chain/test.json) | 正面 416 / 480 | **473 / 480** | 960 次抓取多读 170 帧 | +11.88 个百分点 [+9.38, +14.58] |
| [四种宽度，两处遮挡](../results/target/four/test.json) | 原规则 2,320 / 2,400 | **2,385 / 2,400** | 873，原规则 483 | +2.71 个百分点 [+2.13, +3.33] |

**只改变指令，保持物理状态一致。** [12,625 参数的卷积网络](../src/regrip/target/segment.py)利用色卡和 64 × 64 RGB 图分割目标、邻物和背景。[几何投影](../src/regrip/target/policy.py)给出连续 XY 纠偏量。三物体和四物体实验中，每次换色卡都恢复到同一次试抓后的状态，统计区间按整个布局重采样。连续操作则保留第一件放下后的物理状态，即使第一次失败也继续执行。

**先排除单纯换机位带来的收益。** 三物体实验中，补拍救回 191 次，新增 4 次失败。同预算随机补拍只完成 3,415 条。由于挡板只在前方，固定 −90° 相机能完成 **3,600/3,600**。当挡板方向随任务变化，固定侧面完成 421/480，按需补拍达到 473/480。最多看三路的备选方案完成 **479/480**，代价是多读 330 帧。[查看六种策略](https://howtrue317.github.io/regrip-lab/targets.html#sequence)。

**用误差估计判断何时再看。** 学习位置修正量虽然降低了中位误差，却使开发集放置率下降。最终保留几何动作，用预测的不确定性比较视角。四物体开发集的 11 次失败中，原面积规则有 8 次没有补拍。加入不确定性判断并允许第三视角后，独立测试多挽回 65 次，新增失败为零。[剩余 15 次失败](https://howtrue317.github.io/regrip-lab/targets.html#four-fail)均可逐条回看。每次读四路相机可完成 2,399/2,400，需额外读取 7,200 帧。

**控制额外读帧数。** 在[事后对照](target/BUDGET.md)中，固定新策略的 667 次第二视角，仅把 206 次第三视角随机分配。4,000 次重排平均成功 2,348.54 条。新规则在相同的 873 次额外读帧下完成了 2,385 条。[组件消融与同预算对照](../results/target/budget.json)。

## 真实图像中也有效吗？

结合 [DINOv2-S/14](https://github.com/facebookresearch/dinov2) 和 [OpenCV](https://github.com/opencv/opencv)，在 [BOP 公开数据](https://bop.felk.cvut.cz/datasets/)上做两种离线评测。一种从标注好的候选区域中选出目标，另一种只给一张带掩码的参考图，在完整查询图里直接找点。这里只验证视觉定位，机械臂操作结果均来自仿真。

* HomebrewedDB 整图找点从 1,330 命中提升至 1,432/1,693。同一规则在 **YCB-V 和 HOPE 分别少命中 7 次和 6 次**。[对照最初四套数据](https://howtrue317.github.io/regrip-lab/targets.html#external)。
* 在这四套数据上交叉验证置信度判据，再用独立的 **T-LESS** 测试。额外读帧从 1,722 降至 437，**减少 74.62%**。2,018 条指令的命中数从 1,519 到 1,520，区间跨过零。每多读一帧扣 0.04 分时，单帧总分仍最高。[试调成本](https://howtrue317.github.io/regrip-lab/targets.html#transfer) · [第五套实验设计](target/TRANSFER.md) · [测试结果](../results/target/point/tless.json)。

## 本地运行

建议使用 Python 3.12，在仓库根目录运行。前四条命令使用随仓库提供的数据，无需 GPU 或外部图像。

```bash
python -m pip install -e ".[dev]"
regrip target demo --simulate        # 同一物理状态下，对比两次纠偏
regrip target four                   # 重跑四物体遮挡案例
regrip verify                        # 核对全部版本及统计结果
regrip target sequence               # 连续两次放置，需要离屏 OpenGL
```

[65 个文件的复算校验](../results/target/reproduction.json) · [完整复现指南](target/README.md) · [中文实验解读](target/NOTES.zh-CN.md) · [开源项目和数据来源](../THIRD_PARTY.md) · [原单物体实验](https://howtrue317.github.io/regrip-lab/experiments.html)

首次抓空由脚本设置，底层控制器固定，相机已标定，策略在有限机位中选择。物体编号、真实分割掩码和物体坐标只用于生成任务、监督或判分。Apple M5 单线程下，按需补拍的平均决策耗时为 **1.27 毫秒**，固定双帧为 2.24 毫秒。[三轮计时](../results/target/timing/report.json)从内存中的图像开始，未计相机采集与机械臂运动。

---

## 历史版本

<details>
<summary><strong>v0.2 · 外观变化与按需补拍</strong></summary>

**单帧策略在 4,800 项仿真测试中成功放置 4,683 次。** 首版卷积网络成功 3,990 次。新版从 83.13% 提升到 **97.56%**，配对提升 **14.44 个百分点**，95% 区间为 +12.75 至 +16.15。测试包含 600 个新位置，每个位置切换 8 种条件。统计时每个位置的 8 条结果一起抽样。

[![同一画面中有绿色物块和浅绿色标记。首版模型把 214 个放置标记像素认成物块，物块放置误差为 180.9 毫米。新版避开了标记，最终误差为 5.7 毫米。](media/decision-388452.png)](https://howtrue317.github.io/regrip-lab/experiments.html#clip-marker)

[播放成功案例](https://howtrue317.github.io/regrip-lab/experiments.html#clip-marker) · [播放退步案例](https://howtrue317.github.io/regrip-lab/experiments.html#clip-miss) · [检查这一帧的误检](https://howtrue317.github.io/regrip-lab/experiments.html#case-open-color_marker-388452) · [中文实验记录与下一步](research/NOTES.zh-CN.md) · [复现实验](research/README.md)

## v0.2 实验如何改进策略

**从一次退步定位问题。** 当夹爪没有闭合且放置标记换色时，首版视觉模型在原色物块上只成功 418/600，旧红色规则能成功 528 次。保留[这次失败](../results/variation/compound.json)后，重新采样位置，逐一切换夹爪命令、物块颜色和标记颜色，观察是哪项变化影响了放置。

**用同一姿态的不同配色训练。** [20,939 参数的卷积网络](../src/regrip/variation/semantic.py)既学习区分背景、物块和放置标记，也约束两张图的物块预测保持一致。部署到仿真时，[策略](../src/regrip/variation/policy.py)只看一张 64 × 64 RGB 图像、相机安装角和最近 20 步夹爪记录。几何投影和学习残差给出连续 XY 纠偏量，最多重抓一次。仿真物体编号只用于训练标签和事后核对。

| 新版测试 | 首版卷积网络 | 配对训练模型 | 原始记录 |
|---|---:|---:|---|
| 600 个位置，各 8 种条件 | 3,990 / 4,800 | **4,683 / 4,800** | [配对统计](../results/factor/factor.json) |
| 其中，夹爪未闭合且物块与标记都换色 | 398 / 600 | **582 / 600** | [逐条动作](../results/factor/factor.csv) |
| 常规 50 毫米物块独立复测 | **589 / 600** | 588 / 600 | [明细](../results/factor/regular.json) |
| 视角、摩擦等变化的 50 毫米物块独立复测 | 598 / 600 | **600 / 600** | [明细](../results/factor/shifted.json) |

4,800 项测试中，新版挽回 **699** 次，新增 **6** 次失败。同样使用配对训练的二分类模型成功 **4,685** 次。三分类在开发集胜出，测试时按[预先锁定的方案](../results/factor/frozen.json)报告。这些结果支持整套改动，无法证明单独增加一个标记类别有额外收益。

**按需读取另一侧相机。** [独立的 1,200 个位置](../results/second/test.json)中，单视角成功 1,169 次，目标像素不足时按需补看成功 **1,187 次，只多读 72 帧**。每次重抓都读取两路图像的对照成功 1,185 次，多读 1,080 帧。这里的触发条件是主相机预测少于 7 个物块像素。实验没有模拟硬件切换延迟。[逐个查看 72 次补拍](https://howtrue317.github.io/regrip-lab/experiments.html#second)。

**两项真机日志验证。** [UR10](https://huggingface.co/datasets/benudavis/cluttered_grasp) 的混合采集批次放大了时间窗口模型的表面提升。[UR5-Fail](https://huggingface.co/datasets/paulpacaud/ur5fail_test_dataset) 中，多视角变化模型的测试平衡准确率从 57.24% 降到 51.70%。两项模型都只用于离线诊断。尚未进行真机闭环验证。[实验设计](research/DESIGN.md) · [实验日志及退步记录](research/LOG.md) · [冻结结果](../results/field/holdout.json)

```bash
python -m pip install -e ".[dev]"
regrip verify                        # 离线复算发布统计
regrip factor test --workers 4         # 用 CPU 重跑配对抓放
regrip second test                    # 单独复测按需补拍
```

</details>

<details>
<summary><strong>v0.1 · 单物体重抓与相机标定</strong></summary>

以下保留原有红色方块实验与独立的种子划分。[打开旧版演示](https://howtrue317.github.io/regrip-lab/index.html)。

[![相同试抓下的两次重放。左边按固定步长重抓失败，右边同时修正两个方向后成功放置。](media/replay.gif)](https://howtrue317.github.io/regrip-lab/index.html#demo-510005)

**同一次试抓，只能再抓一次。** 左边沿 X 负方向移动 51 mm，方块最后离目标 **305.0 mm**。右边同时修正 X 和 Y，最终误差 **7.7 mm**。这个场景只用连续几何也能成功，误差为 3.3 mm。[播放 510005](https://howtrue317.github.io/regrip-lab/index.html#demo-510005) · [查看六种策略的决策记录](media/replay.json)

在同时改变视角、摩擦、方块颜色和初始定位误差的 600 个新场景中，连续几何加学习残差成功放置 **591/600（98.50%）**。其中，直接搬运会失败的场景有 500 个，最终挽回了 **491/500（98.20%）**。前者是总体放置成功率，后者是针对默认动作会失败的场景计算的恢复率。

## 项目做了哪些改进

1. **让不同策略面对同一次失误。** 在 [Fetch 仿真环境](../src/regrip/sim.py)中，机械臂完成 31 步试抓后保存物理状态。每次都从这一刻重放一种操作。共记录 **5,160 个决策状态、30,960 条固定动作分支**。用同一场景的成败对照，能区分“模型选错动作”和“根本没有可用动作”。
2. **从选方向改到估计毫米级偏移。** [融合模型](../src/regrip/learning.py)根据一张 64 × 64 图像和最近 20 步夹爪状态，分别估计六个动作的成功概率。[几何控制器](../src/regrip/geometry.py)把颜色质心反投影到方块中心所在的水平面，算出连续的 XY 位移。再用 1,706 个可见训练样本拟合[残差网络](../src/regrip/residual.py)，每轴最多修正 **18 mm**。
3. **用未来状态检验动作选择。** 冻结视觉与夹爪编码器，给定候选动作，让[预测模型](../src/regrip/forecast.py)估计接下来四个时刻的方块位移和夹爪开度。[单步规划器](../src/regrip/planning.py)按预测抬升量选择重抓动作，再单独检查最终放置是否成功。

## 哪部分带来了提升

两组独立复测都使用新种子，各有 600 个场景。每组包含正常抓取、闭爪失效、X 偏移、Y 偏移、下探过浅和双轴偏移[六类工况](PROTOCOL.md#scenes)，每类 100 个场景。

| 试抓后的决策 | 常规组 · 600 | 分布变化组 · 600 |
|:--|--:|--:|
| 直接搬运 | 122 · 20.33% | 100 · 16.67% |
| 原位重抓 | 303 · 50.50% | 300 · 50.00% |
| 颜色质心 + 固定步长 | 548 · 91.33% | 545 · 90.83% |
| 图像与夹爪时序模型 + 六个固定动作 | 553 · 92.17% | 517 · 86.17% |
| 六个固定动作事后选最优¹ | 555 · 92.50% | 554 · 92.33% |
| 已知标定 + 连续几何 | **583 · 97.17%** | 584 · 97.33% |
| 同样的几何 + 学习残差 | **583 · 97.17%** | **591 · 98.50%** |

¹ 事后最优要看完六个动作的真实结果，表示这组动作能达到的上限，执行时无法使用。

**为什么要改动作空间？** 在分布变化组，六个固定动作全部失败的场景有 46 个。连续几何加残差把这 46 个全部救了回来，但又漏掉了 9 个原本存在成功动作的场景。纯几何比固定步长多成功 39 次，这一步同时引入了相机标定信息和连续动作，无法单独归因。

**学习残差贡献了多少？** 只有表格最后两行保持了相同的相机信息和动作形式。分布变化组挽回 7 次，没有新增失败，净增 **1.17 个百分点**，95% 区间为 +0.33 至 +2.00。常规组挽回 2 次，新增 2 次失败，净增 **0.00 个百分点**，区间为 −0.67 至 +0.67。区间按工况分层，对场景做配对重采样，不包含重新训练的波动。

[![残差改变了 11 个场景的结果，9 个由失败变成功，2 个由成功变失败。横轴为最终误差，虚线是 24 毫米阈值。](media/changes-zh.svg)](../results/audit.csv)

[筛选全部 1,200 个复测场景](https://howtrue317.github.io/regrip-lab/index.html) · [配对统计](../results/audit.json) · [从 CSV 重绘此图](../scripts/plot_changes.py)

## 一次挽回，一次修正过度

下面两段视频的左边都只用几何，右边加上学习残差。点击画面可以播放对应轨迹，并查看该场景下的相机输入和决策。

| [挽回成功 · 510129 ↗](https://howtrue317.github.io/regrip-lab/index.html#demo-510129) | [修正过度 · 410200 ↗](https://howtrue317.github.io/regrip-lab/index.html#demo-410200) |
|:--|:--|
| [![原本放偏，修正后成功](media/residual-510129.png)](https://howtrue317.github.io/regrip-lab/index.html#demo-510129) | [![原本能放好，修正后失败](media/residual-410200.png)](https://howtrue317.github.io/regrip-lab/index.html#demo-410200) |
| 误差 **27.1 → 3.7 mm** · [决策日志](media/residual-510129.json) | 误差 **2.8 → 26.7 mm** · [决策日志](media/residual-410200.json) |

判定成功需要曾经抬起方块超过 50 mm，最后连续五个控制步保持松爪、方块中心距目标不超过 24 mm，且相邻控制步位移小于 2 mm。

## 本地复现

**零安装体验**　打开[交互报告](https://howtrue317.github.io/regrip-lab/index.html)或下载仓库后双击 `docs/index.html`。视频、1,200 张决策画面和实验结果都已嵌入，离线可用。

**在 CPU 上复核**　推荐 Python 3.12。仓库已附带[观测、标签和模型权重](../examples/)，可以直接校验数据、重新推理和运行测试。以下命令适用于 macOS 和 Linux 的常用终端。

```bash
git clone https://github.com/howtrue317/regrip-lab.git
cd regrip-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,video]"
regrip verify
regrip evaluate
regrip forecast
regrip plan
python -m pytest -q -m "not render"
```

**在仿真中重放**　`regrip audit` 复用已记录的图像，在物理引擎中重新执行连续策略。生成新视频需要可用的离屏 OpenGL 环境。

```bash
regrip audit
regrip replay --seed 510005 --video --out runs/diagonal
regrip replay --seed 510129 --compare geometry --video --out runs/saved
regrip replay --seed 410200 --compare geometry --video --out runs/regression
```

每次回放均会输出视频、决策日志 `replay.json` 和完整轨迹 `trajectory.npz`。采集数据、训练模型、导出同步 HDF5 轨迹等步骤见[完整复现指南](REPRODUCE.md)。

## 进一步的实验

<details>
<summary><strong>相机标定</strong> · 相机换了角度，成功率会怎样？</summary>

同一批分布变化场景中，把策略使用的偏航角和俯仰角各扰动 15°，正负方向分别随机选择，成功率从 98.50% 降到 **87.17%**。另取 600 个新场景，同一个控制器沿用默认角度时成功 538 次，用[四点标定板](../src/regrip/board.py)估计角度后成功 **593 次**，使用真实角度也成功 593 次。实验已知相机距离、视场、滚转角和固定参考点，标定板无遮挡，只拟合两个角度。

[标定误差敏感性](../results/sensitivity.csv) · [标定板实验](../results/calibration.csv)

</details>

<details>
<summary><strong>动作条件预测与规划</strong> · 预测越准，动作选得越好吗？</summary>

给定同一张图、夹爪历史和放置目标，分别预测 0.20、0.60、1.20 和 1.44 秒后的状态。下表对六个动作、四个时点和三个训练种子求平均，指标是方块三维位移的欧氏误差。

| 初测分区 | 不提供动作 | 仅区分搬运或重抓 | 提供具体动作 |
|:--|--:|--:|--:|
| 常规 | 18.90 mm | 11.28 mm | **4.35 mm** |
| 分布变化 | 16.48 mm | 10.90 mm | **4.66 mm** |

在变化组 0.60 秒时，粗分类误差为 1.56 mm，优于完整动作模型的 2.07 mm。到 1.44 秒，完整动作模型的平均误差为 8.26 mm，只看移动至少 25 mm 的分支则为 14.65 mm。

离线选动作时，已经抓住就直接搬运，否则比较五个重抓动作在 1.44 秒时的预测抬升量。三个预测头取平均后，在初测变化组放置成功 **546/600（91.00%）**。直接预测动作成败的模型成功 517 次，颜色规则成功 552 次。预测器额外获得放置目标。此实验复用了初测数据，和上方的独立复测分开报告。

[各时点的误差](../results/forecast.json) · [逐场景选择](../results/plan.csv) · [预测实验设计](PROTOCOL.md#forecasting-short-term-state)

</details>

<details>
<summary><strong>训练数据与排序</strong> · 多给模型一些胜负对能解决问题吗？</summary>

[SQLite 数据审计](../src/regrip/curate.py)从 2,400 个训练状态提取 **12,666 对**同场景胜负动作。171 个场景六个动作全部失败，其中 142 个是 Y 偏移。加入配对排序损失后，初测变化组平均成功率从 85.67% 变为 86.44%，但三个训练种子中有两个表现下降，尚无稳定提升的证据。

```bash
regrip curate
regrip rank
regrip export-h5 --count 6 --out runs/episodes.h5
```

[动作覆盖统计](../results/quality.json) · [三次配对重训](../results/ranking.json) · [HDF5 数据格式](REPRODUCE.md#export-time-aligned-training-episodes)

</details>

## 适用范围与开源来源

v0.1 使用单方块桌面仿真。首抓提议来自带噪声的仿真真值，工作台高度已知，场景中只有一个待抓物块，底层动作由脚本执行。结果只适用于本实验的采样和评分规则。尚未验证真机控制、多物体、开放类别识别和语言条件控制。

</details>

项目基于 [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) 的 FetchPickAndPlace 环境扩展，使用 [MuJoCo](https://github.com/google-deepmind/mujoco) 与 [PyTorch](https://github.com/pytorch/pytorch)。[MIT 许可](../LICENSE) · [第三方资产说明](../THIRD_PARTY.md) · [测试用例](../tests/)
