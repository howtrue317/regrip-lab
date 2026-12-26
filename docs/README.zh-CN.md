<h1 align="center">ReGrip Lab</h1>

<p align="center"><strong>机械臂抓偏了，下一次该往哪里移？</strong><br>
用 MuJoCo 重放同一次试抓，比较固定动作、连续几何纠偏和学习残差。</p>

<p align="center">
  <a href="https://howtrue317.github.io/regrip-lab/"><strong>在线演示与逐场景分析 ↗</strong></a> ·
  <a href="../README.md">English</a> ·
  <a href="PROTOCOL.md">实验设计</a> ·
  <a href="REPRODUCE.md">复现指南</a> ·
  <a href="../results/audit.csv">原始结果</a>
</p>

<p align="center">
  <a href="https://github.com/howtrue317/regrip-lab/actions/workflows/checks.yml"><img src="https://github.com/howtrue317/regrip-lab/actions/workflows/checks.yml/badge.svg?branch=main" alt="GitHub Actions 自动化测试"></a>
</p>

[![相同试抓下的两次重放。左边按固定步长重抓失败，右边同时修正两个方向后成功放置。](media/replay.gif)](https://howtrue317.github.io/regrip-lab/#demo-510005)

**同一次试抓，只能再抓一次。** 左边沿 X 负方向移动 51 mm，方块最后离目标 **305.0 mm**。右边同时修正 X 和 Y，最终误差 **7.7 mm**。这个场景只用连续几何也能成功，误差为 3.3 mm。[播放 510005](https://howtrue317.github.io/regrip-lab/#demo-510005) · [查看六种策略的决策记录](media/replay.json)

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

[筛选全部 1,200 个复测场景](https://howtrue317.github.io/regrip-lab/) · [配对统计](../results/audit.json) · [从 CSV 重绘此图](../scripts/plot_changes.py)

## 一次挽回，一次修正过度

下面两段视频的左边都只用几何，右边加上学习残差。点击画面可以播放对应轨迹，并查看该场景下的相机输入和决策。

| [挽回成功 · 510129 ↗](https://howtrue317.github.io/regrip-lab/#demo-510129) | [修正过度 · 410200 ↗](https://howtrue317.github.io/regrip-lab/#demo-410200) |
|:--|:--|
| [![原本放偏，修正后成功](media/residual-510129.png)](https://howtrue317.github.io/regrip-lab/#demo-510129) | [![原本能放好，修正后失败](media/residual-410200.png)](https://howtrue317.github.io/regrip-lab/#demo-410200) |
| 误差 **27.1 → 3.7 mm** · [决策日志](media/residual-510129.json) | 误差 **2.8 → 26.7 mm** · [决策日志](media/residual-410200.json) |

判定成功需要曾经抬起方块超过 50 mm，最后连续五个控制步保持松爪、方块中心距目标不超过 24 mm，且相邻控制步位移小于 2 mm。

## 本地复现

**零安装体验**　打开[交互报告](https://howtrue317.github.io/regrip-lab/)或下载仓库后双击 `docs/index.html`。视频、1,200 张决策画面和实验结果都已嵌入，离线可用。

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

实验为单方块桌面仿真。首抓提议来自带噪声的仿真真值，工作台高度已知，目标颜色明显，底层动作由脚本执行。结果只适用于本实验的采样和评分规则。尚未验证真机、多物体、开放类别识别和语言条件控制。

项目基于 [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) 的 FetchPickAndPlace 环境扩展，使用 [MuJoCo](https://github.com/google-deepmind/mujoco) 与 [PyTorch](https://github.com/pytorch/pytorch)。[MIT 许可](../LICENSE) · [第三方资产说明](../THIRD_PARTY.md) · [测试用例](../tests/)
