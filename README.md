# 模拟电路自动尺寸优化设计工具 (Analog Circuit Auto-Sizing Tool)

## 1\. 项目简介

本项目是针对 **“2025中国研究生创“芯”大赛·EDA精英挑战赛——赛题六：模拟电路自动尺寸优化设计”** 开发的自动化设计工具。

该工具基于 **PyAether** 全定制设计平台生态，集成了 **HEBO (Heteroscedastic Evolutionary Bayesian Optimisation)** 算法，并结合了深度的电路设计先验知识（Expert Strategy）与神经网络（Neural Networks），旨在解决高性能全差分运算放大器（如折叠式共源共栅、套筒式等）的自动尺寸优化问题。

### 核心优势

  * **混合贪婪策略 (Hybrid Greedy Strategy)**：融合了规则修正、贝叶斯优化与神经网络预测，兼顾全局探索与局部冲刺。
  * **自适应预热 (Adaptive Warm-up)**：摒弃随机初始化，采用基于物理规律的“医疗诊断式”预热，快速修复电路稳定性（PM/GM）并建立高增益种子。
  * **动态两阶段优化**：
      * **攀登阶段 (Climbing)**：当增益不足时，利用电路策略强行突破物理瓶颈。
      * **冲刺阶段 (Sprinting)**：当增益达标后，利用神经网络贪婪搜索极致性能。
  * **鲁棒性设计**：支持全局超时中断、自动端口识别（Auto I/O Detection）、异常值过滤及保底结果保存。

-----

## 2\. 环境依赖

本项目运行于 Linux 环境，依赖以下库及工具：

  * **Python 3.x**
  * **PyAether** (华大九天 Aether 平台内置接口)
  * **HEBO** (已包含在 `HEBO/` 目录下)
  * **Scikit-learn** (用于 MLPRegressor)
  * **Pandas, Numpy**
  * **Joblib** (用于并行计算)

-----

## 3\. 项目结构

```text
.
├── optimization.py          # 针对 Case 1 (如折叠式)/case2 的主优化程序
├── utils.py                 # 通用工具模块 (仿真接口、进程监控、参数读写)
├── HEBO/                    # HEBO 贝叶斯优化库核心代码
├── output/                  # 输出目录 (自动生成)
    ├── graphs/              # 解析后的电路图数据
    ├── reduced/             # 参数缩减后的列表 (去除了镜像管等)
    ├── results_muti/        # 优化过程中的详细结果 csv
    └── temp_muti/           # 临时仿真文件及日志

```

-----

## 4\. 核心算法逻辑

本工具采用 **多策略混合并行优化** 框架，主要流程如下：

### 4.1. 图解析与参数缩减

  * 通过 `GraphData` 类解析网表，自动识别 **输入对 (Input Pair)**、**尾电流 (Tail Current)**、**输出负载 (Output Load)** 和 **补偿网络 (Compensation)**。
  * 通过正则匹配 (`auto_detect_io_nets`) 自动处理不同 Case 的端口命名差异。
  * 剔除电流镜镜像管，显著降低优化维度。

### 4.2. 自适应预热 (Iterative Adaptive Warm-up)

在进入正式优化前，运行多轮预热 Batch，每轮基于当前最佳点进行微调：

  * **策略 1 (UGB Balance)**：同步缩放电流与负载，确保起振。
  * **策略 2 (Aggressive Gain)**：增加 L 以提升增益。
  * **策略 3 (Extreme Gain - Low Current)**：**[核心]** 强制降低尾电流并大幅增加 L，以突破 80dB 增益瓶颈。
  * **策略 4 (Stability - Low gm)**：降低输入跨导，解决 GM/PM 违例。
  * **策略 5 (Boost PM - Large Cap)**：增大补偿电容，修复相位裕度。

### 4.3. 动态混合 BO 循环

主循环根据当前最优解的状态，动态分配采样配额给三种生成器：

1.  **Strategy (经验策略)**：负责物理层面的“治病”（修约束）和“突破”（提增益）。
2.  **BO (HEBO)**：负责在可行域内进行全局平衡和微调。
3.  **NN (神经网络)**：负责在高质量数据基础上进行贪婪预测。

**状态机逻辑**：

  * **Gain \< 50dB** $\rightarrow$ **攀登模式**：重用 Strategy (60%)，压制 NN (0%)，强行寻找高阻抗工作点。
  * **Gain ≥ 50dB** $\rightarrow$ **冲刺模式**：重用 NN (50%)，利用 MLP 模型拟合高增益区域，全速冲刺。

-----

## 5\. 快速开始

### 运行优化

使用提供的 Python 脚本即可启动优化。建议通过 Shell 脚本传入参数。

**针对 Case 1/case2 运行:**

```bash
pythone optimization.py \
  --ae_lib "2025_Competition_lib_name" \
  --ae_cell "OPA_Case1" \
  --ae_view "schematic" \
  --mde_cell "OPA_LoopGain_TB" \
  --mde_view "spectre_state" \
  --param_file "case1_initial.txt" \
  --init_num 40 \
  --iter 200 \
  --process 9 \
  --best_result_file "results/case1_best.txt"
```

### 参数说明

  * `--init_num`: 预热阶段采样的点数（建议 40-70）。
  * `--iter`: BO 主循环的迭代次数（建议 100-200）。
  * `--process`: 并行仿真进程数（**强烈建议设为 3 的倍数**，如 9，以配合混合策略分配）。
  * `--convergence_value`: 收敛目标阈值 [UGB, Area, PM, GM, Gain, IOPA]。

-----

## 6\. 输出结果

优化结束后，工具会在指定路径生成：

1.  **`best_results.txt`**: 包含最优解的详细性能指标（Score, UGB, PM, GM, Gain, IOPA）。
2.  **`best_params.txt`**: 最优解对应的电路参数文件，可直接用于反标回电路图。
3.  **`run_log_xxx.txt`**: 完整的运行日志，包含每一轮的策略选择和仿真结果。

-----

## 7\. 注意事项

  * **全局限时**：代码内置了 2 小时（7200秒）的全局超时保护。超时后会自动停止并保存当前最佳结果。
  * **保底机制**：如果预热结束时未找到正增益点，程序会强制保存一个相对最好的结果，确保流程不中断。
  * **评分标准**：总分 = 性能分 (UGB+Area) + 约束满足分 (每项+10) - 负增益惩罚(未满足-10)。