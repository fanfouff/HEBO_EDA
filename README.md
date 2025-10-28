这是一个基于您提供的Python脚本生成的项目自述文件（README），旨在说明这个模拟电路尺寸优化工具的功能和使用流程。

-----

# 模拟电路尺寸自动优化框架

## 1\. 项目简介

本项目是一个用于模拟电路（如运算放大器 OPA）器件尺寸参数的自动化优化框架。

它基于 Python，结合了黑盒优化库 **HEBO** (Bayesian Optimization) 和 **PyAether** (EDA 平台封装接口)，以实现多目标、带约束的电路性能优化。

该框架的核心流程包括：自动提取电路拓扑、识别对称结构（如电流镜）以缩减参数空间、以及运行贝叶斯优化循环来寻找帕累托最优解。

## 2\. 主要功能

  * **电路拓扑提取** (`get_graph.py`): 自动从 EDA 数据库 (PyAether) 中提取电路的实例和引脚连接关系 (G, D, S, B)，并保存为文本文件。
  * **参数空间缩减** (`param_reduce.py`): 自动解析拓扑文件，识别电流镜等对称结构，并将对称器件的参数进行绑定，以有效减少优化变量的数量。
  * **多目标优化** (`HEBO_EDA.py`):
      * 使用 HEBO 库进行高效的贝叶斯优化。
      * 支持**多目标**定义（例如：最大化 `UGB`、最小化 `Area`）。
      * 支持**约束条件**定义（例如：`Phase_Margin >= 50`, `Gain_Margin <= -10`, `DCGain >= 80`, `IOPA <= 3.0`）。
  * **EDA 平台接口** (`optimization.py`):
      * 封装了 `SimulatePlatform` 类，用于与 PyAether 交互。
      * 实现了参数设置、调用仿真器运行、以及自动解析仿真结果（如 UGB, PM, GM 等）的完整流程。
  * **灵活的配置** (`config.py`): 通过配置文件管理所有输入和输出路径。

## 3\. 项目文件结构

```
.
├── HEBO_EDA.py             # 优化的主脚本，负责HEBO优化循环
├── optimization.py         # 封装了SimulatePlatform类，用于调用EDA工具进行仿真和评估
├── get_graph.py            # 步骤一：用于从EDA数据库提取电路拓扑
├── param_reduce.py         # 步骤二：用于分析拓扑，识别电流镜，缩减参数
├── config.py               # 配置文件，定义所有文件和目录路径
├── counter.py              # 计数器工具，用于生成唯一的运行ID
├── case1_extractcdfVal_0.txt # [输入] 基础参数文件模板
└── output/                 # [输出] 存放所有生成的结果
    ├── graphs/
    │   ├── graph_eda.txt     # 拓扑连接关系
    │   └── instances.txt   # 实例列表
    ├── reduced/
    │   ├── reduced_instances.txt # 缩减后的实例列表
    │   └── mirror_pairs.txt    # 识别出的电流镜对
    ├── results/
    │   └── hebo_pareto_results.csv # 最终的帕累托最优解
    └── temp/
        ├── run_counter.txt   # 运行次数计数器
        ├── results_X.csv     # 每次迭代的性能指标
        └── params_X.csv      # 每次迭代的参数
```

## 4\. 使用流程

### 步骤 0：环境准备

1.  确保 `pyAether` 等 EDA 工具的 Python API 环境已正确配置。
2.  安装所需的 Python 依赖库：
    ```bash
    pip install numpy pandas joblib pymoo hebo_optimizer
    ```
3.  确保 `case1_extractcdfVal_0.txt` 文件存在，并包含电路的完整初始参数。
4.  检查 `config.py` 中的 `OUTPUT_DIR["base"]` 路径是否正确指向 `case1_extractcdfVal_0.txt`。

### 步骤 1：提取电路拓扑

运行 `get_graph.py` 脚本。此脚本将连接 EDA 工具，打开指定的设计（在脚本中硬编码为 `lib="2025_EDA_case1", cell="OPA"`），并提取所有实例的连接信息。

```bash
python get_graph.py
```

  * **输出**: `output/graphs/graph_eda.txt` 和 `output/graphs/instances.txt`。

### 步骤 2：缩减参数空间

运行 `param_reduce.py` 脚本。此脚本会读取上一步生成的 `graph_eda.txt`，分析连接关系，自动识别电流镜。

```bash
python param_reduce.py
```

  * **输出**: `output/reduced/reduced_instances.txt` 和 `output/reduced/mirror_pairs.txt`。
  * `HEBO_EDA.py` 会读取这些文件，以确保在优化时对电流镜的参考管和镜像管使用相同的参数值。

### 步骤 3：执行自动优化

运行 `HEBO_EDA.py` 脚本，启动贝叶斯优化流程。

```bash
python HEBO_EDA.py
```

  * 脚本将首先进行 `n_init` 次（默认为1次）随机采样作为热启动。
  * 然后，它将进入 `num_iterations` 次（默认为10次）的贝叶斯优化迭代。
  * 在每次迭代中，HEBO 会建议新的参数点，脚本会：
    1.  调用 `evaluate_single_point` 函数。
    2.  生成临时的参数文件。
    3.  实例化 `SimulatePlatform` 并调用 `evaluate()` 来运行仿真。
    4.  收集仿真结果 (UGB, PM, Area 等)。
    5.  计算目标和约束值，并反馈给 HEBO。
  * 所有中间参数和结果都保存在 `output/temp/` 目录中。

### 步骤 4：查看结果

优化循环完成后，脚本会计算所有满足约束的解的帕累托前沿（Pareto front），并将其保存。

  * **最终结果**: `output/results/hebo_pareto_results.csv`。
  * 此 CSV 文件包含了所有最优解的参数配置及其对应的性能指标（`obj_neg_UGB`, `obj_Area` 等）。

## 5\. 关键配置说明

如需调整优化设置，请修改 `HEBO_EDA.py`：

  * **搜索空间**: `build_design_space` 函数中定义了每个参数（如 `m`, `l`, `fw`）的搜索上界 (`ub`) 和下界 (`lb`)。
  * **目标与约束**: `evaluate_single_point` 函数的末尾定义了优化目标和约束。
      * `obj1 = -ugb` (目标1：最小化负UGB，即最大化UGB)
      * `obj2 = area` (目标2：最小化面积)
      * `c1 = 50.0 - pm` (约束1：`50 - PM <= 0`，即 `PM >= 50`)
      * ... (其他约束)
  * **优化迭代次数**: `main()` 函数中的 `n_init`, `num_iterations`, 和 `suggestions_per_iter` 控制了总的仿真评估次数。