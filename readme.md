# ae\_hebo - 模拟电路贝叶斯优化框架

本项目是一个用于模拟电路（运算放大器 "OPA"）参数优化的自动化工作流程，它结合了 EDA (电子设计自动化) 工具库和 HEBO (贝叶斯优化) 库。

其核心思想是：

1.  从 EDA 工具中提取电路的拓扑结构。
2.  自动识别电路中的对称结构（如电流镜），以减少需要优化的独立参数数量。
3.  使用 HEBO 贝叶斯优化库来搜索最佳的电路参数（如晶体管的 W, L, m 等）。

## 文件结构和说明

```
EDA_XX_demo/
│
├── get_graph.py             # 脚本：从 EDA 工具 (pyAether) 提取电路拓扑。
├── param_reduce.py          # 脚本：分析拓扑，识别电流镜，减少参数空间。
├── test.py                  # 脚本：主要的优化脚本，使用 HEBO 进行参数优化。
│
├── case1_extractcdfVal_0.txt  # 输入：包含所有器件原始参数的基础文件。
│
├── graph_eda.txt            # 输出：由 get_graph.py 生成的电路拓扑连接文件。
├── instances.txt            # 输出：由 get_graph.py 生成的电路中所有实例的列表。
├── mirror_pairs.txt         # 输出：由 param_reduce.py 生成的已识别电流镜对。
├── reduced_instances.txt    # 输出：由 param_reduce.py 生成的缩减后的待优化实例列表。
├── temp_params.txt          # 输出：由 test.py 生成的、由 HEBO 建议的一组参数示例。
│
└── HEBO/                    # (目录) HEBO 库的源代码（如 test.py 中所示）。
```

## 工作流程

本项目的工作流程分为三个主要步骤：

### 1\. 提取电路拓扑

运行 `get_graph.py` 脚本。

  * 该脚本首先会读取 `case1_extractcdfVal_0.txt` 来获取实例名称，并将所有唯一的实例名写入 `instances.txt`。
  * 然后，它使用 `pyAether` 库（一个 EDA 工具的 Python 接口）来打开指定的电路设计（库: `2025_EDA_case1`, 单元: `OPA`）。
  * 最后，它遍历 `instances.txt` 中的每个实例，查询其端口连接（如 Gate, Drain, Source, Body），并将这些连接信息写入 `graph_eda.txt` 文件。

### 2\. 参数空间缩减

运行 `param_reduce.py` 脚本。

  * 该脚本读取 `graph_eda.txt` 文件以解析电路的连接信息。
  * 它通过 `identify_current_mirrors` 函数分析连接，查找具有相同类型、公共栅极 (Gate)、公共源极 (Source) 和公共体 (Body) 的晶体管，将它们识别为电流镜结构。
  * 识别出的电流镜对被写入 `mirror_pairs.txt`。
  * 脚本读取 `instances.txt` 中的完整实例列表，并移除在电流镜对中被识别为“镜像管”的实例，只保留“参考管”。这大大减少了优化问题的维度。
  * 缩减后的实例列表（即独立变量）被写入 `reduced_instances.txt`。

### 3\. 使用 HEBO 进行优化

运行 `test.py` 脚本。

  * 脚本通过 `extract_parameters` 函数读取 `reduced_instances.txt`，并仅从 `case1_extractcdfVal_0.txt` 中提取这些待优化实例的初始参数。
  * `build_design_space` 函数为 HEBO 定义了每个参数的搜索范围（例如，`'m'` 为 1-20 之间的整数，`'l'` 为 0.13-10.0 之间的浮点数）。
  * 脚本初始化 HEBO 优化器（`BO`）。
  * （在完整的流程中，`obj` 函数会接收 HEBO 建议的参数，通过 `write_param_file` 将其写入一个新的参数文件（如 `temp_params.txt`），运行电路仿真，并返回性能指标）。
  * `main` 函数展示了如何从 HEBO 采样、解析参数并生成用于仿真的临时参数文件 `temp_params.txt`。

## 如何运行

1.  **环境准备**：确保已安装所需的 Python 库，包括 `numpy`, `pandas` 以及 `HEBO` 库（项目似乎已将其包含在 `HEBO/` 目录中）和 `pyAether` 库。
2.  **步骤 1**：运行 `get_graph.py` 以生成 `graph_eda.txt` 和 `instances.txt`。
    ```bash
    python get_graph.py
    ```
3.  **步骤 2**：运行 `param_reduce.py` 以生成 `reduced_instances.txt` 和 `mirror_pairs.txt`。
    ```bash
    python param_reduce.py
    ```
4.  **步骤 3**：运行 `test.py` 来启动优化循环（或如当前脚本所示，生成一个测试参数文件）。
    ```bash
    python test.py
    ```

## 依赖

  * `numpy`
  * `pandas`
  * `HEBO` (贝叶斯优化库)
  * `pyAether` (EDA 工具接口库)
