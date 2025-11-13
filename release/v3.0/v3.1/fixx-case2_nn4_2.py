# 实现并行evaluation的HEBO多目标优化主程序，得到极端dc_gain
import pyAether as ae
import multiprocessing
import numpy as np
import pandas as pd
import os
import logging
logger = logging.getLogger()
import sys
import copy
import csv
import time # <<< 确保导入 time
import re # <<< 更改：为 param_convert 导入 re
from pymoo.util.dominator import Dominator # <<< 确保导入 Dominator
from typing import Dict, List, Tuple
import torch
import shutil  # <-- 1. 新增：用于清理临时仿真目录
import argparse # <-- 2. 新增：用于类型提示
import threading # 用于在文件名中添加线程/进程ID
from joblib import Parallel, delayed # <<< 导入并行库
from utils import monitor_processes
import logging
import random
from collections import defaultdict
# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 拼接HEBO库的根目录（假设HEBO文件夹与当前脚本在同一级）
hebo_root = os.path.join(current_dir, 'HEBO')
# 将HEBO根目录添加到Python路径
sys.path.append(hebo_root)
from hebo.design_space import DesignSpace
from hebo.optimizers.bo import BO
from hebo.optimizers.general import GeneralBO
from utils import SimulatePlatform
from utils import read_parameters
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize

class GainBooster:
    """
    利用神经网络拟合当前已有的 (Params -> Gain) 数据，
    并通过优化该网络模型，反推通过能够获得更高 Gain 的参数点。
    """
    def __init__(self):
        # 简单的 MLP: 2个隐藏层, ReLU 激活
        self.model = MLPRegressor(hidden_layer_sizes=(64, 64), activation='relu', 
                                  solver='adam', max_iter=500, random_state=42)
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_fitted = False

    def fit(self, X_df: pd.DataFrame, y_gain: np.ndarray):
        """
        X_df: 参数 DataFrame
        y_gain: 对应的 DC Gain 值 (注意：传入真实的 dB 值，而不是 HEBO 的约束值)
        """
        # 过滤掉无效的 Gain (如 Inf, NaN, 或极其不合理的负值)
        valid_mask = np.isfinite(y_gain) & (y_gain > -100) 
        if np.sum(valid_mask) < 10: # 数据太少时不训练
            return
            
        X_valid = X_df[valid_mask].values
        y_valid = y_gain[valid_mask].reshape(-1, 1)
        
        self.scaler_x.fit(X_valid)
        self.scaler_y.fit(y_valid)
        
        X_scaled = self.scaler_x.transform(X_valid)
        y_scaled = self.scaler_y.transform(y_valid)
        
        self.model.fit(X_scaled, y_scaled.ravel())
        self.is_fitted = True

    def suggest(self, bounds: List[Tuple[float, float]], feature_names: List[str], base_point: np.ndarray) -> pd.DataFrame:
        """
        基于训练好的模型，搜索能最大化 Gain 的点。
        使用 base_point (通常是当前最好的点) 作为搜索起点。
        """
        if not self.is_fitted:
            return None

        # 定义目标函数：最大化 Gain => 最小化 -Predicted_Gain
        def objective(x):
            x_s = self.scaler_x.transform(x.reshape(1, -1))
            pred_scaled = self.model.predict(x_s)
            pred_gain = self.scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))
            return -pred_gain.item() # Minimize negative gain

        # 运行局部优化 (L-BFGS-B)
        res = minimize(objective, base_point, bounds=bounds, method='L-BFGS-B')
        
        # 构建返回的 DataFrame
        params_dict = {name: val for name, val in zip(feature_names, res.x)}
        return pd.DataFrame([params_dict])
logger = logging.getLogger()
# result_index = get_next_run_number() # 获取当前运行的唯一序号
# all_result_y = os.path.join(OUTPUT_DIR["temp"], f"results_{result_index}.csv")
# all_result_x = os.path.join(OUTPUT_DIR["temp"], f"params_{result_index}.csv")
index_csv = 0
 # 基础目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 临时参数文件目录
# 输出目录结构

OUTPUT_MUTI_DIR = {
    "graph": os.path.join(BASE_DIR, "output/graphs"),
    "reduce": os.path.join(BASE_DIR, "output/reduced"),
    "results": os.path.join(BASE_DIR, "output/results_muti"),
    "temp": os.path.join(BASE_DIR, "output/temp_muti"),
    "base": os.path.join(BASE_DIR, "case2_extractcdfVal_0.txt") # eg. ./case2_extractcdfVal_0.txt
}

# ==============================================================================
# === 1. 集成 GraphData 类 (根据前序对话完善) ===
# ==============================================================================

class GraphData:
    """
    修改后的类：
    1. 读取 graph_eda.txt 文件。
    2. 解析网表，构建图 (nodes, edges)。
    3. 创建节点特征 (x)。
    4. 自动识别影响UGB和Gain的关键器件：
        - Input_Pair (UGB, Gain)
        - Tail_Current (UGB)
        - Output_Load_Stack (Gain) <-- 逻辑强化
        - Compensation_Caps (UGB, PM) <-- 新增
    5. 新增 get_optimization_targets() 按要求返回关键器件列表和总数。
    """
    def __init__(self, graph_eda_path: str):
        self.graph_eda_path = graph_eda_path
        
        # 存储解析后的网表信息
        # self.instances: Dict[str, Dict[str, str]] = {}
        # self.nets: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        
        # <<< 更改：使用更健壮的结构
        self.instances: Dict[str, Dict[str, str]] = defaultdict(dict) # 器件 -> {引脚 -> 节点}
        self.nets: Dict[str, List[Tuple[str, str]]] = defaultdict(list) # 节点 -> [(器件, 引脚)]

        # 图数据
        self.node_names: List[str] = []
        self.node_to_index: Dict[str, int] = {}
        self.edge_index: torch.Tensor = None
        self.x: torch.Tensor = None

        # 关键节点
        self.critical_nodes: Dict[str, List[str]] = {} 

        # 定义VOUT和VSS/VDD，用于逻辑判断
        self.output_nets = {'VOUTP', 'VOUTN'}
        self.input_nets = {'VINP', 'VINN'}
        # <<< 更改：定义全局/电源节点，用于识别“内部节点”
        self.global_nets = {'VOUTP', 'VOUTN', 'VINP', 'VINN', 'VDD', 'AVSS', 'vcm', 'vbp', 'vbn'} # 您可以根据需要添加更多

        # 执行解析和构建
        self.load_graph_from_eda()
        self.identify_critical_nodes()

    def load_graph_from_eda(self):
        """
        解析 graph_eda.txt 文件，构建节点、边，并创建 PyTorch 格式的图数据。
        """
        node_set: Set[str] = set()
        edge_list: List[Tuple[str, str]] = []
        current_inst: str = None

        print(f"Parsing netlist from: {self.graph_eda_path}")
        
        try:
            with open(self.graph_eda_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith('Instance:'):
                        current_inst = line.split(':')[1].strip()
                        if current_inst:
                            node_set.add(current_inst)
                            # self.instances[current_inst] = {} # 已由defaultdict处理
                        continue
                    
                    # <<< 更改：使用更健壮的解析
                    if current_inst and ' connect,' in line:
                        # 匹配 "PM0 Gate connect,VINP"
                        match = re.match(r'(\S+)\s+(\w+)\s+connect,(\S+)', line)
                        if match:
                            inst_name, pin_name, net_name = match.groups()
                            
                            # 确保是当前实例 (虽然`graph_eda.txt`格式固定, 这样做更安全)
                            if inst_name == current_inst: 
                                node_set.add(net_name)
                                self.instances[current_inst][pin_name] = net_name
                                self.nets[net_name].append((current_inst, pin_name))
                                edge_list.append((current_inst, net_name))
                        
                        # (处理旧格式以防万一)
                        elif 'connect,' in line: 
                            parts = line.split('connect,')
                            if len(parts) < 2: continue
                            net_name = parts[1].strip()
                            
                            pin_match_text = parts[0].strip() # "PM0 Gate"
                            pin_name = pin_match_text.split()[-1] # "Gate"
                            
                            node_set.add(net_name)
                            self.instances[current_inst][pin_name] = net_name
                            self.nets[net_name].append((current_inst, pin_name))
                            edge_list.append((current_inst, net_name))


            
            self.node_names = sorted(list(node_set))
            self.node_to_index = {name: i for i, name in enumerate(self.node_names)}
            num_nodes = len(self.node_names)
            if num_nodes == 0:
                print("Warning: No nodes found in graph_eda.txt.")
                return

            src_indices = []
            dst_indices = []
            for u_name, v_name in edge_list:
                if u_name in self.node_to_index and v_name in self.node_to_index:
                    u_idx = self.node_to_index[u_name]
                    v_idx = self.node_to_index[v_name]
                    src_indices.extend([u_idx, v_idx])
                    dst_indices.extend([v_idx, u_idx])
            
            self.edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
            self.x = self.create_node_features(num_nodes)
            print(f"Graph loaded: {num_nodes} nodes, {len(edge_list)} edges (x2 for undirected).")

        except FileNotFoundError:
            print(f"Error: graph_eda.txt not found at {self.graph_eda_path}")
        except Exception as e:
            print(f"Error parsing graph file: {e}")

    def create_node_features(self, num_nodes: int) -> torch.Tensor:
        """
        创建节点特征矩阵 (x)。
        """
        features = []
        for node_name in self.node_names:
            if node_name.startswith('PM'):
                feat = [1.0, 0.0, 0.0, 0.0, 0.0]
            elif node_name.startswith('NM'):
                feat = [0.0, 1.0, 0.0, 0.0, 0.0]
            elif node_name.startswith('R'):
                feat = [0.0, 0.0, 1.0, 0.0, 0.0]
            elif node_name.startswith('C'):
                feat = [0.0, 0.0, 0.0, 1.0, 0.0]
            else:
                # 假设是 Net
                feat = [0.0, 0.0, 0.0, 0.0, 1.0]
            features.append(feat)
        return torch.tensor(features, dtype=torch.float)

    def identify_critical_nodes(self):
        """
        根据网表连接关系和电路先验知识，识别影响UGB和Gain的关键节点。
        """
        print("\n--- Identifying Critical Nodes ---")
        
        # 1. 查找输入差分对 (连接到 VINP 和 VINN)
        input_pair_insts = []
        for net_name in self.input_nets: 
            if net_name in self.nets:
                for inst, pin in self.nets[net_name]:
                    if pin == 'Gate':
                        input_pair_insts.append(inst)
        self.critical_nodes['Input_Pair (UGB, Gain)'] = sorted(list(set(input_pair_insts)))
        print(f"  Input Pair (UGB, Gain): {self.critical_nodes['Input_Pair (UGB, Gain)']}")

        # 2. 查找尾电流源 (连接到输入对的源极)
        if input_pair_insts:
            try:
                first_inst = input_pair_insts[0]
                source_net = self.instances.get(first_inst, {}).get('Source')
                if source_net:
                    tail_insts = []
                    for inst, pin in self.nets[source_net]:
                        if inst not in input_pair_insts: 
                            tail_insts.append(inst)
                    self.critical_nodes['Tail_Current (UGB)'] = sorted(list(set(tail_insts)))
                    print(f"  Tail Current (UGB): {self.critical_nodes['Tail_Current (UGB)']}")
            except Exception as e:
                print(f"Could not identify tail current: {e}")

        # 3. <<< 更改：查找完整的输出负载堆栈 (决定Gain)
        output_load_stack = set()
        intermediate_nets = set()

        # 步骤 3a: 找到直接连接到 VOUTP/VOUTN 的器件 (顶层)
        for net_name in self.output_nets: 
             if net_name in self.nets:
                for inst, pin in self.nets[net_name]:
                    # 通常是 Drain, 但可以是任何引脚
                    output_load_stack.add(inst)
                    # 记录其源极节点，用于下一步
                    if pin == 'Drain':
                        source_net = self.instances[inst].get('Source')
                        if source_net and source_net not in self.global_nets:
                            intermediate_nets.add(source_net)

        # 步骤 3b: 查找连接到上述器件源极的下一级 (底层)
        for net_name in intermediate_nets:
            if net_name in self.nets:
                for inst, pin in self.nets[net_name]:
                    # 排除已经找到的顶层器件
                    if inst not in output_load_stack:
                        output_load_stack.add(inst)
                        
        self.critical_nodes['Output_Load_Stack (Gain)'] = sorted(list(output_load_stack))
        print(f"  Output_Load_Stack (Gain): {self.critical_nodes['Output_Load_Stack (Gain)']}")


        # 4. <<< 新增：查找补偿电容 (决定 UGB 和 PM)
        compensation_caps = set()
        # 遍历所有实例 (MOS管或C)
        for inst, pins in self.instances.items():
            if not (inst.startswith('C') or inst.startswith('P') or inst.startswith('N')):
                continue

            connected_nets = set(pins.values())
            
            # 检查是否连接到输出
            if connected_nets.intersection(self.output_nets):
                # 检查是否*同时*连接到内部节点
                internal_nets = connected_nets - self.global_nets
                if internal_nets:
                    # 这是一个补偿电容
                    compensation_caps.add(inst)
        
        # (这种方法可能会误抓 Output_Load_Stack 中的器件,
        #  因为它们也连到 VOUT 和内部节点 S_NM1)
        #  我们从中排除已知的 Output_Load_Stack
        compensation_caps = compensation_caps - output_load_stack
        
        self.critical_nodes['Compensation_Caps (UGB, PM)'] = sorted(list(compensation_caps))
        print(f"  Compensation_Caps (UGB, PM): {self.critical_nodes['Compensation_Caps (UGB, PM)']}")

        print("----------------------------------\n")

    def get_graph_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回GNN训练所需的图数据 (边和特征)。
        """
        return self.edge_index, self.x

    def get_optimization_targets(self) -> Tuple[int, List[str], List[str], List[str], List[str]]:
        """
        按要求返回需要优化的关键器件列表和总数。

        返回:
            Tuple[int, List[str], List[str], List[str], List[str]]: 包含：
            - total_count (int): 需要优化的独立元件总数
            - input_pair (List[str]): 输入对实例列表
            - tail_current (List[str]): 尾电流实例列表
            - output_load_stack (List[str]): 输出级实例列表
            - compensation_caps (List[str]): 补偿电容实例列表
        """
        # 1. 从已识别的字典中提取列表
        input_pair = self.critical_nodes.get('Input_Pair (UGB, Gain)', [])
        tail_current = self.critical_nodes.get('Tail_Current (UGB)', [])
        output_load_stack = self.critical_nodes.get('Output_Load_Stack (Gain)', [])
        compensation_caps = self.critical_nodes.get('Compensation_Caps (UGB, PM)', [])


        # 2. 计算总数 (使用set去重)
        all_instances = set()
        all_instances.update(input_pair)
        all_instances.update(tail_current)
        all_instances.update(output_load_stack)
        all_instances.update(compensation_caps)
        
        total_count = len(all_instances)

        # 3. 按指定格式返回
        return total_count, input_pair, tail_current, output_load_stack, compensation_caps


    
def get_next_run_number():
    # 计数器文件路径
    COUNTER_FILE = os.path.join(OUTPUT_MUTI_DIR["temp"], "run_counter.txt")
    # 临时参数文件保存目录
    TEMP_PARAM_FILE_TEMPLATE = OUTPUT_MUTI_DIR["temp"]
    """获取下一次运行的序号（从1开始），并更新计数器文件"""
    # 确保保存结果的目录存在
    os.makedirs(TEMP_PARAM_FILE_TEMPLATE, exist_ok=True)
    
    # 读取当前计数器（如果文件不存在，从0开始）
    if os.path.exists(COUNTER_FILE):
        with open(COUNTER_FILE, "r") as f:
            try:
                current = int(f.read().strip())
            except ValueError:
                current = 0  # 文件内容异常时重置
    else:
        current = 0
    
    # 下一次序号 = 当前 + 1
    next_num = current + 1
    
    # 更新计数器文件
    with open(COUNTER_FILE, "w") as f:
        f.write(str(next_num))
    return next_num
class CustomFormatter(logging.Formatter):
    """自定义 Formatter，为不同的日志级别添加 ANSI 颜色代码"""

    # ANSI 颜色代码
    grey = "\x1b[38;20m"
    green = "\x1b[32m"
    yellow = "\x1b[33m"
    red = "\x1b[31m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"

    # 日志格式模板
    # 我们使用 %(levelname)-8s 来确保级别名称（如 "INFO", "ERROR"）对齐
    base_format = "%(asctime)s - %(name)s - %(levelname)-8s - %(message)s"

    # 映射：日志级别 -> 带颜色的格式
    FORMATS = {
        logging.DEBUG: bold_red + base_format + reset,
        logging.INFO: green + base_format + reset,
        logging.WARNING: yellow + base_format + reset,
        logging.ERROR: red + base_format + reset,
        logging.CRITICAL: bold_red + base_format + reset
    }

    def format(self, record):
        # 1. 获取此记录级别的格式
        log_fmt = self.FORMATS.get(record.levelno)
        
        # 2. 创建一个临时的 formatter 实例并使用它
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)
def get_graph(args:argparse.Namespace):
    targets = []  # save instance identifiers
    with open(os.path.join(args.param_file), "r") as f:
        for line in f:
            # Read each line and extract the part after the comma
            part = line.strip().split(",")[1].strip('"')
            # Read "NM" prefix and extract "NM10"
            inst_identifier = part.split("_")[0]  # 修复缩进：与上一行保持同一层级（循环内）
            targets.append(inst_identifier)
        # 注意：以下两行原代码可能缩进错误，需放在循环外（去重应在所有行读取完后执行）
        unique_inst_names = list(set(targets))  # 修复缩进：在for循环外（处理所有行后去重）

    with open(os.path.join(OUTPUT_MUTI_DIR["graph"], "instances.txt"), "w") as out_f:
        for item in unique_inst_names:
            out_f.write(f"{item}\n")
    # Open design (ensure library, cell, and view are correct)
    cv = ae.dbOpenCV(lib=args.ae_lib, cell=args.ae_cell, view=args.ae_view)

    # Write topology information to file
    with open(os.path.join(OUTPUT_MUTI_DIR["graph"], "graph_eda.txt"), "w") as graph_f:
        for inst_name in unique_inst_names:
            # Find instance
            inst = ae.dbFindInst(cv, inst_name)
            graph_f.write(f"Instance: {inst_name}\n")
            if inst:
                for p in inst.instTerms:
                    if p.name == "G":
                        graph_f.write(f"{inst_name} Gate connect,{p.net.name}\n")
                    elif p.name == "D":
                        graph_f.write(f"{inst_name} Drain connect,{p.net.name}\n")
                    elif p.name == "S":
                        graph_f.write(f"{inst_name} Source connect,{p.net.name}\n")
                    else:
                        graph_f.write(f"{inst_name} Body connect,{p.net.name}\n")
                        # Get topology information (this is a simple example, actual implementation may vary)
    ae.dbCloseCV(cv)
    print("topogy info have loaded to graph_eda.txt")
    
def parse_graph_file(file_path):
    """解析 graph_eda.txt 文件"""
    device_connections = {}
    current_device = None
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('Instance:'):
                current_device = line.split(':')[1].strip()
                device_connections[current_device] = {}
            elif current_device:
                parts = line.split(',')
                if len(parts) < 2:
                    continue
                conn_info = parts[0].strip()
                node = parts[1].strip()
                if 'Gate connect' in conn_info:
                    device_connections[current_device]['Gate'] = node
                elif 'Source connect' in conn_info:
                    device_connections[current_device]['Source'] = node
                elif 'Drain connect' in conn_info:
                    device_connections[current_device]['Drain'] = node
                elif 'Body connect' in conn_info:
                    device_connections[current_device]['Body'] = node
    return device_connections

def identify_current_mirrors(device_connections):
    """识别简单电流镜结构"""
    current_mirrors = []
    current_mirrors_XX = []
    devices = list(device_connections.keys())

    for i, dev1 in enumerate(devices):
        conn1 = device_connections[dev1]
        if not {'Gate', 'Source', 'Body', 'Drain'}.issubset(conn1.keys()):
            continue
        if not (dev1.startswith('PM') or dev1.startswith('NM')):
            continue
        dev1_type = 'PMOS' if dev1.startswith('PM') else 'NMOS'

        for j in range(i + 1, len(devices)):
            dev2 = devices[j]
            conn2 = device_connections[dev2]
            if not {'Gate', 'Source', 'Body', 'Drain'}.issubset(conn2.keys()):
                continue
            if not (dev2.startswith('PM') or dev2.startswith('NM')):
                continue
            dev2_type = 'PMOS' if dev2.startswith('PM') else 'NMOS'
            if dev1_type != dev2_type:
                continue

            gate_match = conn1['Gate'] == conn2['Gate']
            source_match = conn1['Source'] == conn2['Source']
            body_match = conn1['Body'] == conn2['Body']
            drain_diff = conn1['Drain'] != conn2['Drain']

            if gate_match and source_match and body_match and drain_diff:
                # 默认第一个为参考管，第二个为镜像管（也可按节点进一步判断）
                ref_tube = dev1
                mirror_tube = dev2
                current_mirrors.append((dev1, dev2))
                current_mirrors_XX.append({
                    'current_mirror_pair': (dev1, dev2),
                    'transistor_type': dev1_type,
                    'reference_tube': ref_tube,
                    'mirror_tube': mirror_tube,
                    'common_connections': {
                        'Gate': conn1['Gate'],
                        'Source': conn1['Source'],
                        'Body': conn1['Body']
                    }
                })
    return current_mirrors_XX, current_mirrors

def param_reduce(args):
    # 1️⃣ 读取电路连接信息
    graph_file = os.path.join(OUTPUT_MUTI_DIR["graph"], "graph_eda.txt")
    device_connections = parse_graph_file(graph_file)
    print(f"✅ Parsed {len(device_connections)} devices from graph_eda.txt")

    # 2️⃣ 识别电流镜结构
    current_mirrors_XX, current_mirrors = identify_current_mirrors(device_connections)
    print(f"✅ Found {len(current_mirrors)} current mirror pairs")

    # 3️⃣ 读取原始实例列表
    instance_file = os.path.join(OUTPUT_MUTI_DIR["graph"], "instances.txt")
    with open(instance_file, "r") as f:
        all_instances = [line.strip() for line in f.readlines() if line.strip()]

    # 4️⃣ 提取镜像管名称（要删除）
    mirror_tubes = {cm['mirror_tube'] for cm in current_mirrors_XX}
    ref_tubes = {cm['reference_tube'] for cm in current_mirrors_XX}

    # 实际去除镜像管
    reduced_instances = [inst for inst in all_instances if inst not in mirror_tubes]

    # 5️⃣ 输出减少结果
    reduce_dir = OUTPUT_MUTI_DIR["reduce"]
    os.makedirs(reduce_dir, exist_ok=True)
    reduced_file = os.path.join(reduce_dir, "reduced_instances.txt")
    mirror_file = os.path.join(reduce_dir, "mirror_pairs.txt")

    with open(reduced_file, "w") as f:
        for inst in reduced_instances:
            f.write(f"{inst}\n")

    with open(mirror_file, "w") as f:
        for cm in current_mirrors:
            f.write(f"{cm[0]},{cm[1]}\n")

    print(f"✅ After current mirror reduction: {len(reduced_instances)} devices remain")
    print(f"💾 Reduced instance list saved: {reduced_file}")
    print(f"💾 Current mirror pairs saved: {mirror_file}")
    print(f"📉 Reduction summary: {len(all_instances)} → {len(reduced_instances)} parameters")

def parse_arguments():
    """Parse command-line arguments for the optimization tool"""
    parser = argparse.ArgumentParser(
        description='Circuit Optimization Platform',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--ae_lib', required=True, help='Aether library name')
    parser.add_argument('--ae_cell', required=True, help='Aether cell name')
    parser.add_argument('--ae_view', required=True, help='Aether view name')
    parser.add_argument('--mde_cell', required=True, help='MDE cell name')
    parser.add_argument('--mde_view', required=True, help='MDE view name')
    parser.add_argument('--param_file', help='Parameter file path',default= f"./case2_extractcdfVal_0.txt")
    parser.add_argument('--init_num',help='warm up num(never include init solve)',default=40)
    parser.add_argument('--iter', type=int, help='Number of optimization iterations',default=200)
    parser.add_argument('--init', help='Whether to initialize the optimization process',default=True, action='store_true')
    parser.add_argument('--break_iter',help='break optimization when get satisfied result',default=False, action='store_true')
    parser.add_argument('--convergence_value', help='UGB,AREA,PM,G_DB,GM,I_OPA',default=[-90000000,7000,0,0,0,-1], action='store_true')
    parser.add_argument('--area_base', type=float, help='Base area value for scoring',default=5000.0)
    parser.add_argument('--ugb_base', type=float, help='Base UGB value for scoring',default=60000000.0)
    
    # --- START: 修正部分 ---
    
    # 1. 确保 --output_path 只被定义一次
    parser.add_argument('--output_path', help='Output directory path',default = f"./case2_results")
    
    # 2. (来自上次请求) 取消注释 --output_file 并移除 'required=True'
    parser.add_argument('--output_file', help='Output file name',default = "output.log")

    # --- END: 修正部分 ---

    parser.add_argument('--best_param_file', help='File to save the best parameters found',default=f"{os.path.join(OUTPUT_MUTI_DIR['results'], '2025_EDA_case2_best_params.txt')}")
    parser.add_argument('--best_result_file', help='File to save the best results found',default=f"{os.path.join(OUTPUT_MUTI_DIR['results'], '2025_EDA_case2_best_results.txt')}")

    # Optional parameters
    
    parser.add_argument('--process', type=int, default=9,
                        help='Number of process') 
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose output for debugging')
    parser.add_argument('--copy', action='store_true',
                        help='Only copy lib')
    
    return parser.parse_args()

def write_log_to_csv(log_data:Dict,x_path:str,y_path:str):
    """
    辅助函数，将单个评估日志附加到csv文件中。
    这是进程安全的,因为从主进程调用
    """
    try:
        params = log_data['params'] # eg. {'NM7_l': 0.805, 'NM7_fw': 11.0, ...}
        result_scores_for_file = [
            log_data['UGB'],
            log_data['total_area'],
            log_data['Phase_Margin'],
            log_data['Gain_Margin'],
            log_data['Gain_db'],
            log_data['I_OPA']
        ]
        with open(y_path, "a") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([f"Index_{index}"])
            writer.writerow(['UGB', 'total_area', 'Phase_Margin', 'Gain_Margin', 'Gain_db', 'I_OPA'])
            writer.writerow(result_scores_for_file)
            if log_data['error']:
                writer.writerow([f"Error: {log_data['error_msg']}"])
            writer.writerow([]) # 空行分隔
        
        with open(x_path,"a") as csvfile:
            writer = csv.writer(csvfile) # eg. params_index.csv
            writer.writerow([f"Index_{index}"])
            writer.writerow(params.keys()) # eg. NM7_l, NM7_fw, ...
            writer.writerow(params.values()) # eg. 0.805, 11.0, ...
            writer.writerow([]) # 空行分隔
            if log_data['error']:
                writer.writerow([f"Error: {log_data['error_msg']}"])
        index_csv += 1

    except Exception as e:
        logger.error(f"Error writing log to CSV for Index {log_data.get('index', -1)}: {e}")

def convert_parameters(params_dict):
    """
    convert the parameter dictionary units to micrometers (u) and remove unit symbols.
    Conversion rules: 1n = 0.001u, keep the numeric value as is.
    """
    converted_dict = {}
    for inst, params in params_dict.items():
        converted_params = {}
        for param, value in params.items():
            # process params（l、fw、segW、segL）
            if param in ['l', 'w', 'fw', 'segW', 'segL']:
                # get numeric value and unit
                num_str = ''.join([c for c in value if c.isdigit() or c == '.'])
                unit = ''.join([c for c in value if c.isalpha()])

                # convert to micrometers（u）
                num = float(num_str)
                if unit == 'n':
                    converted_num = num * 0.001  # convert nanometers to micrometers
                else:  # 'u' or no unit
                    converted_num = num

                # keep reasonable decimal places (avoid scientific notation)
                converted_params[param] = round(converted_num, 6)

            # process params without unit (m is integer)
            elif param == 'm':
                converted_params[param] = int(value)
        
        converted_dict[inst] = converted_params
    return converted_dict

# <<< 更改：从 optimization1.py 复制 param_convert 函数
def param_convert(s: str) -> float:
    """
    Convert a string with unit to micrometers (\u03bcm).
    Supported units: 
        'u' or '\u03bcm' for micrometers (default unit)
        'n' or 'nm' for nanometers
        No unit indicates meters
    Supports scientific notation (e.g., '1.5e-3u') and sign prefixes
    
    Parameters:
        s (str): Input string with optional unit
    Returns:
        float: Value converted to micrometers
    Raises:
        ValueError: For unrecognized units or invalid number formats
    """
    # Regular expression pattern to match optional sign, number (with scientific notation), and optional unit
    pattern = r'^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([a-zA-Z]*)\s*$'
    match = re.match(pattern, s)
    
    # Handle cases where input doesn't match expected pattern
    if not match:
        # 尝试处理 'inf' 或 '-inf'
        if 'inf' in s:
            return float(s.strip())
        raise ValueError(f"Unparseable input format: '{s}'")
    
    # Extract number and unit components from matched groups
    number_str, unit = match.groups()
    
    try:
        # Convert number string to float (supports scientific notation)
        value = float(number_str)
    except ValueError:
        raise ValueError(f"Invalid number format: '{number_str}'")
    
    # Normalize unit string: lowercase and replace micro symbol (\u03bc) with 'u'
    unit = unit.lower().replace('\u03bc', 'u').replace('m', '')
    
    # Convert value based on detected unit
    if unit == '' or unit == 'u':  # No unit (meters) or micrometers
        # 假设 'u' 是默认单位，不进行 1e6 转换 (这符合 optimization1.py 的用法)
        return value # if unit == 'u' else value * 1e6
    elif unit == 'n':  # Nanometers
        return value * 0.001
    else:
        # 假设 'u' 是默认单位
        return value
        # raise ValueError(f"Unrecognized unit: '{unit}'. Supported units: 'u' (micrometers), 'n' (nanometers), or no unit (meters)")


def extract_parameters(args: argparse.Namespace) -> dict:
    """
    get parameters from file and return as dictionary.
    return format: {instance_name: {parameter_name: parameter_value}}, for example:
    {
        "NM7": {"l": "805n", "fw": "11u"},
        "NM21": {"m": "2", "l": "600n", "fw": "300n"}
    }
    """
    # 1. read reduced_instances.txt，get instance names to extract parameters
    reduced_instances = []
    with open(os.path.join(OUTPUT_MUTI_DIR["reduce"], "reduced_instances.txt"), "r", encoding="utf-8") as f:
        for line in f:
            inst_name = line.strip()
            if inst_name:  # skip empty lines
                reduced_instances.append(inst_name)

    # 2. parse case2_extractcdfVal_0.txt and store all parameters in a temporary dictionary
    # Temporary dictionary format: {"instance_name_parameter_name": "parameter_value"}, e.g. {"NM7_l": "805n"}
    temp_params = {}
    with open(os.path.join(args.param_file), "r", encoding="utf-8") as f: 
        for line in f:
            line = line.strip()
            if not line:
                continue  # skip empty lines
            # Split CSV formatted line (remove quotes and split by comma)
            parts = [p.strip('"') for p in line.split(',')]
            if len(parts) != 3 or parts[0] != "parameter":
                continue  # skip abnormal format lines
            param_key = parts[1]  # e.g. "NM7_l"
            param_value = parts[2]  # e.g. "805n"
            temp_params[param_key] = param_value

    # 3. organize parameters by instance name into the target dictionary structure
    result_dict = {}
    for inst in reduced_instances:
        # Initialize an empty dictionary for each instance to store parameters
        result_dict[inst] = {}
        # Iterate over possible parameter names (m, l, fw, segW, segL)
        for param in ["m", "w" , "l", "fw", "segW", "segL"]:
            param_key = f"{inst}_{param}"  # merge parameter key, e.g. "PM1_m"
            if param_key in temp_params:
                # Add the parameter to the instance's dictionary
                result_dict[inst][param] = temp_params[param_key]
    # 4. convert units to micrometers (u) and remove unit symbols
    result_dict = convert_parameters(result_dict)
    
    return result_dict

def build_design_space(initial_params_dict: dict) -> DesignSpace:
    """
    根据初始参数字典和赛题PDF中的范围，构建HEBO的DesignSpace。
    
    """
    params_list = []
    for inst, params in initial_params_dict.items():
        for param, value in params.items():
            key = f"{inst}_{param}"
            # 晶体管
            if inst.startswith(('P', 'N')):
                if param == 'm': # Multiplier(m)
                    # 范围: 1, 2, ..., 50 (整数) 
                    params_list.append({'name': key, 'type': 'int', 'lb': 1, 'ub': 20})
                elif param == 'l': # 晶体管 长度
                    # 范围: 0.13um - 20um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 0.13, 'ub': 20.0})
                elif param == 'fw': # 晶体管 宽度
                    # 范围: 0.15um - 50um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 0.15, 'ub': 30.0}) 
            # R
            elif inst.startswith('R'):
                if param == 'segW': # 电阻/电容 宽度
                    # 范围: 0.42um - 10um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 0.42, 'ub': 10.0})
                elif param == 'segL': # 电阻/电容 长度
                    # 范围: 5um - 100um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 5.0, 'ub': 20.0})
                elif param == 'Segments': # <<< 更改：这里应该是 'segments'
                    # 范围: 1 - 100 (整数) 
                    params_list.append({'name': key, 'type': 'int', 'lb': 1, 'ub': 20})
            # C
            elif inst.startswith('C'):
                if param == 'fw': # 晶体管 宽度
                # 范围: 4um - 30um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 4.0, 'ub': 30.0})
                elif param == 'l': # 电阻/电容 长度
                    # 范围: 4um - 30um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 4.0, 'ub': 30.0})
                elif param == 'm': # 电阻/电容 长度
                    # 范围: 1 - 100 (整数) 
                    params_list.append({'name': key, 'type': 'int', 'lb': 1, 'ub': 20})
            else:
                logger.warning(f"unknown parameter '{param}' (from {key}) will be skipped.")

    logger.info(f"succeeded build search space, a total of {len(params_list)} optimization variables.")
    return DesignSpace().parse(params_list) # eg. [{'name': 'NM7_m', 'type': 'int', 'lb': 1, 'ub': 50}, ...]



def parse_hebo_params(param_df: pd.DataFrame) -> Dict[str, str]:
    """
    解析HEBO生成的DataFrame参数，转换为赛题要求的“器件_参数=值+单位”格式
    输入：param_df - HEBO输出的参数DataFrame（列名如M1_W、M1_L、R1_seg）
    输出：param_dict - 赛题参数字典（键：器件_参数，值：带单位的字符串，如"M1_W=3.2u"）
    """
    param_dict = {}
    for col in param_df.columns:
        # 拆分列名：如"M1_W"→器件名"M1"、参数名"W"
        if "_" not in col:
            logging.warning(f"valid param name：{col}，skip")
            continue
        inst_name, param_type = col.split("_", 1)
        param_value = param_df[col].iloc[0]  # 取单一样本值
        
        # 按赛题规则添加单位（第八章器件参数范围）
        if param_type in ["w", "l", "fw", "segW", "segL"]:
            # 晶体管/电阻/电容的尺寸参数，单位为"u"（微米）,保持case2的写法
            param_dict[f"{inst_name}_{param_type}"] = f"{round(param_value, 6)}u"
        elif param_type == "m":
            # 晶体管Multiplier，整数，无单位
            param_dict[f"{inst_name}_{param_type}"] = str(int(round(param_value)))
        elif param_type == "seg": # <<< 更改：匹配 'segments'
            # 电阻Segment，整数，无单位
            param_dict[f"{inst_name}_{param_type}"] = str(int(round(param_value)))
        elif param_type == "segments": # <<< 更改：匹配 'segments'
            # 电阻Segment，整数，无单位
            param_dict[f"{inst_name}_{param_type}"] = str(int(round(param_value)))
        else:
            logging.warning(f"unkonwn param type：{param_type}，skip")
    return param_dict

def write_param_file(param_dict: Dict[str, str], output_path: str,args: argparse.Namespace) -> None:
    """
    基于赛题初始参数模板，写入HEBO优化后的参数，生成临时参数文件
    输入：param_dict - 解析后的赛题参数，output_path - 临时参数文件路径
    """
    # 读取初始参数文件模板（保留非优化参数，仅替换优化变量）
    with open(args.param_file, "r", encoding="utf-8") as f:
        base_lines = f.readlines()

    # 替换优化变量的值，保留其他参数（如固定偏置）
    # 为避免在模板中相同参数被多次写入（例如多角落/多条目模板），
    # 在替换时记录已写入的参数键，跳过重复写入。
    seen_params = set()

    # 读取镜像对参数列表,将reference参数映射到mirror参数
    with open(os.path.join(OUTPUT_MUTI_DIR["reduce"], "mirror_pairs.txt"), "r") as mf:
        mirror_lines = mf.readlines()
    mirror_params = {}
    for ml in mirror_lines:
        parts = ml.strip().split(",")
        if len(parts) == 2:
            for key in ["m", "l", "w", "fw"]: # <<< 更改：注意，'segments' 不在镜像中
                parts_ref = f"{parts[0]}_{key}"
                parts_mir = f"{parts[1]}_{key}"
                mirror_params[parts_mir] = parts_ref# TODO: map mirror param to reference param

    # 更新param_dict以包含镜像参数的值
    for mirror_key, ref_key in mirror_params.items():
        if ref_key in param_dict:
            param_dict[mirror_key] = param_dict[ref_key]
            # print(f"mir param {mirror_key} use ref param {ref_key}'s value")

    with open(output_path, "w", encoding="utf-8") as f:
        for line in base_lines:
            raw_line = line.rstrip("\n")
            stripped = raw_line.strip()
            if not stripped or len(stripped.split(",")) != 3:
                f.write(raw_line + "\n")
                continue
            param_type, param_key, _ = [p.strip() for p in stripped.split(",", 2)]
            param_key = param_key.strip('"')  # "NM17_m"
            param_type = param_type.strip('"')  # "parameter"
            # 仅替换“parameter”类型且在优化变量中的参数
            if param_type == "parameter" and param_key in param_dict:
                if param_key in seen_params:
                    # 已经替换/写入过该参数，跳过重复行（保留第一个替换值）
                    continue
                
                # <<< 更改：确保 segments 也被正确写入
                # 构造新的参数行，替换值
                new_line = f'{param_type},{param_key},{param_dict[param_key]}\n'
                f.write(new_line)
                seen_params.add(param_key)
            else:
                f.write(raw_line + "\n")
    print(f"Generated temporary parameter file: {output_path}")
    logging.info(f"temp file generate：{output_path}")


# --- Objective Function ---

# <<< 更改：删除旧的 calculate_area 函数
# def calculate_area(param_series: pd.Series) -> float:
#    ... (函数已删除) ...

# --- 1. 签名修改：移除 x_path, y_path, lock ---
def evaluate_single_point(task_id, param_dataframe: pd.DataFrame, args: argparse.Namespace, status_queue):
    """
    一个辅助函数，用于评估 HEBO 建议的 *单个* 参数点。
    (已修改：返回 (hebo_results, log_dict) 以实现并行安全)
    (<<< 更改：现在此函数不再写入主日志文件)
    """
    """评估单个参数点，返回结果和对应的参数信息"""
    print(f"Child process {task_id} started: [PID={multiprocessing.current_process().pid}]")
    
    # 生成全局唯一的评估索引
    global_index = int(time.time() * 1000) + task_id  # 时间戳 + task_id 确保唯一
    
    # <<< 更改：为所有路径（包括失败）统一定义变量
    original_params = {}
    hebo_penalties = [1, 1e10, 1e3, 1e3, 1e3, 1e3]
    
    # <<< 更改：为 area 变量在 try 块的开头定义
    area = 1e10 # 默认为惩罚值

    if param_dataframe is None or param_dataframe.empty:
        logger.error(f"Empty parameter DataFrame received (task_id={task_id}). Returning penalties.")
        
        # --- 2. 删除：空参数时的保存逻辑 ---
        # (删除 L841-L848)
        
        # 返回时包含全局索引和参数信息
        try:
            status_queue.put((task_id, "ERROR", hebo_penalties, global_index, original_params))
        except Exception:
            pass
        return # <<< 更改：退出函数，而不是返回

    index = param_dataframe.index[0]
    params_dict = param_dataframe.iloc[0].to_dict()
    
    # 保存原始参数值（用于后续匹配）
    original_params = params_dict.copy() # <<< 更改：覆盖在此处
    # 使每一个task打开对应的SimulatePlatform实例
    # copy_args = copy.deepcopy(args)+task_id 
    index = param_dataframe.index[0] # eg.
    params_dict = param_dataframe.iloc[0].to_dict()
    rounded_values = {}
    for key, value in params_dict.items():
        if isinstance(value, float):
            param_type = key.split('_')[-1]
            if param_type in ['l', 'w', 'fw', 'segW', 'segL']:
                rounded_values[key] = round(value, 2)
            elif param_type in ['m', 'seg', 'segments']: # <<< 更改：添加 segments
                rounded_values[key] = round(value) 
            else:
                rounded_values[key] = value 
        else:
            rounded_values[key] = value
    
    param_series = pd.Series(rounded_values) # eg. 
    #params_dict = param_series.to_dict() # 为日志准备字典
    # --- 四舍五入结束 ---

    current_pid = os.getpid()
    current_tid = threading.get_ident()
    temp_param_file = None 
    local_output_path = os.path.join(OUTPUT_MUTI_DIR["temp"], f"sim_output_pid{current_pid}_tid{current_tid}_idx{index}")
    
    # <<< 更改：确保 cv_area 在 try/finally 中正确管理
    cv_area = None

    try:
        ae.emyInitAether('-adv')
        logger.info(f"Evaluating (Index {index}, PID {current_pid})")
        local_output_filename = "output.log"
    # 6. (修改) SimulatePlatform 使用 args 的值
        sim_platform_local = SimulatePlatform(
            ae_lib=args.ae_lib,
            ae_cell=args.ae_cell,
            ae_view=args.ae_view,
            mde_cell=args.mde_cell,
            mde_view=args.mde_view,
            output_path=local_output_path,      # <-- 关键修复：使用唯一的路径
            output_file=local_output_filename)
        # --- 本地实例创建完毕 ---

        # <<< 更改：删除旧的面积计算
        # 1. 计算面积
        # area = calculate_area(param_series)
        # if not np.isfinite(area):
        #     logger.warning(f"Area calculation failed (Index {index}). Setting penalty.")
        #     area = 1e10

        # 2. 准备参数文件
        param_dict_for_file = parse_hebo_params(param_series.to_frame().T)

        # 3. 写入唯一的临时参数文件
        temp_param_file = os.path.join(OUTPUT_MUTI_DIR["temp"], f"temp_params_pid{current_pid}_tid{current_tid}_index{index}.txt")
        write_param_file(param_dict_for_file, temp_param_file,args)

        if not os.path.exists(temp_param_file):
            logger.error(f"Failed to create temp file: {temp_param_file}")
            raise IOError("Temp file creation failed")

        # 4. 读取参数文件到仿真平台
        # `param_dict_for_file` 是 parse_hebo_params 的输出（字符串形式的值），
        # 而 `SimulatePlatform.only_set_params` 期望的是从 read_parameters() 返回的
        # Parameter 对象字典（具有 format_value 方法）。因此先用临时参数文件
        # 调用 read_parameters 以得到正确的数据结构，然后再调用 only_set_params。
        try:
            parameters_for_sim = read_parameters(temp_param_file, dummy_devices=[])
            sim_platform_local.only_set_params(parameters_for_sim)
        except Exception as e:
            logger.error(f"Failed to load parameters for simulation from {temp_param_file}: {e}")
            raise

        # <<< 更改：在此处插入新的面积计算逻辑 (来自 optimization1.py)
        area = 0.0
        try:
            # 必须重新打开 (因为 only_set_params 内部关闭了它)
            cv_area = ae.dbOpenCV(lib=args.ae_lib, cell=args.ae_cell, view=args.ae_view)
            if not cv_area:
                raise RuntimeError(f'dbOpenCV for area calc failed')
            
            insts = cv_area.instances
            for inst in insts:
                if (inst.name[0] == "R"  or  inst.name[0] == 'r'):
                    # segW * segL * segments * 2.0
                    segW = str(ae.aeEmyInstGetParameter('segW', inst))
                    segL = str(ae.aeEmyInstGetParameter('segL', inst))
                    
                    # 尝试获取 segments，如果失败则默认为 1.0
                    try:
                        segments = str(ae.aeEmyInstGetParameter('segments', inst))
                        if segments is None or segments == "" or segments == "0": # "0" 也是无效的
                            segments = "1.0"
                    except Exception:
                        segments = "1.0" # 假设R默认为1个segment

                    r_area = param_convert(segW) * param_convert(segL) * float(segments) * 2.0
                    area += r_area

                elif (inst.name[0] == "C"  or  inst.name[0] == 'c'):
                    # fw * l* m * 1.0
                    fw = str(ae.aeEmyInstGetParameter('fw', inst))
                    l = str(ae.aeEmyInstGetParameter('l', inst))
                    m = str(ae.aeEmyInstGetParameter('m', inst))
                    c_area = param_convert(fw) * param_convert(l) * float(m)
                    area += c_area

                elif (str(inst.name).startswith("PM")  or  str(inst.name).startswith("NM")):
                    # fw * l * m * 1.5
                    fw = str(ae.aeEmyInstGetParameter('fw', inst))
                    l = str(ae.aeEmyInstGetParameter('l', inst))
                    m = str(ae.aeEmyInstGetParameter('m', inst))
                    m_area = param_convert(fw) * param_convert(l) * float(m) * 1.5
                    area += m_area
            
            ae.dbCloseCV(cv_area)
            cv_area = None # 标记为已关闭
            logger.info(f"Area calculated (Index {index}) using optimization1 logic: {area:.2f}")

        except Exception as e:
            logger.error(f"Area calculation failed (Index {index}): {e}. Setting penalty.")
            if cv_area:
                ae.dbCloseCV(cv_area) # 确保关闭
                cv_area = None
            area = 1e10
        
        if not np.isfinite(area):
            logger.warning(f"Area calculation resulted in non-finite value (Index {index}). Setting penalty.")
            area = 1e10
        # <<< 更改结束：面积计算
        logger.debug(f"Parameters for simulation (Index {index}): {param_series}")

        # 5. 运行仿真
        scores = sim_platform_local.evaluate()

        if scores is None:
            logger.warning(f"Simulation failed (Index {index}). Returning penalties.")
            raise ValueError("Simulation returned None")

        # 6. 提取结果
        ugb = scores.get('UGB', 0.0)
        pm = scores.get('Phase_Margin', 0.0)
        gm = scores.get('Gain_Margin', 0.0)
        dc_gain = scores.get('Gain_db', 0.0)
        i_opa = scores.get('I_OPA', 0.0)

        logger.info(f"Scores (Index {index}): UGB={ugb:.2e}, total_area={area:.2f}, PM={pm:.2f}, GM={gm:.2f}, DCGain={dc_gain:.2f}, IOPA={i_opa:.3f}")

        # --- (删除) CSV 写入代码 (已移至 write_log_to_csv) ---

        if not all(np.isfinite([ugb, pm, gm, dc_gain, i_opa])):
            logger.warning(f"Non-finite score(s) detected (Index {index}). Overriding with penalties.")
            # raise ValueError("Non-finite simulation score") # <<< 1. 注释或删除这一行
            
            # <<< 2. 新增：设置极差的惩罚值
            ugb = -1e10     # (使得 -ugb 目标值变得极大)
            area = 1e10     # (使得 area 目标值变得极大)
            pm = pm       # (使得 50.0 - pm 约束值变得极大)
            gm = gm        # (使得 gm + 10.0 约束值变得极大)
            dc_gain = dc_gain  # (使得 80.0 - dc_gain 约束值变得极大)
            i_opa = i_opa     # (使得 i_opa - 3.0 约束值变得极大)

        # --- (删除) CSV 写入代码 (已移至 write_log_to_csv) ---
        
        # 7. 计算 HEBO 目标和约束
        obj1 = -ugb 
        obj2 = area # <<< 更改：使用新计算的面积
        c1 = 50.0 - pm
        c2 = gm + 10.0
        c3 = 80.0 - dc_gain
        c4 = i_opa - 3.0
        hebo_results = [obj1, obj2, c1, c2, c3, c4]

        # --- 3. 删除：成功时的保存逻辑 ---
        # (删除 L889-L900)

        # 关键修改：返回全局索引和原始参数
        status_queue.put((task_id, "ALIVE", hebo_results, global_index, original_params))
        
    except Exception as e:
        logger.error(f"Evaluation failed for task {task_id}: {e}")
        # hebo_penalties 已经在函数顶部定义
        
        # --- 4. 删除：失败时的保存逻辑 ---
        # (删除 L914-L925)

        status_queue.put((task_id, "ERROR", hebo_penalties, global_index, original_params))
    

    
    finally:
        # <<< 更改：确保 cv_area 被关闭
        if cv_area:
            try:
                ae.dbCloseCV(cv_area)
            except Exception as e:
                logger.warning(f"Failed to close cv_area in finally block: {e}")

        # 8. 清理临时文件
        if temp_param_file and os.path.exists(temp_param_file):
            try:
                os.remove(temp_param_file)
            except OSError as e:
                logger.warning(f"Could not remove temp file {temp_param_file}: {e}")
        # 9. (关键修复) 清理唯一的仿真输出目录
        if os.path.exists(local_output_path): 
            try:
                shutil.rmtree(local_output_path) 
            except OSError as e:
                logger.warning(f"Could not remove temp simulation directory {local_output_path}: {e}")

# --- 5. 签名修改：移除 all_result_x_path, all_result_y_path, file_lock ---
def evaluate_multiple_points(param_df: pd.DataFrame, origin_args: argparse.Namespace) -> Tuple[np.ndarray, List[Dict]]:
    """
    Evaluate multiple parameter points in parallel using joblib.
    Input: param_df - DataFrame of HEBO suggested parameters
    Output: results_array - numpy array of shape (num_suggestions, num_objectives + num_constraints)
            log_dicts - list of log dictionaries for each evaluation
    Note: Parameter rounding is handled inside evaluate_single_point.
    """
     
    status_queue = multiprocessing.Queue()
    processes = []
    
    # 存储每个任务的参数信息
    task_params_map = {}
    
    for i in range(param_df.shape[0]):
        if i >= param_df.shape[0]:
            continue
            
        copy_args = copy.deepcopy(origin_args)
        copy_args.ae_lib = copy_args.ae_lib + f"_task{i}"
        param = param_df.iloc[i:i+1].copy()
        
        # 保存任务参数映射
        task_params_map[i] = param.iloc[0].to_dict()
        
        # --- 6. 修改：更新 evaluate_single_point 的调用参数 ---
        p = multiprocessing.Process(
            target=evaluate_single_point,
            # <<< 更改：移除额外的参数（路径和锁）
            args=(i, param, copy_args, status_queue),
            name=f"Worker-{i}"
        )
        processes.append(p)
        p.start()
        print(f"Started task {i}")

    success = monitor_processes(processes, status_queue)
    
    # 收集结果
    results_dict = {}
    params_dict = {}  # 新增：存储每个任务的参数
    collected_count = 0
    num_tasks_started = param_df.shape[0]
    
    while collected_count < num_tasks_started:
        try:
            # 修改：接收额外的参数信息
            item = status_queue.get(timeout=10.0)
            
            if len(item) != 5:  # 修改：现在有5个元素
                logger.warning(f"Invalid queue item format: {item}")
                continue
                
            task_id, status, hebo_results, global_index, task_params = item
            
            if task_id not in results_dict:
                results_dict[task_id] = hebo_results
                params_dict[task_id] = task_params  # 保存参数
                collected_count += 1
                logger.info(f"Received result from Task {task_id}. Collected {collected_count}/{num_tasks_started}")
            else:
                logger.warning(f"Duplicate result for Task {task_id}")

        except Exception as e:
            logger.error(f"Failed to process queue item: {e}")
            break

    # 按任务ID顺序重建结果和参数
    ordered_results = []
    ordered_params = []
    
    for i in range(num_tasks_started):
        if i in results_dict:
            ordered_results.append(results_dict[i])
            ordered_params.append(params_dict[i])
        else:
            # 惩罚值
            penalty = [1e10, 1e10, 1e3, 1e3, 1e3, 1e3]
            ordered_results.append(penalty)
            # 使用原始参数或空字典
            ordered_params.append(task_params_map.get(i, {}))
    
    # 关键修改：同时返回结果和对应的参数
    return np.array(ordered_results), ordered_params
    # --- 修正结束 ---

    # --- 以下是需要被替换的旧代码 ---
    # results = []
    # while not status_queue.empty():
    #     item = status_queue.get()  # 一次读取完整元组
    #     if len(item) != 3:
    #         logger.warning(f"Invalid queue item format: {item}")
    #         continue
    #     task_id, status, result_str = item
    #     # 解析结果字符串（假设 result_str 是可序列化的）
    #     try:
    #         result = eval(result_str)  # 或使用 json 解析更安全
    #         results.append(result)
    #     except Exception as e:
    #         logger.error(f"Failed to parse result: {result_str}, error: {e}")
    # return np.array(results)
    # --- 旧代码结束 ---
def filter_abnormal_values(x_df: pd.DataFrame, y_array: np.ndarray, threshold: float = 1e9) -> Tuple[pd.DataFrame, np.ndarray]:
    """过滤超阈值的异常值（替代原inf过滤）"""
    # 针对目标和约束列，判断是否超过阈值（惩罚值特征）
    abnormal_mask = (y_array > threshold).any(axis=1)
    # 保留正常数据（非异常）
    valid_x = x_df[~abnormal_mask].copy()
    valid_y = y_array[~abnormal_mask]
    return valid_x, valid_y
def dict_to_panda(param_dicts: List[Dict]) -> pd.DataFrame:
    """
    Convert a list of parameter dictionaries to a pandas DataFrame.
    Input: param_dicts - List of parameter dictionaries
    Output: param_df - DataFrame with parameters as columns
    """
    param_df = pd.DataFrame(param_dicts) # eg. param:dicts: [{"NM7_m": 10, "NM7_l": 0.8, "NM7_fw": 2.5}, ...] 
    return param_df # eg. columns: ["NM7_m", "NM7_l", "NM7_fw"], rows: samples
def save_evaluation_batch(param_df: pd.DataFrame, results_array: np.ndarray, corresponding_params: List[Dict], args: argparse.Namespace):
    """批量保存参数和结果的对应关系"""
    global index_csv
    
    try:
        # 使用全局时间戳作为批次ID
        batch_id = int(time.time())
        
        for i, (params_dict, result_row) in enumerate(zip(corresponding_params, results_array)):
            # 为每个评估创建唯一ID
            eval_id = f"Batch{batch_id}_Task{i}"
            
            # 保存参数
            param_file = os.path.join(OUTPUT_MUTI_DIR["results"], f"params_{eval_id}.csv")
            with open(param_file, "w", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Parameter", "Value"])
                for key, value in params_dict.items():
                    writer.writerow([key, value])
            
            # 保存结果
            result_file = os.path.join(OUTPUT_MUTI_DIR["results"], f"results_{eval_id}.csv")
            with open(result_file, "w", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["UGB", "Area", "PM", "GM", "DCGain", "IOPA"])
                writer.writerow(result_row)
            
            logger.debug(f"Saved evaluation {eval_id}")
            
    except Exception as e:
        logger.error(f"Error saving evaluation batch: {e}")

# <<< 更改：添加 x_path, y_path, 和 lock 参数
def obj(param_df: pd.DataFrame, args: argparse.Namespace, x_path: str, y_path: str, lock: multiprocessing.Lock) -> Tuple[np.ndarray, List[Dict]]:
    """
    Objective function for HEBO optimization.
    Input: param_df - DataFrame of HEBO suggested parameters
    Output: results_array - numpy array of shape (num_suggestions, num_objectives + num_constraints)
            log_dicts - list of log dictionaries for each evaluation
    """
    
    num_suggestions = param_df.shape[0]
    
    # --- 7. 修改：更新 evaluate_multiple_points 的调用 ---
    # <<< 更改：移除传递给 evaluate_multiple_points 的额外参数（路径和锁）
    results_array, corresponding_params = evaluate_multiple_points(param_df, args)
    
    # 立即保存参数和结果的对应关系
    # <<< 更改：保存逻辑已移至此处，在主进程中批量保存
    try:
        # L1017 的 ordered_params (即 corresponding_params) 是 List[Dict]
        # L1146 的 save_param 期望 pd.DataFrame
        # 我们需要一个辅助函数来转换，或者在这里转换。
        # L1047 已经有一个 dict_to_panda 函数。
        
        # 转换 List[Dict] -> pd.DataFrame
        params_df_to_save = dict_to_panda(corresponding_params)
        logger.debug(f"save param{params_df_to_save.shape} to {x_path}.")
        with lock:
            logger.debug(f"Acquiring lock to save batch results...")
            # L1016 的 np.array(ordered_results) (即 results_array)
            save_results(results_array, y_path)
            # L1017 的 ordered_params (转换为 df)
            save_param(params_df_to_save, x_path)
            logger.debug(f"Batch results saved and lock released.")
            
    except Exception as e:
        logger.error(f"Failed to save batch results in obj function: {e}")
    
    # <<< 更改：(删除) save_evaluation_batch(...)
    
    return results_array, corresponding_params
# write result(shape (suggestions_per_iter, 6),type: np.ndarray) to all_result_y.csv
def save_results(results: np.ndarray, file_path: str, index_name: str = "index") -> None:
    """
    Save the results array to a txt file.eg. all_result_y.txt
    Input: results - numpy array of shape (num_suggestions, 6)
           file_path - path to the output txt file
    6 columns: ["UGB","Area","PM","GM","DCGain","IOPA"]
    """
    df = pd.DataFrame(results,columns=["UGB","Area","PM","GM","DCGain","IOPA"]) # Convert to DataFrame,eg.
    logger.debug(f"save results{df} to {file_path}.")
    # 写入all_result_y.txt
    with open(file_path, "a", encoding="utf-8") as f:
        df.to_csv(f, header=f.tell()==0, index=False) # eg. if file is empty, write header, else append without header
        f.write("\n") 
def save_param(params: pd.DataFrame, file_path: str) -> None:
    """
    Save parameter DataFrame to CSV, preserving the original DataFrame index as a column.
    Appends to file if it exists; writes header only when file is empty.
    """
    if params is None or params.shape[0] == 0:
        return

    df = params.copy()

    # Append to CSV file; write header only if file is empty
    with open(file_path, "a", encoding="utf-8") as f:
        df.to_csv(f, header=(f.tell() == 0), index=False)
        f.write("\n")

# <<< 新增：辅助函数，用于计算评分
def _calculate_total_score(ugb: np.ndarray, area: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """根据 UGB 和 Area 计算总分（值越大越好）"""
    # 确保 ugb 和 area 是 ndarray
    ugb = np.atleast_1d(ugb)
    area = np.atleast_1d(area)

    # PDF 评分公式:
    # ugb_score = min((scores['UGB'] / args.ugb_base * 15.0), 15.0)
    # area_score = min((args.area_base / scores['Total_Area'] * 25.0), 25.0)
    ugb_scores = np.minimum((ugb / args.ugb_base * 15.0), 15.0)
    area_scores = np.minimum((args.area_base / area * 25.0), 25.0)
    
    # 处理 area 为 0 或无效值的情况，防止除零
    area_scores[area <= 0] = 0.0
    
    total_scores = ugb_scores + area_scores
    return total_scores


# <<< 更改：完全重写此函数以实现“冠军挑战”逻辑
def load_and_save_best_results(
    current_x_df: pd.DataFrame, 
    current_y_array: np.ndarray, 
    args: argparse.Namespace
) -> None:
    """
    (新逻辑)
    从 best_result_file 读取当前的最佳分数。
    然后，在 current_y_array (当前批次) 中找到最佳的可行点。
    如果当前批次的最佳点 > 文件的最佳点，则覆盖文件。
    
    输入:
    current_x_df (pd.DataFrame): 当前批次的参数 (shape [n, num_vars])
    current_y_array (np.ndarray): 当前批次的HEBO结果 (shape [n, 6])
                                  [obj1, obj2, c1, c2, c3, c4]
                                  [-UGB, Area, 50-PM, GM+10, 80-DCGain, IOPA-3.0]
    args (Namespace): 命令行参数
    """
    
    # 1. 读取当前存储的最佳分数
    current_best_score = -np.inf
    current_best_ugb = -np.inf
    current_best_area = np.inf
    
    if os.path.exists(args.best_result_file):
        try:
            results_dict = {}
            with open(args.best_result_file, "r", encoding="utf-8") as f:
                for line in f:
                    if ":" in line:
                        key, value = line.split(":", 1)
                        results_dict[key.strip()] = float(value.strip())
            
            ugb = results_dict.get("UGB", 0.0)
            area = results_dict.get("Area", 1e10) # 默认为一个很差的面积
            
            if ugb > 0 and area < 1e9: # 确保是有效值
                current_best_score = _calculate_total_score(ugb, area, args)[0]
                current_best_ugb = ugb
                current_best_area = area
                logger.debug(f"Loaded current best score: {current_best_score:.2f} (UGB: {ugb:.2e}, Area: {area:.2f})")
                
        except Exception as e:
            logger.warning(f"Could not read existing best_result_file ({args.best_result_file}): {e}. Starting fresh.")
    else:
        logger.info(f"No existing best_result_file found. Will save the first feasible point.")

    # 2. 在当前批次(current_y_array)中找到所有可行点
    #    可行性判断: PM>=50 (c1<=0), GM>=-10 (c2<=0), IOPA<=3 (c4<=0)
    #    (注意：原代码中 c3 (DCGain) 未用于可行性判断，此处保持一致)
    try:
        feasible_mask = (current_y_array[:, 2] <= 0) & \
                        (current_y_array[:, 3] <= 0) & \
                        (current_y_array[:, 5] <= 0)
    except IndexError:
        logger.warning("Received empty or malformed y_array. Skipping best result check.")
        return # 数组为空或形状不正确
    
    if not feasible_mask.any():
        logger.info("No feasible points found in this batch.")
        # 检查收敛性 (即使不可行，也检查是否接近)
        conv_ugb_mask = (current_y_array[:, 0] < args.convergence_value[0])
        if conv_ugb_mask.any():
            args.break_iter = True
        return # 没有可行点，无需更新

    feasible_x = current_x_df[feasible_mask].reset_index(drop=True)
    feasible_y = current_y_array[feasible_mask]

    # 3. 转换可行点的 HEBO 目标值为真实性能指标
    real_ugb = -feasible_y[:, 0]
    real_area = feasible_y[:, 1]
    real_pm = 50.0 - feasible_y[:, 2]
    real_gm = feasible_y[:, 3] - 10.0 # <<< 修正：c2 = GM+10 => GM = c2-10
    real_dcgain = 80.0 - feasible_y[:, 4]
    real_iopa = 3.0 + feasible_y[:, 5]

    # 4. 计算所有新可行点的分数
    new_scores = _calculate_total_score(real_ugb, real_area, args)

    # 5. 找到这批中分数最高的点
    best_new_idx = np.argmax(new_scores)
    best_new_score = new_scores[best_new_idx]
    
    best_new_ugb = real_ugb[best_new_idx]
    best_new_area = real_area[best_new_idx]

    # 6. 比较并更新
    if best_new_score > current_best_score:
        logger.info(f"--- New Best Result Found! ---")
        logger.info(f"Score: {current_best_score:.2f} -> {best_new_score:.2f}")
        logger.info(f"UGB: {current_best_ugb:.2e} -> {best_new_ugb:.2e}")
        logger.info(f"Area: {current_best_area:.2f} -> {best_new_area:.2f}")

        # 获取对应的参数 (Series) 和结果 (Series)
        best_params_series = feasible_x.iloc[best_new_idx]
        best_result_series_converted = pd.Series({ 
            "UGB": best_new_ugb,
            "Area": best_new_area,
            "PM": real_pm[best_new_idx],
            "GM": real_gm[best_new_idx],
            "DCGain": real_dcgain[best_new_idx],
            "IOPA": real_iopa[best_new_idx]
        })

        # 写入 best_result_file
        try:
            with open(args.best_result_file, "w", encoding="utf-8") as f:
                for key, value in best_result_series_converted.items():
                    f.write(f"{key}: {value}\n")
            logger.info(f"Saved new best results to {args.best_result_file}")
            logger.debug(f"Best results details:\n{best_result_series_converted}")
            
            # 写入 best_param_file
            best_params_dict = parse_hebo_params(best_params_series.to_frame().T)
            write_param_file(best_params_dict, args.best_param_file, args)
            logger.info(f"Saved new best parameters to {args.best_param_file}")
            logger.debug(f"Best parameters details:\n{best_params_series}")

        except Exception as e:
            logger.error(f"Failed to write new best files: {e}")
            
    else:
        logger.info(f"Batch best score ({best_new_score:.2f}) did not beat current best ({current_best_score:.2f})")

    # 7. 检查收敛条件 (基于这批可行点)
    # 当UGB接近90M 且 Area接近7000 时, I_OPA接近2 (原逻辑)
    # convergence_value = [-90000000, 7000, 0, 0, 0, -1]
    # (UGB > 90M) & (Area < 7000) & (IOPA < 2 (即 3+c4 < 2 -> c4 < -1))
    
    convergence_check_ugb = real_ugb > -args.convergence_value[0] # (UGB > 90M)
    convergence_check_area = real_area < args.convergence_value[1] # (Area < 7000)
    convergence_check_iopa = real_iopa < (3.0 + args.convergence_value[5]) # (IOPA < 2.0)
    
    convergence = convergence_check_ugb & convergence_check_area & convergence_check_iopa

    if convergence.any():
        logger.info("Convergence criteria met by a point in this batch!")
        args.break_iter = True
    
    # (原逻辑中的 convergence_2 似乎是 DCGain > 80, 即 c3 < 0)
    convergence_2 = feasible_y[:, 4] < 0 
    if convergence_2.any():
        logger.info("Convergence criteria 2 (DCGain > 80) met by a point in this batch!")
        args.break_iter = True

def get_important_ins():
    # 1. 定义 graph_eda.txt 文件的路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    graph_file_path = os.path.join(base_dir, "output/graphs/graph_eda.txt")

    if not os.path.exists(graph_file_path):
        print(f"Error: cannot find {graph_file_path}")
    else:
        # 2. 实例化 GraphData 类
        print("Initializing GraphData...")
        graph_data = GraphData(graph_eda_path=graph_file_path)
        
        # 3. 获取图数据 (用于 GNN)
        edge_index, node_features = graph_data.get_graph_data()
        
        print("\n--- GNN Data Ready ---")
        if edge_index is not None and node_features is not None:
            print(f"  Edge Index Shape: {edge_index.shape}")
            print(f"  Node Features Shape: {node_features.shape}")
        else:
            print("  Failed to generate graph data.")

        logger.info("\n--- Retrieving Optimization Targets ---")
        
        count, inputs, tail, outputs, comps = graph_data.get_optimization_targets()
        
        # 打印返回结果 (您的截图显示这些都已正常执行)
        print(f"  需要优化的元件总数 (Total Count): {count}")
        logger.info(f"  Input Pair (list): {inputs}")
        logger.info(f"  Tail Current (list): {tail}")
        logger.info(f"  Output Devices (list): {outputs}")

        # 确保下面这行代码存在，并且缩进正确
        return count, inputs, tail, outputs, comps
    
def run_muti_bo(args: argparse.Namespace):
    """
    运行多进程 HEBO 优化主循环。
    集成：Case 2 激进预热 + 神经网络 (GainBooster) 注入 + PM 提升策略
    """
    # <<< 更改：在主进程中创建一次锁
    file_lock = multiprocessing.Lock()

    result_index = get_next_run_number() 
    all_result_y_path = os.path.join(OUTPUT_MUTI_DIR["results"], f"results_{result_index}.csv")
    all_result_x_path = os.path.join(OUTPUT_MUTI_DIR["results"], f"params_{result_index}.csv")
    
    # 确保目录存在
    os.makedirs(os.path.dirname(all_result_y_path), exist_ok=True)
    os.makedirs(os.path.dirname(all_result_x_path), exist_ok=True)
    
    try:
        # 1. 提取初始参数以构建空间
        initial_params_num = extract_parameters(args)
        if not initial_params_num:
            logger.error("Failed to extract initial parameters.")
            return
        logger.info(f"Extracted {len(initial_params_num)} instances for optimization.")

        # 2. 构建设计空间
        design_space = build_design_space(initial_params_num)
        if not design_space.paras:
            logger.error("Design space construction failed or is empty.")
            return
        logger.info(f"Design space built with {len(design_space.paras)} variables.")

        # 3. 定义问题维度
        num_obj = 2      # 目标: [-UGB, Area]
        num_constr = 4   # 约束: [PM, GM, DCGain, IOPA]

        # 4. 配置 HEBO 优化器
        opt_config = {
            'model_name': 'gpy', 
            'model_config': {
                'num_epochs': 100,
                'num_restarts': 5,
                'pred_likelihood': 'Gaussian',
                'kernel':{
                    'name': 'rbf',
                    'lengthscale': 0.15,
                    'variance': 0.4,
                    'ard': True
                }
            },
            'acq_config': {
                'acq_name':'GeneralAcq',
                'kappa':0.3,
                'c_kappa':0.05,
                'use_noise':False
            },
            'trust_region': {
                'initial_scale': 0.15,
                'min_scale': 0.05,
                'decay_rate': 0.95,
            },
            'evo_pop':100,
            'evo_iters':100
        }    
        opt = GeneralBO(
            space=design_space, 
            num_obj=num_obj, 
            num_constr=num_constr, 
            model_config=opt_config          
        )
        
        # --- 4b. 初始化 NN 增强器 (GainBooster) ---
        gain_booster = GainBooster()
        
        # 获取参数边界 (用于 NN 优化器的 bounds)
        param_bounds = []
        param_names = []
        
        # 修复：检查 design_space.paras 是字典还是列表，如果是字典则遍历 values
        paras_collection = design_space.paras.values() if isinstance(design_space.paras, dict) else design_space.paras

        for param_obj in paras_collection:
            # 使用点号 (.) 访问属性
            param_names.append(param_obj.name)
            
            # 获取上下界 (注意：HEBO对象中 lb/ub 通常是 numpy 数组，需要转为 float)
            try:
                lb_val = float(param_obj.lb)
                ub_val = float(param_obj.ub)
            except (TypeError, ValueError):
                lb_val = float(param_obj.lb[0]) if hasattr(param_obj.lb, '__getitem__') else -1e9
                ub_val = float(param_obj.ub[0]) if hasattr(param_obj.ub, '__getitem__') else 1e9

            param_bounds.append((lb_val, ub_val))
            
        logger.info("GainBooster (Neural Network) initialized.")

        # 5. 初始设计 (Warm-up) 阶段
        n_init = args.init_num  # 初始采样点数
        
        # -----------------------------------------------------------------
        # 5a. 生成初始采样点
        logger.info(f"--- Starting Initial Design (Random Sampling + Case 2 Strategy) ---")
        
        flat_params_dict = {}
        for inst, params in initial_params_num.items():
            for param, value in params.items():
                key = f"{inst}_{param}"
                flat_params_dict[key] = value
        initial_params_num = [flat_params_dict]
        init_x = dict_to_panda(initial_params_num) 
        
        # 得到重要参数实例数量和名称
        important_count, important_inputs, important_tail, important_outputs, important_comps = get_important_ins()

        # --- 智能初始点生成逻辑 (Case 2 套筒式专用) ---

        # 1. 识别不同类别的关键晶体管 (修改版：包含电容)
        input_devices = set(important_inputs)
        tail_devices = set(important_tail)
        output_devices_mos = {inst for inst in important_outputs if inst.startswith(('N', 'P'))}
        
        # 新增：识别补偿电容
        target_devices_for_comps = set(important_comps)
        
        target_devices_for_wl = input_devices | tail_devices
        
        # 识别出用于提高 Gain (ro) 的器件
        target_devices_for_gain = output_devices_mos - target_devices_for_wl
        
        # 【关键修改】将电容也加入到“所有关键器件”集合中
        all_critical_devices = target_devices_for_wl | output_devices_mos | target_devices_for_comps
        
        logger.info(f"find {len(all_critical_devices)} key instances (MOS + Caps): {all_critical_devices}")
        logger.info(f"Devices for W/L increase (UGB/gm): {target_devices_for_wl}")
        logger.info(f"Devices for L increase (Gain/ro): {target_devices_for_gain}")
        logger.info(f"Compensation Caps (PM): {target_devices_for_comps}")

        # 2. 找到与这些实例相关的所有参数列名
        all_cols = init_x.columns 
        critical_params_cols = []
        for col in all_cols:
            try:
                inst_name = col.split('_')[0]
                # 修改：检查是否在新的大集合中
                if inst_name in all_critical_devices:
                    critical_params_cols.append(col)
            except Exception:
                continue 
        
        # 3. 创建新的扰动点
        intelligent_points_list = []
        num_intelligent_points_per_strategy = important_count 

        # --- 修改：Case 2 激进扰动阈值和范围 ---
        VALUE_THRESHOLD = 1.0  # 1.0um
        
        # UGB 策略: 适度调整
        UGB_FACTOR_RANGE = (0.2, 0.70) 
        
        # Gain 策略 (Case 2 套筒式专用): 
        # 大幅增加 L 以获得 Gain，同时适度增加 W 以保持电流密度
        GAIN_L_FACTOR_RANGE = (0.50, 2.00) # 增加 50% 到 200% (即 1.5x 到 3.0x)
        GAIN_FW_FACTOR_RANGE = (0.20, 0.80) # 增加 20% 到 80%
        # ------------------------------------------

        logger.info(f"--- 策略 1: 平衡提升 UGB (同步缩放负载以防止 Inf) ---")
        
        # --- 策略 1: 修改版 ---
        for i in range(num_intelligent_points_per_strategy):
            new_point = init_x.copy()
            
            # 预先决定这一轮的电流增加比例 (例如 1.2倍 到 1.7倍)
            current_scale_factor = 1.0 + random.uniform(UGB_FACTOR_RANGE[0], UGB_FACTOR_RANGE[1])
            
            for col in critical_params_cols:
                original_val = new_point.loc[0, col]
                inst_name = col.split('_')[0]
                param_type = col.split('_')[-1]
                
                # Case A: 尾电流/输入对 -> 负责增加电流
                if inst_name in target_devices_for_wl:
                    if param_type == 'm':
                        perturbation = random.randint(0, 2)
                        new_val = original_val + perturbation
                        new_point.loc[0, col] = min(new_val, 20)
                        
                    elif param_type == 'fw':
                        # 增加 W
                        if original_val < VALUE_THRESHOLD:
                            new_val = original_val + random.uniform(0.5, 2.0)
                        else:
                            new_val = original_val * current_scale_factor
                        new_point.loc[0, col] = min(new_val, 30.0)
                        
                    elif param_type == 'l':
                        # 稍微减小 L (不要减太多，保留一点 Gain)
                        if original_val > 0.5:
                            factor = 1.0 - random.uniform(0.05, 0.20)
                            new_val = original_val * factor
                            new_point.loc[0, col] = max(new_val, 0.13)

                # Case B: 输出负载 -> 【关键修改】必须同步增加 W 以接纳电流！
                elif inst_name in target_devices_for_gain:
                    if param_type == 'fw':
                        # 使用相同的比例增加 W，保持电流密度平衡
                        if original_val < VALUE_THRESHOLD:
                            new_val = original_val + random.uniform(0.5, 2.0)
                        else:
                            new_val = original_val * current_scale_factor
                        new_point.loc[0, col] = min(new_val, 30.0)
                    
                    # 注意：这里不动 L，保持原样

            intelligent_points_list.append(new_point)

        logger.info(f"--- 策略 2: 激进提升 DC Gain (大幅增加 L) ---")

        # --- 策略 2: 修改版 ---
        for i in range(num_intelligent_points_per_strategy):
            new_point = init_x.copy()
            for col in critical_params_cols:
                original_val = new_point.loc[0, col]
                inst_name = col.split('_')[0]
                param_type = col.split('_')[-1]

                # 只针对 Gain 关键器件
                if inst_name in target_devices_for_gain:
                    if param_type == 'l':
                        # 【关键修改】大幅增加 L (例如 +0.5u 或 *2.0)
                        if original_val < VALUE_THRESHOLD:
                            perturbation = random.uniform(0.5, 2.0) # 绝对值增加更明显
                            new_val = original_val + perturbation
                        else:
                            # 比例增加：1.5倍 到 3.0倍
                            factor = 1.0 + random.uniform(GAIN_L_FACTOR_RANGE[0], GAIN_L_FACTOR_RANGE[1])
                            new_val = original_val * factor
                        new_point.loc[0, col] = min(new_val, 20.0)
                        
                    elif param_type == 'fw':
                        # 适度增加 W 以补偿 L 增加带来的电流减小
                        if original_val < VALUE_THRESHOLD:
                            perturbation = random.uniform(0.2, 1.0)
                            new_val = original_val + perturbation
                        else:
                            factor = 1.0 + random.uniform(GAIN_FW_FACTOR_RANGE[0], GAIN_FW_FACTOR_RANGE[1])
                            new_val = original_val * factor
                        new_point.loc[0, col] = min(new_val, 30.0)
                        
            intelligent_points_list.append(new_point)
            
        # logger.info(f"--- 策略 3: 极端增益探索 (Extreme Gain, L & W 同步巨幅放大) ---")

        logger.info(f"--- 策略 3: 极端增益 (Low Vov, W 增幅 > L 增幅) ---")

        # --- 策略 3: 修正版 ---
        # 逻辑: 为了在套筒式结构中获得 80dB+，必须降低 Vov 以确保管子在饱和区。
        # 方法: L 适度放大 (2x-3x), W 大幅放大 (4x-8x)。提高 W/L 比，降低 Vov。
        for i in range(num_intelligent_points_per_strategy):
            new_point = init_x.copy()
            
            # L 的放大倍数
            l_scale = random.uniform(1.5, 3.0)
            # W 的放大倍数 (比 L 更大，以降低 Vov)
            w_scale = l_scale * random.uniform(1.5, 2.5) 
            
            for col in critical_params_cols:
                original_val = new_point.loc[0, col]
                inst_name = col.split('_')[0]
                param_type = col.split('_')[-1]

                # 针对 Gain 关键器件 (Output Load)
                if inst_name in target_devices_for_gain:
                    if param_type == 'l':
                        new_val = original_val * l_scale
                        # 确保 L 足够长，但也别太离谱
                        new_point.loc[0, col] = min(new_val, 10.0)
                        
                    elif param_type == 'fw':
                        new_val = original_val * w_scale
                        # 允许 W 很大
                        new_point.loc[0, col] = min(new_val, 50.0)
                
                # 针对 Input Pair (稍微增加 L 以匹配增益)
                elif inst_name in target_devices_for_wl:
                     if param_type == 'l':
                         new_point.loc[0, col] = min(original_val * 1.5, 5.0)

            intelligent_points_list.append(new_point)
            
        logger.info(f"--- 策略 4: 强力稳定性 (Low gm, 增加 Input L & 减小 Tail W) ---")

        # --- 策略 4: 修正版 ---
        # 逻辑: 解决 GM 不满足的问题。必须强力压低 UGB。
        # 方法: 增加 Input L (降 gm) + 减小 Tail W (降电流)。
        for i in range(num_intelligent_points_per_strategy):
            new_point = init_x.copy()
            
            for col in critical_params_cols:
                original_val = new_point.loc[0, col]
                inst_name = col.split('_')[0]
                param_type = col.split('_')[-1]

                # 1. 输入对: 增加 L -> 降低 gm -> 降低 UGB
                if inst_name in input_devices: # 仅针对输入对
                    if param_type == 'l':
                        # 大胆增加 L (例如 2x - 4x)
                        new_val = original_val * random.uniform(2.0, 4.0)
                        new_point.loc[0, col] = min(new_val, 20.0)
                
                # 2. 尾电流: 减小 W -> 降低总电流 I_total
                elif inst_name in tail_devices:
                    if param_type == 'fw':
                        # 减小电流 (0.3x - 0.6x)
                        new_val = original_val * random.uniform(0.3, 0.6)
                        new_point.loc[0, col] = max(new_val, 0.2)
                    elif param_type == 'm':
                        # 减小 multiplier
                        if original_val > 1:
                            new_point.loc[0, col] = max(1, int(original_val * 0.5))

                # 3. 负载管: 保持原样或微调，避免破坏增益
                
            intelligent_points_list.append(new_point)

        # --- 策略 5: 提升 PM (增大 C, 略降 UGB) ---
        # 逻辑: 大幅增加补偿电容的面积 (fw * l) 或倍数 (m)。
        for i in range(num_intelligent_points_per_strategy):
            new_point = init_x.copy()
            
            # 生成电容放大因子 (例如 1.5倍 到 4.0倍)
            cap_scale = random.uniform(1.5, 4.0)
            
            for col in critical_params_cols:
                original_val = new_point.loc[0, col]
                inst_name = col.split('_')[0]
                param_type = col.split('_')[-1]

                # 1. 针对补偿电容：增大容值
                if inst_name in target_devices_for_comps:
                    if param_type in ['fw', 'l']:
                        # 增大尺寸 -> 增大电容
                        new_val = original_val * cap_scale
                        new_val *= random.uniform(0.9, 1.1)
                        new_point.loc[0, col] = min(new_val, 30.0)
                        
                    elif param_type == 'm':
                        # 增加并联个数
                        perturbation = random.randint(0, 3) # +0 到 +3
                        new_val = original_val + perturbation
                        new_point.loc[0, col] = min(new_val, 20)
                
                # 2. (可选辅助) 针对输入对：略微减小 gm (辅助提升 PM)
                elif inst_name in target_devices_for_wl:
                    if param_type == 'fw':
                        # 稍微收缩 W (例如 0.8x)
                        new_val = original_val * random.uniform(0.7, 0.95)
                        new_point.loc[0, col] = max(new_val, 0.2)

            intelligent_points_list.append(new_point)

        logger.info(f"successfully generated {len(intelligent_points_list)} 'intelligent' initial points.")

        # 5b. 评估初始采样点
        num_needed_random = max(0, n_init - 1 - len(intelligent_points_list))
        
        if num_needed_random > 0:
            init_x_warm_random = opt.suggest(n_suggestions=num_needed_random)
        else:
            init_x_warm_random = pd.DataFrame(columns=init_x.columns) 

        NUM_AVATIVA_TASKS = args.process
        
        init_x_all_list = [init_x] + intelligent_points_list + [init_x_warm_random]
        init_x_all = pd.concat(init_x_all_list, ignore_index=True)
        
        n_init_actual = len(init_x_all)
        logger.info(f"Warm-up has {n_init_actual} points.")
        
        all_y_batches_filtered = []
        all_x_batches_filtered = []

        for i in range(0, n_init_actual, NUM_AVATIVA_TASKS):
            init_x_batches = init_x_all.iloc[i:i+NUM_AVATIVA_TASKS]
            if init_x_batches.empty:
                continue
            
            init_y_batches, _ = obj(init_x_batches, args, all_result_x_path, all_result_y_path, file_lock)
            
            # 过滤并保存最佳结果
            init_x_filtered, init_y_filtered = filter_abnormal_values(init_x_batches, init_y_batches, threshold=1e9)
            
            if init_x_filtered.shape[0] > 0:
                load_and_save_best_results(init_x_filtered, init_y_filtered, args)
                all_x_batches_filtered.append(init_x_filtered)
                all_y_batches_filtered.append(init_y_filtered)
            
        if not all_x_batches_filtered:
            logger.warning("No valid points found during warm-up. BO might fail.")
            return 
            
        init_y_warm_filtered = np.vstack(all_y_batches_filtered) 
        init_x_warm_filtered = pd.concat(all_x_batches_filtered, ignore_index=True)
      
        # 5c. 将初始数据 "喂" 给优化器
        opt.observe(init_x_warm_filtered, init_y_warm_filtered)
        logger.info(f"Initial design completed. Observed {init_x_warm_filtered.shape[0]} valid points.")

        # -----------------------------------------------------------------
        # 6. 运行 BO 智能循环 (集成 NN 注入)
        num_iterations = args.iter     
        suggestions_per_iter = args.process
        
        logger.info(f"Iterations: {num_iterations}, Suggestions per iteration: {suggestions_per_iter}")

        start_time = time.time() 

        for i in range(num_iterations):
            logger.info(f"--- BO Iteration {i+1}/{num_iterations} ---")

            # --- A. 准备建议点 ---
            suggestions_needed = suggestions_per_iter 
            nn_suggestion_df = None
            
            # 尝试训练 NN 并获取 1 个建议点
            try:
                # opt.y 的列: [obj1(-UGB), obj2(Area), c1(PM), c2(GM), c3(80-Gain), c4(IOPA)]
                if opt.y is not None and len(opt.y) > 20: 
                    current_X = opt.X
                    # 还原 Gain: c3 = 80 - Gain => Gain = 80 - c3
                    c3_col = opt.y[:, 4] 
                    current_gain = 80.0 - c3_col
                    
                    # 训练
                    gain_booster.fit(current_X, current_gain)
                    
                    # 寻找最佳起点 (当前 Gain 最高的点)
                    best_idx = np.argmax(current_gain)
                    best_point_x = current_X.iloc[best_idx].values
                    
                    # 让 NN 建议一个更好的点
                    nn_suggestion_df = gain_booster.suggest(param_bounds, param_names, best_point_x)
                    
                    if nn_suggestion_df is not None:
                        logger.info(">>> Neural Network injected 1 High-Gain candidate point!")
                        suggestions_needed -= 1 # 留一个位置给 NN
            except Exception as e:
                logger.warning(f"NN Booster failed: {e}")
                nn_suggestion_df = None

            # --- B. 获取 HEBO 建议点 ---
            rec_df = opt.suggest(n_suggestions=suggestions_needed)
            
            # --- C. 合并点 ---
            if nn_suggestion_df is not None:
                # 确保列顺序一致
                nn_suggestion_df = nn_suggestion_df[rec_df.columns]
                rec_df = pd.concat([nn_suggestion_df, rec_df], ignore_index=True)
            
            # --- D. 评估 ---
            eval_results_hebo, eval_params_hebo = obj(rec_df, args, all_result_x_path, all_result_y_path, file_lock)
            
            # 过滤异常值
            rec_df_filtered, eval_results_hebo_filtered = filter_abnormal_values(rec_df, eval_results_hebo, threshold=1e9)
            
            # 检查最佳结果
            if rec_df_filtered.shape[0] > 0:
                load_and_save_best_results(rec_df_filtered, eval_results_hebo_filtered, args)
                opt.observe(rec_df_filtered, eval_results_hebo_filtered)
            
            # 检查收敛
            if args.break_iter:
                logger.info(f"Convergence reached at iteration {i+1}")
                break
                  
        end_time = time.time()
        logger.info(f"--- Optimization Finished ---")
        with open(all_result_y_path , "a", encoding="utf-8") as f:
            f.write(f"Total optimization time (BO loop only): {end_time - start_time:.2f} seconds\n")
            f.write(f"Initial points: {n_init}, Suggestions per iteration: {suggestions_per_iter}, Iterations: {args.iter}\n")

    except Exception as e:
        logger.error(f"Error during main optimization phase: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return
    
def main():
    # 12. (修改) 在 main 的开头解析 args
    args = parse_arguments()
    if args.init == True:
        for dir_path in OUTPUT_MUTI_DIR.values():
            if dir_path != OUTPUT_MUTI_DIR["base"]:
                os.makedirs(dir_path, exist_ok=True)
        get_graph(args=args)
        param_reduce(args=args)
    print(f"best_param_location:{args.best_param_file}")
    if args.verbose: # eg. --verbose
        print("\n[VERBOSE] Starting optimization with parameters:")
        print(f"  Aether Library: {args.ae_lib}")
        print(f"  Aether Cell: {args.ae_cell}, View: {args.ae_view}")
        print(f"  MDE Cell: {args.mde_cell}, View: {args.mde_view}")
        print(f"  Output Path: {args.output_path}")
        print(f"  Output File: {args.output_file}")
        print(f"  Parameter File: {args.param_file}")
    # if args.copy == True:
    #     copy_multi_process_libs(args) # 复制多进程库
    run_muti_bo(args)

if __name__ == "__main__":  
    # 1. 获取 root logger
    logger = logging.getLogger()
    # 关键修改：将全局级别从 INFO 改为 DEBUG（允许 DEBUG 及以上级别日志输出）
    logger.setLevel(logging.DEBUG)

    # 2. 清除所有可能已存在的 handler（防止重复日志）
    if logger.hasHandlers():
        logger.handlers.clear()

    # 3. 创建一个 StreamHandler (输出到 stdout)
    handler = logging.StreamHandler(sys.stdout)
    
    # 可选：如果 handler 有单独的级别设置，也需要改为 DEBUG（默认继承logger级别，此处保险起见）
    handler.setLevel(logging.DEBUG)
    
    # 4. 将 handler 的 formatter 设置为 CustomFormatter 实例
    handler.setFormatter(CustomFormatter())

    # 5. 将 handler 添加到 logger
    logger.addHandler(handler)
    # 运行主优化
    main()