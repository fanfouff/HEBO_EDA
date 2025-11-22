# 实现并行evaluation的HEBO多目标优化主程序，*自适应预热（Adaptive Warm-up）**策略能显著提高初始样本的有效率。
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
# <<< 修改：增强版评分函数 (包含约束得分)
def _calculate_total_score(ugb: np.ndarray, area: np.ndarray, constraints: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """
    计算总分 = 性能分 (UGB+Area) + 约束分 (满足一项+10)
    输入:
        ugb: 真实 UGB 值
        area: 真实 Area 值
        constraints: 形状为 (N, 4) 的数组，对应 [PM_const, GM_const, Gain_const, IOPA_const]
                     HEBO定义中，值 <= 0 表示满足约束
    """
    ugb = np.atleast_1d(ugb)
    area = np.atleast_1d(area)
    constraints = np.atleast_2d(constraints)

    # 1. 基础性能分 (满分 40)
    # ugb_score: max 15, area_score: max 25
    ugb_scores = np.minimum((ugb / args.ugb_base * 15.0), 15.0)
    area_scores = np.minimum((args.area_base / area * 25.0), 25.0)
    
    # 处理无效值
    area_scores[area <= 0] = 0.0
    ugb_scores[ugb <= 0] = 0.0 # 假设UGB必须为正
    
    base_score = ugb_scores + area_scores
    
    # 2. 约束分 (满分 40)
    # 对每一列约束，如果 <= 0 (满足)，则加 10 分
    # astype(float) 将 True 转为 1.0, False 转为 0.0
    constraint_scores = (constraints <= 0).astype(float).sum(axis=1) * 10.0
    
    total_scores = base_score + constraint_scores
    return total_scores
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
    "base": os.path.join(BASE_DIR, "case1_extractcdfVal_0.txt") # eg. ./case1_extractcdfVal_0.txt
}

# ==============================================================================
# === 1. 集成 GraphData 类 (根据前序对话完善) ===
# ==============================================================================
class GraphData:
    """
    修改后的类 (增强版)：
    1. 自动模糊匹配端口名 (支持 VINP/N, VIN+/-, INP/N, IN+/- 等多种格式)。
    2. 解析网表，构建图 (nodes, edges)。
    3. 识别关键器件。
    """
    def __init__(self, graph_eda_path: str):
        self.graph_eda_path = graph_eda_path
        
        self.instances: Dict[str, Dict[str, str]] = defaultdict(dict) 
        self.nets: Dict[str, List[Tuple[str, str]]] = defaultdict(list) 

        self.node_names: List[str] = []
        self.node_to_index: Dict[str, int] = {}
        self.edge_index: torch.Tensor = None
        self.x: torch.Tensor = None

        self.critical_nodes: Dict[str, List[str]] = {} 

        # 初始化为空，稍后自动检测
        self.output_nets = set()
        self.input_nets = set()
        
        # 定义全局/电源节点
        self.global_nets = {'VDD', 'AVDD', 'VSS', 'AVSS', 'GND', 'AGND', 'VCM', 'VBP', 'VBN', 'VB1', 'VB2', 'VB3', 'IREF', 'IBIAS'} 

        # 执行流程
        self.load_graph_from_eda()
        self.auto_detect_io_nets() # <--- 新增：自动识别端口
        self.identify_critical_nodes()

    def load_graph_from_eda(self):
        """解析 graph_eda.txt 文件"""
        node_set: Set[str] = set()
        edge_list: List[Tuple[str, str]] = []
        current_inst: str = None

        print(f"Parsing netlist from: {self.graph_eda_path}")
        
        try:
            with open(self.graph_eda_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    if line.startswith('Instance:'):
                        current_inst = line.split(':')[1].strip()
                        if current_inst: node_set.add(current_inst)
                        continue
                    
                    # 匹配 "PM0 Gate connect,VINP" 或 "PM0 Gate connect,VIN+"
                    # \S+ 可以匹配 + - 等特殊字符
                    match = re.match(r'(\S+)\s+(\w+)\s+connect,(\S+)', line)
                    if match and current_inst:
                        inst_name, pin_name, net_name = match.groups()
                        if inst_name == current_inst: 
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
            print(f"Graph loaded: {num_nodes} nodes.")

        except Exception as e:
            print(f"Error parsing graph file: {e}")

    def create_node_features(self, num_nodes: int) -> torch.Tensor:
        features = []
        for node_name in self.node_names:
            # 简单特征编码
            if node_name.startswith('P'): feat = [1.0, 0.0, 0.0, 0.0, 0.0]
            elif node_name.startswith('N'): feat = [0.0, 1.0, 0.0, 0.0, 0.0]
            elif node_name.startswith('R'): feat = [0.0, 0.0, 1.0, 0.0, 0.0]
            elif node_name.startswith('C'): feat = [0.0, 0.0, 0.0, 1.0, 0.0]
            else: feat = [0.0, 0.0, 0.0, 0.0, 1.0] # Net
            features.append(feat)
        return torch.tensor(features, dtype=torch.float)

    def auto_detect_io_nets(self):
        """
        新增函数：通过正则模糊匹配，自动识别输入输出端口。
        支持: VINP/N, VIN+/-, INP/N, IN+/-, vip/vin, etc.
        """
        print("--- Auto Detecting I/O Nets ---")
        
        # 1. 定义正则表达式 (忽略大小写)
        # 匹配输入: 包含 'IN' 且后面跟着 'P','+','N','-' 等
        # 排除: 包含 'VSS', 'VDD', 'IND' (电感) 等干扰项
        # 示例匹配: VINP, vin+, In_p, IN+, vip
        in_pattern = re.compile(r'.*(?:vin|in|vip|vin)[_]?[pn\+\-].*', re.IGNORECASE)
        
        # 匹配输出: 包含 'OUT' 且后面跟着 'P','+','N','-' 等
        # 示例匹配: VOUTP, vout-, Out_n, OUT+
        out_pattern = re.compile(r'.*(?:vout|out)[_]?[pn\+\-].*', re.IGNORECASE)

        potential_inputs = []
        potential_outputs = []

        for name in self.node_names:
            # 跳过器件名，只看 Net
            if name in self.instances: continue 
            # 跳过已知的电源/全局 Net
            is_global = False
            for g in self.global_nets:
                if g.upper() in name.upper(): 
                    is_global = True
                    break
            if is_global: continue

            # 匹配
            if in_pattern.match(name):
                potential_inputs.append(name)
            elif out_pattern.match(name):
                potential_outputs.append(name)

        # 2. 过滤与赋值
        if potential_inputs:
            self.input_nets = set(potential_inputs)
            print(f"  -> Detected Inputs: {self.input_nets}")
        else:
            # Fallback: 如果没找到，尝试硬编码默认值
            print("  -> No inputs detected via regex. Using defaults.")
            self.input_nets = {'VINP', 'VINN'}

        if potential_outputs:
            self.output_nets = set(potential_outputs)
            print(f"  -> Detected Outputs: {self.output_nets}")
        else:
            print("  -> No outputs detected via regex. Using defaults.")
            self.output_nets = {'VOUTP', 'VOUTN'}

    def identify_critical_nodes(self):
        """识别关键节点"""
        print("\n--- Identifying Critical Nodes ---")
        
        # 1. Input Pair
        input_pair_insts = []
        for net_name in self.input_nets: 
            if net_name in self.nets:
                for inst, pin in self.nets[net_name]:
                    if pin == 'Gate': # 输入必须连栅极
                        input_pair_insts.append(inst)
        self.critical_nodes['Input_Pair (UGB, Gain)'] = sorted(list(set(input_pair_insts)))
        print(f"  Input Pair: {self.critical_nodes['Input_Pair (UGB, Gain)']}")

        # 2. Tail Current
        if input_pair_insts:
            try:
                first_inst = input_pair_insts[0]
                # 获取输入对源极连接的 Net
                source_net = self.instances.get(first_inst, {}).get('Source')
                if source_net:
                    tail_insts = []
                    if source_net in self.nets:
                        for inst, pin in self.nets[source_net]:
                            # 排除输入对本身，剩下的通常是尾电流管
                            if inst not in input_pair_insts: 
                                tail_insts.append(inst)
                    self.critical_nodes['Tail_Current (UGB)'] = sorted(list(set(tail_insts)))
                    print(f"  Tail Current: {self.critical_nodes['Tail_Current (UGB)']}")
            except: pass

        # 3. Output Load Stack
        output_load_stack = set()
        intermediate_nets = set()

        # 3a. 顶层 (直接连输出)
        for net_name in self.output_nets: 
             if net_name in self.nets:
                for inst, pin in self.nets[net_name]:
                    # 排除电容 (电容单独处理)
                    if inst.startswith('C'): continue
                    
                    output_load_stack.add(inst)
                    if pin == 'Drain':
                        s_net = self.instances[inst].get('Source')
                        # 排除电源地
                        is_supply = False
                        if s_net:
                            for g in self.global_nets:
                                if g.upper() in s_net.upper(): is_supply = True
                            if not is_supply:
                                intermediate_nets.add(s_net)

        # 3b. 底层 (Cascode 下一级)
        for net_name in intermediate_nets:
            if net_name in self.nets:
                for inst, pin in self.nets[net_name]:
                    if inst not in output_load_stack and not inst.startswith('C'):
                        output_load_stack.add(inst)
                        
        self.critical_nodes['Output_Load_Stack (Gain)'] = sorted(list(output_load_stack))
        print(f"  Output Load: {self.critical_nodes['Output_Load_Stack (Gain)']}")

        # 4. Compensation Caps
        compensation_caps = set()
        for inst, pins in self.instances.items():
            if not inst.startswith('C'): continue # 只找电容
            
            connected_nets = set(pins.values())
            # 规则：一端连输出，另一端连内部节点 (非电源非地)
            if connected_nets.intersection(self.output_nets):
                internal_nets = connected_nets - self.output_nets
                is_comp = False
                for net in internal_nets:
                    # 检查另一端是否是电源/地
                    is_supply = False
                    for g in self.global_nets:
                        if g.upper() in net.upper(): is_supply = True
                    if not is_supply:
                        is_comp = True
                        break
                if is_comp:
                    compensation_caps.add(inst)
        
        self.critical_nodes['Compensation_Caps (UGB, PM)'] = sorted(list(compensation_caps))
        print(f"  Comp Caps: {self.critical_nodes['Compensation_Caps (UGB, PM)']}")
        print("----------------------------------\n")

    def get_graph_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.edge_index, self.x

    def get_optimization_targets(self) -> Tuple[int, List[str], List[str], List[str], List[str]]:
        input_pair = self.critical_nodes.get('Input_Pair (UGB, Gain)', [])
        tail_current = self.critical_nodes.get('Tail_Current (UGB)', [])
        output_load_stack = self.critical_nodes.get('Output_Load_Stack (Gain)', [])
        compensation_caps = self.critical_nodes.get('Compensation_Caps (UGB, PM)', [])

        all_instances = set()
        all_instances.update(input_pair)
        all_instances.update(tail_current)
        all_instances.update(output_load_stack)
        all_instances.update(compensation_caps)
        
        return len(all_instances), input_pair, tail_current, output_load_stack, compensation_caps
    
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
    parser.add_argument('--param_file', help='Parameter file path',default= f"./case1_extractcdfVal_0.txt")
    parser.add_argument('--init_num',help='warm up num(never include init solve)',default=40)
    parser.add_argument('--iter', type=int, help='Number of optimization iterations',default=200)
    parser.add_argument('--init', help='Whether to initialize the optimization process',default=True, action='store_true')
    parser.add_argument('--break_iter',help='break optimization when get satisfied result',default=False, action='store_true')
    parser.add_argument('--convergence_value', help='UGB,AREA,PM,G_DB,GM,I_OPA',default=[-90000000,7000,0,0,0,-1], action='store_true')
    parser.add_argument('--area_base', type=float, help='Base area value for scoring',default=5000.0)
    parser.add_argument('--ugb_base', type=float, help='Base UGB value for scoring',default=60000000.0)
    
    # --- START: 修正部分 ---
    
    # 1. 确保 --output_path 只被定义一次
    parser.add_argument('--output_path', help='Output directory path',default = f"./case1_results")
    
    # 2. (来自上次请求) 取消注释 --output_file 并移除 'required=True'
    parser.add_argument('--output_file', help='Output file name',default = "output.log")

    # --- END: 修正部分 ---

    parser.add_argument('--best_param_file', help='File to save the best parameters found',default=f"{os.path.join(OUTPUT_MUTI_DIR['results'], '2025_EDA_case1_best_params.txt')}")
    parser.add_argument('--best_result_file', help='File to save the best results found',default=f"{os.path.join(OUTPUT_MUTI_DIR['results'], '2025_EDA_case1_best_results.txt')}")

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

    # 2. parse case1_extractcdfVal_0.txt and store all parameters in a temporary dictionary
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
            # 晶体管/电阻/电容的尺寸参数，单位为"u"（微米）,保持case1的写法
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
# <<< 修改：增强版评分函数 (修复维度广播错误)
def _calculate_total_score(ugb: np.ndarray, area: np.ndarray, constraints: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """
    计算总分 = 性能分 (UGB+Area) + 约束分 (满足一项+10)
    输入:
        ugb: (N,) 
        area: (N,)
        constraints: (N, 4)
    """
    # 1. 确保输入是 Numpy 数组
    ugb = np.atleast_1d(ugb)
    area = np.atleast_1d(area)
    constraints = np.atleast_2d(constraints)

    # 2. 基础性能分 (满分 40)
    ugb_scores = np.minimum((ugb / args.ugb_base * 15.0), 15.0)
    area_scores = np.minimum((args.area_base / area * 25.0), 25.0)
    
    # 处理无效值
    area_scores[area <= 0] = 0.0
    # ugb_scores[ugb <= 0] = 0.0 
    
    # base_score 形状为 (N,)
    base_score = ugb_scores + area_scores
    
    # 3. 约束分 (满分 40)
    # constraints <= 0 得到 (N, 4) 的布尔矩阵
    # .sum(axis=1) 将其压缩为 (N,) 的向量，表示每个样本满足了几个约束
    constraint_count = (constraints <= 0).astype(float).sum(axis=1)
    constraint_scores = constraint_count * 10.0
    
    # 4. 计算总分 (N,) + (N,) -> (N,)
    total_scores = base_score + constraint_scores
    # 如果real_gain<0,扣除五分
    if constraints[:, 2] > 80:
        total_scores = total_scores -5
    
    return total_scores

# <<< 更改：完全重写此函数以实现“冠军挑战”逻辑
# <<< 修改：适配新评分接口
# <<< 修改：加入 DC Gain > 0 的硬性门槛
# <<< 修改：增加 force_save 参数，用于保底保存
def load_and_save_best_results(
    current_x_df: pd.DataFrame, 
    current_y_array: np.ndarray, 
    args: argparse.Namespace,
    force_save: bool = False # 新增参数
) -> None:
    """
    检查并保存最佳结果。
    force_save=True 时，忽略 Gain > 0 的门槛，强制保存当前批次中分数最高的点。
    """
    # 1. 读取当前最佳
    current_best_score = -np.inf
    if os.path.exists(args.best_result_file) and not force_save:
        try:
            with open(args.best_result_file, "r", encoding="utf-8") as f:
                for line in f:
                    if "Score" in line: 
                        try:
                            current_best_score = float(line.split(":")[1].strip())
                        except: pass
        except: pass

    # 2. 解析当前批次数据
    real_ugb = -current_y_array[:, 0]
    real_area = current_y_array[:, 1]
    cons_array = current_y_array[:, 2:6] 
    real_gain = 80.0 - current_y_array[:, 4] 

    # 3. 计算分数
    batch_scores = _calculate_total_score(real_ugb, real_area, cons_array, args)
    
    # 4. 找到批次最佳
    best_idx = np.argmax(batch_scores)
    best_batch_score = batch_scores[best_idx]
    best_batch_gain = real_gain[best_idx]
    
    # 5. 更新逻辑 
    # 如果开启 force_save，或者 分数更高且Gain>0
    should_save = False
    if force_save:
        should_save = True
        reason = "Force Save (Warm-up Fallback)"
    elif best_batch_score > current_best_score and best_batch_gain > 0:
        should_save = True
        reason = "New Best Found"

    if should_save:
        logger.info(f"--- Saving Result [{reason}]: Score {best_batch_score:.2f}, Gain {best_batch_gain:.2f}dB ---")
        
        best_row = current_y_array[best_idx]
        real_pm = 50.0 - best_row[2]
        real_gm = best_row[3] - 10.0
        real_iopa = 3.0 + best_row[5]
        
        best_params_series = current_x_df.iloc[best_idx]
        best_result_series = pd.Series({
            "Score": best_batch_score,
            "UGB": real_ugb[best_idx],
            "Area": real_area[best_idx],
            "PM": real_pm,
            "GM": real_gm,
            "DCGain": best_batch_gain,
            "IOPA": real_iopa,
            "Constraints_Satisfied": (cons_array[best_idx] <= 0).sum()
        })
        
        try:
            with open(args.best_result_file, "w", encoding="utf-8") as f:
                for key, value in best_result_series.items():
                    f.write(f"{key}: {value}\n")
            
            best_params_dict = parse_hebo_params(best_params_series.to_frame().T)
            write_param_file(best_params_dict, args.best_param_file, args)
            logger.info(f"Saved best result to {args.best_result_file}")
        except Exception as e:
            logger.error(f"Failed to save best result: {e}")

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
    集成：迭代式自适应预热 + 动态阶段配额 + 保底保存机制
    """
    file_lock = multiprocessing.Lock()
    
    # 【修改 1：在此处添加全局计时器】
    # ==========================================
    MAX_RUNTIME = 2 * 3600  # 2小时全局限时
    start_time = time.time() 
    logger.info(f"Global timer started. Max runtime: {MAX_RUNTIME/3600} hours.")
    # ==========================================
    

    result_index = get_next_run_number() 
    all_result_y_path = os.path.join(OUTPUT_MUTI_DIR["results"], f"results_{result_index}.csv")
    all_result_x_path = os.path.join(OUTPUT_MUTI_DIR["results"], f"params_{result_index}.csv")
    
    os.makedirs(os.path.dirname(all_result_y_path), exist_ok=True)
    os.makedirs(os.path.dirname(all_result_x_path), exist_ok=True)
    
    try:
        # 1. 提取初始参数 & 构建空间
        initial_params_num = extract_parameters(args)
        if not initial_params_num: return
        design_space = build_design_space(initial_params_num)
        
        num_obj = 2      # [-UGB, Area]
        num_constr = 4   # [PM, GM, DCGain, IOPA]

# 4. 配置 HEBO
        opt_config = {
            'model_name': 'gpy', 
            'model_config': {'num_epochs': 100, 'num_restarts': 5, 'pred_likelihood': 'Gaussian', 'kernel':{'name': 'rbf', 'lengthscale': 0.15, 'variance': 0.4, 'ard': True}},
            'acq_config': {'acq_name':'GeneralAcq', 'kappa':0.3, 'c_kappa':0.05, 'use_noise':False},
            'trust_region': {'initial_scale': 0.15, 'min_scale': 0.05, 'decay_rate': 0.95},
            'evo_pop':100, 'evo_iters':100
        }
        
        # 【关键修复】正确拆分参数进行初始化
        opt = GeneralBO(
            space=design_space, 
            num_obj=num_obj, 
            num_constr=num_constr,
            model_name=opt_config['model_name'],           # 显式传递 model_name
            model_config=opt_config['model_config'],       # 只传递 model_config 子字典
            kappa=opt_config['acq_config']['kappa'],       # 提取 kappa
            c_kappa=opt_config['acq_config']['c_kappa'],   # 提取 c_kappa
            use_noise=opt_config['acq_config']['use_noise'],# 提取 use_noise
            evo_pop=opt_config['evo_pop'],
            evo_iters=opt_config['evo_iters']
        )
        # --- 初始化 NN 增强器 ---
        gain_booster = GainBooster()
        param_bounds = []
        param_names = []
        paras_collection = design_space.paras.values() if isinstance(design_space.paras, dict) else design_space.paras
        for param_obj in paras_collection:
            param_names.append(param_obj.name)
            try:
                lb_val = float(param_obj.lb)
                ub_val = float(param_obj.ub)
            except:
                lb_val = float(param_obj.lb[0]) if hasattr(param_obj.lb, '__getitem__') else -1e9
                ub_val = float(param_obj.ub[0]) if hasattr(param_obj.ub, '__getitem__') else 1e9
            param_bounds.append((lb_val, ub_val))
        logger.info("GainBooster (Neural Network) initialized.")

        # =================================================================
        # === 5. 迭代式自适应初始设计 (Iterative Adaptive Warm-up) ===
        # =================================================================
        n_init = args.init_num
        logger.info(f"--- Starting Iterative Adaptive Warm-up (Total: {n_init}) ---")
        
        flat_params_dict = {}
        for inst, params in initial_params_num.items():
            for param, value in params.items():
                flat_params_dict[f"{inst}_{param}"] = value
        initial_params_num = [flat_params_dict]
        init_x = dict_to_panda(initial_params_num) 
        
        count, inputs, tail, outputs, comps = get_important_ins()
        input_devices = set(inputs)
        tail_devices = set(tail)
        output_devices_mos = {inst for inst in outputs if inst.startswith(('N', 'P'))}
        target_devices_for_comps = set(comps)
        target_devices_for_wl = input_devices | tail_devices
        target_devices_for_gain = output_devices_mos - target_devices_for_wl
        all_critical_devices = target_devices_for_wl | output_devices_mos | target_devices_for_comps
        
        all_cols = init_x.columns 
        critical_params_cols = [col for col in all_cols if col.split('_')[0] in all_critical_devices]

        VALUE_THRESHOLD = 1.0
        UGB_FACTOR_RANGE = (0.2, 0.70) 
        GAIN_L_FACTOR_RANGE = (0.50, 2.00) 
        GAIN_FW_FACTOR_RANGE = (0.20, 0.80)

        def generate_strategy_point(strategy_idx, base_point_df):
            new_point = base_point_df.copy()
            
            if strategy_idx == 1: # UGB
                current_scale = 1.0 + random.uniform(UGB_FACTOR_RANGE[0], UGB_FACTOR_RANGE[1])
                for col in critical_params_cols:
                    orig = new_point.loc[0, col]
                    inst, ptype = col.split('_')[0], col.split('_')[-1]
                    if inst in target_devices_for_wl:
                        if ptype == 'm': new_point.loc[0, col] = min(orig + random.randint(0, 2), 20)
                        elif ptype == 'fw': 
                            val = orig + random.uniform(0.5, 2.0) if orig < VALUE_THRESHOLD else orig * current_scale
                            new_point.loc[0, col] = min(val, 30.0)
                        elif ptype == 'l':
                            if orig > 0.5: new_point.loc[0, col] = max(orig * (1.0 - random.uniform(0.05, 0.20)), 0.13)
                    elif inst in target_devices_for_gain and ptype == 'fw':
                        val = orig + random.uniform(0.5, 2.0) if orig < VALUE_THRESHOLD else orig * current_scale
                        new_point.loc[0, col] = min(val, 30.0)

            elif strategy_idx == 2: # DC Gain
                for col in critical_params_cols:
                    orig = new_point.loc[0, col]
                    inst, ptype = col.split('_')[0], col.split('_')[-1]
                    if inst in target_devices_for_gain:
                        if ptype == 'l':
                            val = orig + random.uniform(0.5, 2.0) if orig < VALUE_THRESHOLD else orig * (1.0 + random.uniform(*GAIN_L_FACTOR_RANGE))
                            new_point.loc[0, col] = min(val, 20.0)
                        elif ptype == 'fw':
                            val = orig + random.uniform(0.2, 1.0) if orig < VALUE_THRESHOLD else orig * (1.0 + random.uniform(*GAIN_FW_FACTOR_RANGE))
                            new_point.loc[0, col] = min(val, 30.0)

            # 策略 3: 极致 Gain (极低电流 High Impedance) -> 解决 DCGain 不达标
            # 策略 3: 物理极限增益 (Physics-based Extreme Gain)
            # 依据: 赛题文档允许 L 最大 20u, W 最小 0.15u.
            # 逻辑: 强行将 Output L 推向 20u, 将 Tail Current 推向 0.15u, 以获得理论最大 ro.
            elif strategy_idx == 3:
                for col in critical_params_cols:
                    orig = new_point.loc[0, col]
                    inst, ptype = col.split('_')[0], col.split('_')[-1]
                    
                    # 1. 输出负载 (Output Load): 追求极致的 ro -> L 极大
                    if inst in target_devices_for_gain:
                        if ptype == 'l': 
                            # 直接设定在 15u - 20u 之间 (赛题上限 20u)
                            new_point.loc[0, col] = random.uniform(15.0, 20.0)
                        elif ptype == 'fw': 
                            # W 保持适中 (2u - 10u), 避免过小导致 Vov 异常, 也不要过大增加 C
                            new_point.loc[0, col] = random.uniform(2.0, 10.0)
                        elif ptype == 'm':
                            # m 保持较小 (1 - 4), 减小并联寄生电容
                            new_point.loc[0, col] = random.randint(1, 4)
                    
                    # 2. 尾电流 (Tail Current): 追求极小电流 -> W 极小, m 极小
                    elif inst in tail_devices:
                        if ptype == 'fw': 
                            # 设定在 0.2u - 1.0u (赛题下限 0.15u)
                            new_point.loc[0, col] = random.uniform(0.2, 1.0)
                        elif ptype == 'm': 
                            # 强制为 1 或 2
                            new_point.loc[0, col] = random.randint(1, 2)
                    
                    # 3. 输入对 (Input Pair): 保持高 gm -> W 较大, L 适中
                    elif inst in target_devices_for_wl:
                        if ptype == 'fw':
                            # 增加 W 以维持跨导 gm (10u - 30u)
                            new_point.loc[0, col] = random.uniform(10.0, 30.0)
                        elif ptype == 'l':
                            # L 适中 (0.5u - 2u), 不需要太长, 避免拖累相位
                            new_point.loc[0, col] = random.uniform(0.5, 2.0)
                        elif ptype == 'm':
                            new_point.loc[0, col] = random.randint(4, 10)
            # 策略 4: 强力稳定性 (Low gm) -> 解决 GM 不达标
            elif strategy_idx == 4:
                # 缩减输入对 W (0.2x ~ 0.5x) -> 降低 gm -> 降低 UGB
                input_shrink = random.uniform(0.2, 0.5)
                for col in critical_params_cols:
                    orig = new_point.loc[0, col]
                    inst, ptype = col.split('_')[0], col.split('_')[-1]
                    
                    if inst in input_devices and ptype == 'fw':
                        new_point.loc[0, col] = max(orig * input_shrink, 0.15)
                    elif inst in tail_devices and ptype == 'fw': # 同时减小尾电流
                        new_point.loc[0, col] = max(orig * 0.5, 0.15)

            # 策略 5: 强力 PM (Huge Cap) -> 解决 PM 不达标
            elif strategy_idx == 5:
                # 电容放大 5倍 到 10倍
                cap_scale = random.uniform(5.0, 10.0)
                for col in critical_params_cols:
                    orig = new_point.loc[0, col]
                    inst, ptype = col.split('_')[0], col.split('_')[-1]
                    
                    if inst in target_devices_for_comps:
                        if ptype in ['fw', 'l']: 
                            new_point.loc[0, col] = min(orig * cap_scale, 50.0)
                        elif ptype == 'm':
                            new_point.loc[0, col] = min(orig + random.randint(2, 5), 20)
            
            return new_point

        # --- 全局变量 ---
        current_best_x = init_x.copy()
        current_best_score = -np.inf
        current_best_dcgain = -np.inf 
        current_best_row = None # 【新增】保存最佳点的完整结果向量(用于保底保存)
        
        all_warmup_x = []
        all_warmup_y = []

        # --- 迭代生成循环 (Warm-up) ---
        total_batches = (n_init + args.process - 1) // args.process
        logger.info(f">>> Planning {total_batches} batches for warm-up.")

        for batch_idx in range(total_batches):
            logger.info(f"--- Warm-up Batch {batch_idx + 1}/{total_batches} (Best Score: {current_best_score:.2f}) ---")
            # 【修改 2：在 Warm-up 每一轮开始时检查超时】
            # ==========================================
            if time.time() - start_time > MAX_RUNTIME:
                logger.warning(f"Global time limit reached during Warm-up. Stopping.")
                return
            batch_points_list = []
            points_needed = min(args.process, n_init - len(all_warmup_y) * args.process if all_warmup_y else n_init) 
            if batch_idx == 0: points_needed = min(args.process, n_init) 

            if current_best_score < 20.0: active_strategies = [1, 2, 3, 4, 5] 
            else: active_strategies = [1, 2, 3] 

            for k in range(points_needed):
                if batch_idx == 0 and k == 0:
                    batch_points_list.append(init_x)
                    continue
                s_idx = random.choice(active_strategies)
                new_pt = generate_strategy_point(s_idx, current_best_x)
                batch_points_list.append(new_pt)
            
            if not batch_points_list: break
            batch_df = pd.concat(batch_points_list, ignore_index=True)
            
            batch_res, _ = obj(batch_df, args, all_result_x_path, all_result_y_path, file_lock)
            vx, vy = filter_abnormal_values(batch_df, batch_res, threshold=1e9)
            
            if vx.shape[0] > 0:
                real_ugb = -vy[:, 0]
                real_area = vy[:, 1]
                cons = vy[:, 2:6]
                scores = _calculate_total_score(real_ugb, real_area, cons, args)
                
                best_in_batch_idx = np.argmax(scores)
                best_in_batch_score = scores[best_in_batch_idx]
                
                if best_in_batch_score > current_best_score:
                    current_best_score = best_in_batch_score
                    current_best_x = vx.iloc[[best_in_batch_idx]].copy().reset_index(drop=True)
                    current_best_row = vy[best_in_batch_idx] # 【更新】记录最佳结果行
                    
                    c3_val = vy[best_in_batch_idx, 4]
                    current_best_dcgain = 80.0 - c3_val
                    
                    logger.info(f"  >>> Warm-up Update: New Best Score {current_best_score:.2f} (Gain: {current_best_dcgain:.2f}dB)")
                
                load_and_save_best_results(vx, vy, args)
                all_warmup_x.append(vx)
                all_warmup_y.append(vy)

        # --- 汇总数据喂给 HEBO ---
        if all_warmup_x:
            final_warmup_x = pd.concat(all_warmup_x, ignore_index=True)
            final_warmup_y = np.vstack(all_warmup_y)
            opt.observe(final_warmup_x, final_warmup_y)
            logger.info(f"Warm-up completed. Best Gain: {current_best_dcgain:.2f}dB")
            
            # 【新增】Warm-up 保底保存机制
            if not os.path.exists(args.best_result_file) and current_best_row is not None:
                logger.warning("Warm-up ended without meeting Gain > 0 criteria. Force saving the best valid point.")
                # 构造一个临时的 1行 numpy array 和 dataframe 传入
                temp_y = current_best_row.reshape(1, -1)
                load_and_save_best_results(current_best_x, temp_y, args, force_save=True)
                
        else:
            logger.warning("Warm-up failed (No valid points).")
            return

        # =================================================================
        # === 6. 运行 BO 智能循环 (混合采样 + 动态配额) ===
        # =================================================================
        num_iterations = args.iter     
        total_suggestions = args.process
        
        # MAX_RUNTIME = 2 * 3600 
        MAX_PATIENCE = 12      
        no_improvement_count = 0
        
        logger.info(f"Starting Hybrid BO Loop: {num_iterations} iters.")
        
        # start_time = time.time() 
        

        for i in range(num_iterations):
            elapsed_time = time.time() - start_time
            if elapsed_time > MAX_RUNTIME:
                logger.warning(f"Time limit reached. Stopping.")
                break

            # --- 动态配额逻辑 ---
            if i < 5:
                n_strategy = int(total_suggestions * 0.45)
                n_bo = int(total_suggestions * 0.45)
                n_nn = total_suggestions - n_strategy - n_bo
                phase_msg = "Cold Start"
            elif current_best_dcgain < 50.0:
                n_strategy = int(total_suggestions * 0.60) 
                n_bo = int(total_suggestions * 0.30)       
                n_nn = total_suggestions - n_strategy - n_bo 
                phase_msg = "Climbing (Gain < 50dB)"
            else:
                n_nn = int(total_suggestions * 0.50)       
                n_strategy = int(total_suggestions * 0.30) -1      
                n_bo = total_suggestions - n_nn - n_strategy 
                phase_msg = "Sprinting (Gain >= 50dB)"

            logger.info(f"--- BO Iter {i+1}/{num_iterations} (BestGain: {current_best_dcgain:.2f}dB, Pat: {no_improvement_count}) ---")
            logger.info(f"    [Mode: {phase_msg}] Alloc -> Strat:{n_strategy}, BO:{n_bo}, NN:{n_nn}")
            
            candidate_dfs = []

            # --- Part A: 策略微调 ---
            if n_strategy > 0:
                strategy_points = []
                if current_best_dcgain < 50.0: strategies_pool = [2, 3, 4]
                elif current_best_score < 30.0: strategies_pool = [4, 5]
                else: strategies_pool = [1, 2, 3]
                
                for _ in range(n_strategy):
                    s_idx = random.choice(strategies_pool)
                    new_pt = generate_strategy_point(s_idx, current_best_x)
                    strategy_points.append(new_pt)
                if strategy_points: candidate_dfs.append(pd.concat(strategy_points, ignore_index=True))

            # --- Part B: 神经网络 (NN) ---
            if n_nn > 0:
                nn_points = []
                try:
                    if opt.y is not None and len(opt.y) > 20: 
                        current_X = opt.X
                        current_gain = 80.0 - opt.y[:, 4] 
                        gain_booster.fit(current_X, current_gain)
                        
                        best_gain_idx = np.argmax(current_gain)
                        start_points = [current_best_x.iloc[0].values, current_X.iloc[best_gain_idx].values]
                        
                        for k in range(n_nn):
                            base_start = start_points[k % len(start_points)]
                            perturbed_start = base_start * (1 + np.random.uniform(-0.05, 0.05, size=base_start.shape))
                            nn_df = gain_booster.suggest(param_bounds, param_names, perturbed_start)
                            if nn_df is not None: nn_points.append(nn_df)
                except Exception as e:
                    logger.warning(f"NN Booster failed: {e}")
                
                if nn_points: candidate_dfs.append(pd.concat(nn_points, ignore_index=True))
                n_bo_adjusted = n_bo + (n_nn - (len(nn_points) if nn_points else 0))
            else:
                n_bo_adjusted = n_bo

            # --- Part C: BO 优化器 ---
            if n_bo_adjusted > 0:
                candidate_dfs.append(opt.suggest(n_suggestions=n_bo_adjusted))

            # --- 合并与评估 ---
            if not candidate_dfs: break
            rec_df = pd.concat(candidate_dfs, ignore_index=True)
            
            eval_results_hebo, _ = obj(rec_df, args, all_result_x_path, all_result_y_path, file_lock)
            rec_df_filtered, eval_results_hebo_filtered = filter_abnormal_values(rec_df, eval_results_hebo, threshold=1e9)
            
            if rec_df_filtered.shape[0] > 0:
                opt.observe(rec_df_filtered, eval_results_hebo_filtered)
                
                real_ugb = -eval_results_hebo_filtered[:, 0]
                real_area = eval_results_hebo_filtered[:, 1]
                cons = eval_results_hebo_filtered[:, 2:6]
                scores = _calculate_total_score(real_ugb, real_area, cons, args)
                
                best_in_batch_idx = np.argmax(scores)
                best_in_batch_score = scores[best_in_batch_idx]
                
                if best_in_batch_score > current_best_score:
                    current_best_score = best_in_batch_score
                    current_best_x = rec_df_filtered.iloc[[best_in_batch_idx]].copy().reset_index(drop=True)
                    
                    # 更新最佳增益
                    c3_val = eval_results_hebo_filtered[best_in_batch_idx, 4]
                    current_best_dcgain = 80.0 - c3_val
                    
                    logger.info(f"  >>> New Best! Score: {current_best_score:.2f}, Gain: {current_best_dcgain:.2f}dB")
                    load_and_save_best_results(rec_df_filtered, eval_results_hebo_filtered, args)
                    no_improvement_count = 0 
                else:
                    no_improvement_count += 1
            else:
                no_improvement_count += 1
            
            if no_improvement_count >= MAX_PATIENCE:
                logger.info(f"Early Stopping triggered.")
                break

            if args.break_iter:
                logger.info(f"Convergence reached at iteration {i+1}")
                break
                  
        end_time = time.time()
        logger.info(f"--- Optimization Finished ---")
        with open(all_result_y_path , "a", encoding="utf-8") as f:
            f.write(f"Total optimization time: {end_time - start_time:.2f} s\n")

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
    # 设置全局级别为 DEBUG，确保所有细节都被捕获（由 Handler 决定具体输出什么）
    logger.setLevel(logging.DEBUG)

    # 2. 清除所有可能已存在的 handler（防止重复日志）
    if logger.hasHandlers():
        logger.handlers.clear()

    # 3. 准备日志文件路径 (保存到 temp 目录)
    # 确保目录存在
    log_dir = OUTPUT_MUTI_DIR["temp"]
    os.makedirs(log_dir, exist_ok=True)
    
    # 生成带时间戳的文件名，例如: run_log_20231027_103000.txt
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file_path = os.path.join(log_dir, f"run_log_{timestamp}.txt")

    # 4. 创建 FileHandler (用于写入文件)
    file_handler = logging.FileHandler(log_file_path, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG) # 文件记录最全的日志 (DEBUG级别)
    # 文件日志使用标准格式（不带颜色代码，方便阅读）
    file_formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)-8s - %(message)s")
    file_handler.setFormatter(file_formatter)
    
    # 5. 创建 StreamHandler (用于输出到屏幕)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO) # 屏幕只显示 INFO 及以上，避免刷屏
    # 屏幕日志使用带颜色的格式
    console_handler.setFormatter(CustomFormatter())

    # 6. 将两个 Handler 添加到 Logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # 打印日志文件位置，确认配置成功
    print(f"✅ Log recording started. File saved to: {log_file_path}")

    # 运行主优化
    main()