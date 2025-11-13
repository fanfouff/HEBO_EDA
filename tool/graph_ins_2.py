# 从graph_eda.txt得到torch能用的图数据格式
import torch
import numpy as np
from collections import defaultdict
import os
import re
from typing import Tuple, Dict, List, Set

# (原有的目录定义可以保留)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_MUTI_DIR = {
    "graph": os.path.join(BASE_DIR, "output/graphs"),
    "reduce": os.path.join(BASE_DIR, "output/reduced"),
    "results": os.path.join(BASE_DIR, "output/results_muti"),
    "temp": os.path.join(BASE_DIR, "output/temp_muti"),
    "base": os.path.join(BASE_DIR, "case1_extractcdfVal_0.txt") 
}

class GraphData:
    """
    修改后的类：
    1. 直接读取 graph_eda.txt 文件。
    2. 解析网表，构建图 (nodes, edges)。
    3. 创建节点特征 (x)。
    4. 自动识别影响UGB和Gain的关键器件。
    5. 新增 get_optimization_targets() 按要求返回关键器件列表和总数。
    """
    def __init__(self, graph_eda_path: str):
        self.graph_eda_path = graph_eda_path
        
        # 存储解析后的网表信息
        self.instances: Dict[str, Dict[str, str]] = {}
        self.nets: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

        # 图数据
        self.node_names: List[str] = []
        self.node_to_index: Dict[str, int] = {}
        self.edge_index: torch.Tensor = None
        self.x: torch.Tensor = None

        # 关键节点
        self.critical_nodes: Dict[str, List[str]] = {} 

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
                            self.instances[current_inst] = {}
                        continue
                    if current_inst and 'connect,' in line:
                        parts = line.split('connect,')
                        if len(parts) < 2:
                            continue
                        net_name = parts[1].strip()
                        pin_match = re.search(r'(\w+)\s+connect,', line)
                        if not pin_match:
                            pin_match = re.search(f'{re.escape(current_inst)}\s+(\w+)\s+connect,', line)
                        if pin_match:
                            pin_name = pin_match.group(1)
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
                feat = [0.0, 0.0, 0.0, 0.0, 1.0]
            features.append(feat)
        return torch.tensor(features, dtype=torch.float)

    def identify_critical_nodes(self):
        """
        根据网表连接关系和电路先验知识，识别影响UGB和Gain的关键节点。
        (使用 'VINP'/'VINN' 和 'VOUTP'/'VOUTN')
        """
        print("\n--- Identifying Critical Nodes ---")
        
        # 1. 查找输入差分对 (连接到 VINP 和 VINN)
        input_pair_insts = []
        for net_name in ['VINP', 'VINN']: 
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

        # 3. 查找输出节点上的器件 (决定Gain)
        output_devices = []
        for net_name in ['VOUTP', 'VOUTN']: 
             if net_name in self.nets:
                for inst, pin in self.nets[net_name]:
                    if pin == 'Drain' or pin == 'Body':
                        output_devices.append(inst)
        self.critical_nodes['Output_Devices (Gain)'] = sorted(list(set(output_devices)))
        print(f"  Output_Devices (Gain): {self.critical_nodes['Output_Devices (Gain)']}")
        print("----------------------------------\n")

    def get_graph_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回GNN训练所需的图数据 (边和特征)。
        """
        return self.edge_index, self.x

    # --- 新增函数 ---
    def get_optimization_targets(self) -> Tuple[int, List[str], List[str], List[str]]:
        """
        按要求返回需要优化的关键器件列表和总数。

        返回:
            Tuple[int, List[str], List[str], List[str]]: 包含：
            - total_count (int): 需要优化的独立元件总数
            - input_pair (List[str]): 输入对实例列表
            - tail_current (List[str]): 尾电流实例列表
            - output_devices (List[str]): 输出级实例列表
        """
        # 1. 从已识别的字典中提取列表
        input_pair = self.critical_nodes.get('Input_Pair (UGB, Gain)', [])
        tail_current = self.critical_nodes.get('Tail_Current (UGB)', [])
        output_devices = self.critical_nodes.get('Output_Devices (Gain)', [])

        # 2. 计算总数 (使用set去重)
        all_instances = set()
        all_instances.update(input_pair)
        all_instances.update(tail_current)
        all_instances.update(output_devices)
        
        # (注意：电容 C0, C1 也在 output_devices 中，GNN应学会区别对待)
        total_count = len(all_instances)

        # 3. 按指定格式返回
        return total_count, input_pair, tail_current, output_devices
import os

# (假设 GraphData 类已经定义在上方)

if __name__ == "__main__":
    
    # 1. 定义 graph_eda.txt 文件的路径
    base_dir = os.path.dirname(os.path.abspath(__file__))
    graph_file_path = os.path.join(base_dir, "output/graphs/graph_eda_2.txt")

    if not os.path.exists(graph_file_path):
        print(f"Error: 找不到文件 {graph_file_path}")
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

        # 4. --- 按新要求调用并获取返回值 ---
        print("\n--- Retrieving Optimization Targets ---")
        
        # 调用新函数
        count, inputs, tail, outputs = graph_data.get_optimization_targets()
        
        # 打印返回结果
        print(f"  需要优化的元件总数 (Total Count): {count}")
        print(f"  Input Pair (list): {inputs}")
        print(f"  Tail Current (list): {tail}")
        print(f"  Output Devices (list): {outputs}")

        # 预期输出 (基于您的网表):
        #   需要优化的元件总数 (Total Count): 12
        #   Input Pair (list): ['PM2', 'PM3']
        #   Tail Current (list): ['PM18']
        #   Output Devices (list): ['C0', 'C1', 'NM5', 'NM6', 'PM24', 'PM26', 'PM7', 'PM9']