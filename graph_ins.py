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
    """
    def __init__(self, graph_eda_path: str):
        self.graph_eda_path = graph_eda_path
        
        # 存储解析后的网表信息
        self.instances: Dict[str, Dict[str, str]] = {} # e.g., {'PM0': {'Gate': 'VIN+', 'Drain': 'O1', ...}}
        self.nets: Dict[str, List[Tuple[str, str]]] = defaultdict(list) # e.g., {'VIN+': [('PM0', 'Gate')], ...}

        # 图数据
        self.node_names: List[str] = []       # 所有节点（器件+网络）的名称列表
        self.node_to_index: Dict[str, int] = {} # 节点名 -> 索引
        self.edge_index: torch.Tensor = None  # 边索引 (PyTorch)
        self.x: torch.Tensor = None             # 节点特征

        # 关键节点
        self.critical_nodes: Dict[str, List[str]] = {} # 存储影响性能的器件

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

                    # 1. 识别实例
                    if line.startswith('Instance:'):
                        current_inst = line.split(':')[1].strip()
                        if current_inst:
                            node_set.add(current_inst)
                            self.instances[current_inst] = {}
                        continue
                    
                    # 2. 识别连接关系
                    if current_inst and 'connect,' in line:
                        # 示例: "PM0 Drain connect,O1"
                        parts = line.split('connect,')
                        if len(parts) < 2:
                            continue
                        
                        net_name = parts[1].strip()
                        
                        # 提取 Pin 名称 (e.g., 'Drain')
                        pin_match = re.search(r'(\w+)\s+connect,', line)
                        if not pin_match:
                            # 兼容 "PM0 Body connect,VDDA" 格式
                            pin_match = re.search(f'{re.escape(current_inst)}\s+(\w+)\s+connect,', line)

                        if pin_match:
                            pin_name = pin_match.group(1)
                            
                            node_set.add(net_name)
                            
                            # 存储双向连接
                            self.instances[current_inst][pin_name] = net_name
                            self.nets[net_name].append((current_inst, pin_name))
                            
                            # 边 (器件 <-> 网络)
                            edge_list.append((current_inst, net_name))
            
            # 3. 构建 PyTorch 图数据
            self.node_names = sorted(list(node_set))
            self.node_to_index = {name: i for i, name in enumerate(self.node_names)}
            
            num_nodes = len(self.node_names)
            if num_nodes == 0:
                print("Warning: No nodes found in graph_eda.txt.")
                return

            # 4. 创建边索引 (edge_index)
            src_indices = []
            dst_indices = []
            for u_name, v_name in edge_list:
                if u_name in self.node_to_index and v_name in self.node_to_index:
                    u_idx = self.node_to_index[u_name]
                    v_idx = self.node_to_index[v_name]
                    # 添加双向边
                    src_indices.extend([u_idx, v_idx])
                    dst_indices.extend([v_idx, u_idx])
            
            self.edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)

            # 5. 创建节点特征 (x)
            self.x = self.create_node_features(num_nodes)

            print(f"Graph loaded: {num_nodes} nodes, {len(edge_list)} edges (x2 for undirected).")

        except FileNotFoundError:
            print(f"Error: graph_eda.txt not found at {self.graph_eda_path}")
        except Exception as e:
            print(f"Error parsing graph file: {e}")

    def create_node_features(self, num_nodes: int) -> torch.Tensor:
        """
        创建节点特征矩阵 (x)。
        这是一个基础版本，使用 One-Hot 编码节点类型。
        [PMOS, NMOS, Resistor, Capacitor, Net]
        
        对于GNN，未来应在此处加入W, L, M等参数作为特征。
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
                # 假设其他所有节点都是"Net"
                feat = [0.0, 0.0, 0.0, 0.0, 1.0]
            features.append(feat)
        
        return torch.tensor(features, dtype=torch.float)

    def identify_critical_nodes(self):
        """
        根据网表连接关系和电路先验知识，识别影响UGB和Gain的关键节点。
        (基于上一轮对话中对您电路的分析)
        """
        print("\n--- Identifying Critical Nodes ---")
        
        # 1. 查找输入差分对 (连接到 VIN+ 和 VIN-)
        input_pair_insts = []
        for net_name in ['VIN+', 'VIN-']:
            if net_name in self.nets:
                for inst, pin in self.nets[net_name]:
                    if pin == 'Gate': # 假设输入信号接在栅极
                        input_pair_insts.append(inst)
        
        self.critical_nodes['Input_Pair (UGB, Gain)'] = sorted(list(set(input_pair_insts)))
        print(f"  Input Pair (UGB, Gain): {self.critical_nodes['Input_Pair (UGB, Gain)']}")

        # 2. 查找尾电流源 (连接到输入对的源极)
        if input_pair_insts:
            # 假设输入对的源极相连
            try:
                first_inst = input_pair_insts[0]
                source_net = self.instances.get(first_inst, {}).get('Source')
                
                if source_net:
                    for inst, pin in self.nets[source_net]:
                        if inst not in input_pair_insts: # 找到连接到该网络的 *另一个* 器件
                            self.critical_nodes['Tail_Current (UGB)'] = [inst]
                            print(f"  Tail Current (UGB): {self.critical_nodes['Tail_Current (UGB)']}")
                            break
            except Exception as e:
                print(f"Could not identify tail current: {e}")

        # 3. 查找输出节点上的器件 (决定Gain)
        output_devices = []
        for net_name in ['VOUT+', 'VOUT-']:
             if net_name in self.nets:
                for inst, pin in self.nets[net_name]:
                    if pin == 'Drain': # 假设输出从漏极获取
                        output_devices.append(inst)
        
        self.critical_nodes['Output_Devices (Gain)'] = sorted(list(set(output_devices)))
        print(f"  Output Devices (Gain): {self.critical_nodes['Output_Devices (Gain)']}")
        print("----------------------------------\n")

    def get_graph_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回GNN训练所需的图数据。
        注意： 'y' (标签, 即UGB/Gain) 需要从 HEBO 或仿真结果中另行获取。
        """
        return self.edge_index, self.x

    def get_critical_nodes_dict(self) -> Dict[str, List[str]]:
        """
D           返回已识别的关键节点字典。
        """
        return self.critical_nodes
    import os

# (假设 GraphData 类已经定义在上方或已导入)

if __name__ == "__main__":
    
    # 1. 定义 graph_eda.txt 文件的路径
    # (确保路径与 HEBO_muti_EDA_capa_1.py 中的 OUTPUT_MUTI_DIR 一致)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    graph_file_path = os.path.join(OUTPUT_MUTI_DIR['graph'],"graph_eda.txt")

    # 2. 检查文件是否存在
    if not os.path.exists(graph_file_path):
        print(f"Error: 找不到文件 {graph_file_path}")
        print("请先运行 HEBO_muti_EDA_capa_1.py 中的 get_graph() 函数来生成该文件。")
    else:
        # 3. 实例化 GraphData 类
        # 这将自动解析文件、构建图并识别关键节点
        print("Initializing GraphData...")
        graph_data = GraphData(graph_eda_path=graph_file_path)
        
        # 4. 获取图数据 (用于 GNN)
        edge_index, node_features = graph_data.get_graph_data()
        
        print("\n--- GNN Data Ready ---")
        if edge_index is not None and node_features is not None:
            print(f"  Edge Index Shape: {edge_index.shape}")
            print(f"  Node Features Shape: {node_features.shape}")
        else:
            print("  Failed to generate graph data.")

        # 5. 获取 GNN 建议值所需关注的实例
        # (这满足了您“得到影响UGB和db_gain的实例”的需求)
        critical_nodes = graph_data.get_critical_nodes_dict()
        
        print("\n--- Instances for GNN Optimization ---")
        print("GNN 应重点关注以下实例的参数建议值：")
        
        for key, inst_list in critical_nodes.items():
            print(f"  {key}: {inst_list}")
            
        # (基于您上次提供的 graph_eda.txt 内容，输出将会是：)
        #   Input_Pair (UGB, Gain): ['PM0', 'PM1']
        #   Tail_Current (UGB): ['PM2']
        #   Output_Devices (Gain): ['NM1', 'NM2', 'PM4', 'PM6']