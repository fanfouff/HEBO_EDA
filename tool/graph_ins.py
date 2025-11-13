import os
import torch
import re
from collections import defaultdict
from typing import Dict, List, Tuple, Set # <<< 更改：导入 Set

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


if __name__ == "__main__":
    
    # 1. 定义 graph_eda.txt 文件的路径
    # 假设 graph_eda.txt 和这个 python 脚本在同一个目录下
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # graph_file_path = os.path.join(base_dir, "output/graphs/graph_eda.txt")
    graph_file_path = "graph_eda_2.txt" # <<< 假设文件在当前目录

    if not os.path.exists(graph_file_path):
        print(f"Error: cannot find {graph_file_path}")
        print("请确保 'graph_eda.txt' 文件与 'graph_ins.py' 脚本在同一目录中。")
    else:
        # 2. 实例化 GraphData 类
        print("Initializing GraphData...")
        graph_data = GraphData(graph_eda_path=graph_file_path)
        
        # 3. (可选) 获取图数据 (用于 GNN)
        edge_index, node_features = graph_data.get_graph_data()
        
        print("\n--- GNN Data Ready (Optional) ---")
        if edge_index is not None and node_features is not None:
            print(f"  Edge Index Shape: {edge_index.shape}")
            print(f"  Node Features Shape: {node_features.shape}")
        else:
            print("  Failed to generate graph data.")

        # 4. <<< 更改：获取所有优化目标
        print("\n--- Retrieving Optimization Targets ---")
        
        count, inputs, tail, outputs, comps = graph_data.get_optimization_targets()
        
        # 打印返回结果
        print(f"  需要优化的元件总数 (Total Count): {count}")
        print(f"  Input Pair (list): {inputs}")
        print(f"  Tail Current (list): {tail}")
        print(f"  Output Load Stack (list): {outputs}")
        print(f"  Compensation Caps (list): {comps}")