import os
import re
from config import OUTPUT_DIR # 假设 config.py 在同一目录下
from collections import defaultdict

def get_dev_type(dev_name):
    """根据器件名称返回类型 (PM, NM, R, C, or UNKNOWN)"""
    if dev_name.startswith('PM'):
        return 'PM'
    if dev_name.startswith('NM'):
        return 'NM'
    if dev_name.startswith('R'):
        return 'R'
    if dev_name.startswith('C'):
        return 'C'
    return 'UNKNOWN'

def parse_graph_file(file_path):
    """
    (已改进)
    解析graph_eda.txt文件，提取器件的连接信息
    - 晶体管 (PM, NM) 返回: {'Gate': ..., 'Source': ..., 'Drain': ..., 'Body': ...}
    - R/C 器件 (R, C) 返回: {'nodes': [node1, node2]}
    """
    device_connections = {}
    current_device = None
    current_dev_type = 'UNKNOWN'

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # 识别实例
            if line.startswith('Instance:'):
                # 捕获上一器件（如果存在）
                current_device = line.split(':')[1].strip()
                if not current_device: # 处理 "Instance: \n NM18" 这样的换行
                    continue

                current_dev_type = get_dev_type(current_device)
                
                if current_dev_type in ('PM', 'NM'):
                    device_connections[current_device] = {}
                elif current_dev_type in ('R', 'C'):
                    device_connections[current_device] = {'nodes': []}
                else:
                    # 未知器件，重置
                    current_device = None
                    current_dev_type = 'UNKNOWN'
                continue

            # 识别连接信息
            if current_device is not None:
                parts = line.split(',')
                if len(parts) < 2:
                    # 可能是换行，如 PM5 Gate \n connect,VB4
                    # 简单处理：暂时忽略这种不完整的行，等待下一行
                    continue
                
                conn_info = parts[0].strip()
                node = parts[1].strip()

                if current_dev_type in ('PM', 'NM'):
                    if 'Gate connect' in conn_info:
                        device_connections[current_device]['Gate'] = node
                    elif 'Source connect' in conn_info:
                        device_connections[current_device]['Source'] = node
                    elif 'Drain connect' in conn_info:
                        device_connections[current_device]['Drain'] = node
                    elif 'Body connect' in conn_info:
                        device_connections[current_device]['Body'] = node
                
                elif current_dev_type in ('R', 'C'):
                    # R和C的两个连接端都叫 Body connect
                    if 'Body connect' in conn_info:
                        device_connections[current_device]['nodes'].append(node)
                        
    # 修复因 "Instance: \n NM18" 这种格式而产生的空条目
    if "" in device_connections:
        del device_connections[""]
        
    # 处理跨越多行的器件定义 (例如 PM5)
    # 简单的文本解析器可能无法完美处理所有 netlist 变体，
    # 但这个版本可以处理 graph_eda.txt 中显示的所有条目。
    # 查找并删除不完整的条目 (例如，没有Gate/Source/Drain的晶体管)
    incomplete_devs = []
    for dev, conn in device_connections.items():
        dev_type = get_dev_type(dev)
        if dev_type in ('PM', 'NM'):
            if not all(k in conn for k in ('Gate', 'Source', 'Drain', 'Body')):
                incomplete_devs.append(dev)
        elif dev_type in ('R', 'C'):
            if len(conn.get('nodes', [])) < 2:
                incomplete_devs.append(dev)
                
    for dev in incomplete_devs:
        # print(f"Warning: Removing incomplete device entry for {dev}")
        del device_connections[dev]

    return device_connections

def identify_current_mirrors_groups(device_connections):
    """
    (新逻辑：识别电流镜 "家族")
    根据 (type, Gate, Source, Body) 对晶体管进行分组。
    并识别组内的参考管 (diode-connected: Drain == Gate)。
    """
    mirror_groups = defaultdict(list)
    
    # 1. 按 (type, Gate, Source, Body) 分组
    for dev, conn in device_connections.items():
        dev_type = get_dev_type(dev)
        if dev_type not in ('PM', 'NM'):
            continue

        gate = conn.get('Gate')
        source = conn.get('Source')
        body = conn.get('Body')

        if not all([gate, source, body]):
            continue # 跳过连接信息不全的器件

        # 使用此key来定义一个电流镜家族
        group_key = (dev_type, gate, source, body)
        mirror_groups[group_key].append(dev)

    # 2. 整理分组，找出参考管
    final_groups = []
    for key, devices in mirror_groups.items():
        if len(devices) < 2:
            continue # 不构成电流镜

        dev_type, gate_node, source_node, body_node = key
        
        # 查找参考管 (Gate 和 Drain 连接到同一节点)
        reference_devs = []
        mirror_devs = []
        
        for dev in devices:
            drain_node = device_connections[dev].get('Drain')
            if drain_node == gate_node:
                reference_devs.append(dev)
            else:
                mirror_devs.append(dev)
        
        final_groups.append({
            'type': dev_type,
            'gate': gate_node,
            'source': source_node,
            'devices': devices,
            'reference': reference_devs,
            'mirrors': mirror_devs
        })

    return final_groups

def identify_symmetry_groups(device_connections, seed_node_pairs):
    """
    (新功能：识别对称组)
    基于种子对称节点 (如 [('VIN+', 'VIN-'), ...]) 
    迭代查找所有晶体管和 R/C 对称组。
    """
    
    symmetry_groups = []
    # all_sym_nodes 存储所有已知的对称节点对，(a,b) 和 (b,a) 都存
    all_sym_nodes = set()
    for n1, n2 in seed_node_pairs:
        all_sym_nodes.add((n1, n2))
        all_sym_nodes.add((n2, n1))

    # 用一个集合来跟踪已配对的器件，防止重复
    paired_devices = set()
    
    # 我们需要循环，因为 R/C 组的识别可能会发现新的对称节点对
    new_nodes_found_in_pass = True
    while new_nodes_found_in_pass:
        new_nodes_found_in_pass = False
        
        devices = sorted(list(device_connections.keys())) # 排序以保证一致性

        for i in range(len(devices)):
            dev1_name = devices[i]
            if dev1_name in paired_devices:
                continue
                
            dev1_conn = device_connections[dev1_name]
            dev1_type = get_dev_type(dev1_name)
            
            if dev1_type not in ('PM', 'NM', 'R', 'C'):
                continue

            for j in range(i + 1, len(devices)):
                dev2_name = devices[j]
                if dev2_name in paired_devices:
                    continue

                dev2_conn = device_connections[dev2_name]
                dev2_type = get_dev_type(dev2_name)

                if dev1_type != dev2_type:
                    continue # 类型必须相同

                # --- 1. 晶体管对称组 (Transistor Symmetry) ---
                if dev1_type in ('PM', 'NM'):
                    is_sym = False
                    # 规则 1 (输入对): Gate 连接对称, Source 相同 (如 PM0, PM1)
                    if (dev1_conn.get('Gate'), dev2_conn.get('Gate')) in all_sym_nodes and \
                       (dev1_conn.get('Source') == dev2_conn.get('Source')):
                        is_sym = True
                    
                    # 规则 2 (输出对): Drain 连接对称 (如 NM1, NM2)
                    elif (dev1_conn.get('Drain'), dev2_conn.get('Drain')) in all_sym_nodes:
                        is_sym = True
                        # (还可以添加更多规则，例如 Gate 也对称，Source 也对称)
                        # 例如 NM1(Gate=IN1, Source=O1), NM2(Gate=IN2, Source=O2)
                        # 如果 (O1, O2) 和 (IN1, IN2) 也被发现是对称的，匹配会更强
                        
                    if is_sym:
                        symmetry_groups.append({
                            'type': f'{dev1_type} Symmetry',
                            'devices': (dev1_name, dev2_name)
                        })
                        paired_devices.add(dev1_name)
                        paired_devices.add(dev2_name)
                        # (可选) 发现新的对称节点
                        # e.g., PM0(Drain=O1), PM1(Drain=O2) -> O1, O2 是对称的
                        d1, d2 = dev1_conn.get('Drain'), dev2_conn.get('Drain')
                        if d1 and d2 and d1 != d2 and (d1, d2) not in all_sym_nodes:
                            all_sym_nodes.add((d1, d2))
                            all_sym_nodes.add((d2, d1))
                            new_nodes_found_in_pass = True # 发现新节点，触发下一轮
                        break # dev1 已配对，跳出内循环

                # --- 2. R/C 对称组 ---
                elif dev1_type in ('R', 'C'):
                    nodes1 = dev1_conn.get('nodes', [])
                    nodes2 = dev2_conn.get('nodes', [])
                    if len(nodes1) != 2 or len(nodes2) != 2:
                        continue # 确保 R/C 都有2个节点

                    # 规则 (R/C): 一个节点连接已知对称对，则另一对节点也是对称的
                    # R6(VOUT+, net3), R8(VOUT-, net0)
                    # C4(VOUT+, net4), C5(VOUT-, net5)
                    
                    # 检查 (n1[0], n2[0]) 是否对称
                    if (nodes1[0], nodes2[0]) in all_sym_nodes:
                        # 检查 (n1[1], n2[1])
                        if (nodes1[1], nodes2[1]) not in all_sym_nodes:
                            # 发现新的对称对!
                            all_sym_nodes.add((nodes1[1], nodes2[1]))
                            all_sym_nodes.add((nodes2[1], nodes1[1]))
                            new_nodes_found_in_pass = True
                        
                        symmetry_groups.append({
                            'type': f'{dev1_type} Symmetry',
                            'devices': (dev1_name, dev2_name)
                        })
                        paired_devices.add(dev1_name)
                        paired_devices.add(dev2_name)
                        break # dev1 已配对
                    
                    # 检查 (n1[0], n2[1]) 是否对称
                    elif (nodes1[0], nodes2[1]) in all_sym_nodes:
                        # 检查 (n1[1], n2[0])
                        if (nodes1[1], nodes2[0]) not in all_sym_nodes:
                            # 发现新的对称对!
                            all_sym_nodes.add((nodes1[1], nodes2[0]))
                            all_sym_nodes.add((nodes2[0], nodes1[1]))
                            new_nodes_found_in_pass = True

                        symmetry_groups.append({
                            'type': f'{dev1_type} Symmetry',
                            'devices': (dev1_name, dev2_name)
                        })
                        paired_devices.add(dev1_name)
                        paired_devices.add(dev2_name)
                        break # dev1 已配对

    return symmetry_groups


def main():
    # 1. 解析 graph_eda.txt 文件
    graph_file = os.path.join(OUTPUT_DIR["graph"], "graph_eda.txt")
    try:
        device_connections = parse_graph_file(graph_file)
        print(f"成功解析 {len(device_connections)} 个器件的连接信息\n")
    except FileNotFoundError:
        print(f"错误: 文件 {graph_file} 未找到")
        return
    except Exception as e:
        print(f"解析文件时出错: {str(e)}")
        return

    # 2. (新) 识别电流镜 "家族"
    mirror_groups = identify_current_mirrors_groups(device_connections)
    print("--- 识别到的电流镜组 (Current Mirror Groups) ---")
    if not mirror_groups:
        print("未识别到电流镜组")
    else:
        for group in mirror_groups:
            print(f"  类型: {group['type']}, 栅极(Gate): {group['gate']}")
            print(f"    参考管 (Reference): {group['reference']}")
            print(f"    镜像管 (Mirrors):   {group['mirrors']}")
            if group['gate'] == 'VB2': # 打印 VB2 家族以验证
                print(f"    (VB2 家族: {group['devices']})")
    
    # 3. (新) 识别对称组
    # 定义差分输入/输出作为“种子”
    seed_pairs = [('VIN+', 'VIN-'), ('VOUT+', 'VOUT-')]
    symmetry_groups = identify_symmetry_groups(device_connections, seed_pairs)
    print("\n--- 识别到的对称组 (Symmetry Groups) ---")
    if not symmetry_groups:
        print("未识别到对称组")
    else:
        for group in symmetry_groups:
            print(f"  类型: {group['type']}, 器件对: {group['devices']}")

    # 4. (保持接口) 生成用于减缩的 "匹配对" 列表
    # 汇总所有需要匹配的器件对 (电流镜 + 对称组)
    
    all_reduction_pairs = set() # 使用 set 来确保唯一性
    
    # 从电流镜组生成配对
    for group in mirror_groups:
        # 将所有镜像管与参考管配对
        if group['reference']:
            ref_dev = group['reference'][0] # 简单起见，使用第一个参考管
            for mir_dev in group['mirrors']:
                # 按字母排序，确保 (A,B) 和 (B,A) 被视为同一个
                all_reduction_pairs.add(tuple(sorted((ref_dev, mir_dev))))
        # 如果没有参考管 (例如，多路输出镜)，则将第一个与其余的配对
        elif len(group['devices']) > 1:
            ref_dev = group['devices'][0]
            for mir_dev in group['devices'][1:]:
                all_reduction_pairs.add(tuple(sorted((ref_dev, mir_dev))))

    # 从对称组生成配对
    for group in symmetry_groups:
        all_reduction_pairs.add(tuple(sorted(group['devices'])))

    # 5. (保持接口) 输出文件
    print(f"\n--- 输出减缩文件 (Maintaining Data Interface) ---")
    
    # 读取原始实例列表
    try:
        with open(os.path.join(OUTPUT_DIR["graph"], "instances.txt"), "r") as f:
            all_instances = [line.strip() for line in f.readlines() if line.strip()]
        print(f"读取 {len(all_instances)} 个总实例 (from instances.txt)")
    except FileNotFoundError:
        print(f"错误: {OUTPUT_DIR['graph']}/instances.txt 未找到")
        all_instances = [] # 即使失败也继续

    # 写入 reduced_instances.txt (保持原逻辑：似乎只是复制)
    try:
        with open(os.path.join(OUTPUT_DIR["reduce"], "reduced_instances.txt"), "w") as out_f:
            for item in all_instances:
                out_f.write(f"{item}\n")
        print(f"已写入 {len(all_instances)} 个实例到 reduced_instances.txt")
    except Exception as e:
        print(f"写入 reduced_instances.txt 失败: {e}")

    # 写入 mirror_pairs.txt (现在包含所有对称和镜像对)
    try:
        with open(os.path.join(OUTPUT_DIR["reduce"], "mirror_pairs.txt"), "w") as f:
            for pair in all_reduction_pairs:
                f.write(f"{pair[0]},{pair[1]}\n")
        print(f"已写入 {len(all_reduction_pairs)} 个匹配对 (镜像+对称) 到 mirror_pairs.txt")
    except Exception as e:
        print(f"写入 mirror_pairs.txt 失败: {e}")

    # 打印减缩报告 (使用新的配对总数)
    if all_instances:
        reduction_count = len(all_reduction_pairs)
        print(f"\n减缩报告: 总实例 {len(all_instances)} -> 减缩 {reduction_count} 个依赖项 -> 剩余 {len(all_instances) - reduction_count} 个独立参数")
    
if __name__ == "__main__":
    main()
