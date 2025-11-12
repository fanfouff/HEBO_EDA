import os
from config import OUTPUT_DIR
def parse_graph_file(file_path):
    """
    解析graph_eda.txt文件，提取器件的连接信息
    返回格式：{器件名: {'Gate': 连接节点, 'Source': 连接节点, 'Drain': 连接节点, 'Body': 连接节点}}
    """
    device_connections = {}
    current_device = None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # recognize instance
            if line.startswith('Instance:'):
                current_device = line.split(':')[1].strip()
                device_connections[current_device] = {}
            # recognize connection information line
            elif current_device is not None:
                parts = line.split(',')
                if len(parts) < 2:
                    continue
                # get connection type and node (handle different formats of connection description)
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
    """
    recognize simple current mirror structures based on device connection information.
    conditions for simple current mirror recognition:
    1. Two identical transistors (either both PMOS or both NMOS)
    2. Gate connected to the same node
    3. Source connected to the same node
    4. Body connected to the same node (in accordance with MOSFET body connection rules)
    """
    current_mirrors = []
    current_mirrors_XX = []
    devices = list(device_connections.keys())
    device_count = len(devices)

    # loop through all device pairs to avoid duplicate detection
    for i in range(device_count):
        dev1 = devices[i]
        conn1 = device_connections[dev1]

        # skip devices with incomplete connection information
        required_pins = {'Gate', 'Source', 'Body', 'Drain'}
        if not required_pins.issubset(conn1.keys()):
            continue

        # determine the type of device 1 (PMOS starts with PM, NMOS starts with NM)
        if not (dev1.startswith('PM') or dev1.startswith('NM')):
            continue
        dev1_type = 'PMOS' if dev1.startswith('PM') else 'NMOS'
        
        for j in range(i + 1, device_count):
            dev2 = devices[j]
            conn2 = device_connections[dev2]

            # skip devices with incomplete connection information
            if not required_pins.issubset(conn2.keys()):
                continue

            # check if device types are the same
            if not (dev2.startswith('PM') or dev2.startswith('NM')):
                continue
            dev2_type = 'PMOS' if dev2.startswith('PM') else 'NMOS'
            if dev1_type != dev2_type:
                continue

            # check if key pin connections are the same
            gate_match = conn1['Gate'] == conn2['Gate']
            source_match = conn1['Source'] == conn2['Source']
            body_match = conn1['Body'] == conn2['Body']

            # satisfy the conditions for simple current mirror recognition
            if gate_match and source_match and body_match:
                # distinguish between reference tube and mirror tube (usually the one with Drain connected to a fixed potential is the reference tube, and the one connected to the load is the mirror tube)
                # here is a simple judgment: PMOS source is connected to high potential (such as VDDA), NMOS source is connected to low potential (such as SUB/GND)
                ref_tube = None
                mirror_tube = None
                
                if dev1_type == 'PMOS':
                    # PMOS reference tube Drain maybe connected to reference current or fixed node
                    ref_tube = dev1 if conn1['Drain'].lower() in ['vdda', 'net1', 'net2'] else dev2
                    mirror_tube = dev2 if ref_tube == dev1 else dev1
                else:  # NMOS
                    ref_tube = dev1 if conn1['Drain'].lower() in ['sub', 'gnd', 'net19'] else dev2
                    mirror_tube = dev2 if ref_tube == dev1 else dev1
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

    return current_mirrors_XX,current_mirrors

def identify_diff_pairs(device_connections):
    """
    基于器件连接信息，识别差分对结构。
    差分对识别的条件：
    1. 两个相同类型的晶体管（PMOS或NMOS）
    2. 源极连接到相同的节点
    3. 栅极连接到不同的输入节点（差分信号）
    4. 体极连接到相同的节点
    5. 漏极连接到相同的输出节点或负载
    """
    diff_pairs = []  # 存储识别到的差分对
    diff_pairs_XX = []  # 存储详细的差分对结构
    devices = list(device_connections.keys())  # 获取所有器件
    device_count = len(devices)

    # 遍历所有器件对，避免重复识别
    for i in range(device_count):
        dev1 = devices[i]
        conn1 = device_connections[dev1]

        # 跳过连接信息不完整的器件
        required_pins = {'Gate', 'Source', 'Body', 'Drain'}
        if not required_pins.issubset(conn1.keys()):
            continue

        # 判断器件1的类型（PMOS以PM开头，NMOS以NM开头）
        if not (dev1.startswith('PM') or dev1.startswith('NM')):
            continue
        dev1_type = 'PMOS' if dev1.startswith('PM') else 'NMOS'
        
        for j in range(i + 1, device_count):
            dev2 = devices[j]
            conn2 = device_connections[dev2]

            # 跳过连接信息不完整的器件
            if not required_pins.issubset(conn2.keys()):
                continue

            # 判断器件2的类型是否与器件1相同
            if not (dev2.startswith('PM') or dev2.startswith('NM')):
                continue
            dev2_type = 'PMOS' if dev2.startswith('PM') else 'NMOS'
            if dev1_type != dev2_type:
                continue

            # 检查连接是否满足差分对条件
            source_match = conn1['Source'] == conn2['Source']  # 源极连接到相同的节点
            body_match = conn1['Body'] == conn2['Body']  # 体极连接到相同的节点
            gate_diff = conn1['Gate'] != conn2['Gate']  # 栅极连接到不同的输入信号
            drain_match = conn1['Drain'] == conn2['Drain']  # 漏极连接到相同的输出节点

            # 如果满足差分对的条件，则认为这两个器件是差分对
            if source_match and body_match and gate_diff and drain_match:
                diff_pairs.append((dev1, dev2))
                diff_pairs_XX.append({
                    'diff_pair': (dev1, dev2),
                    'transistor_type': dev1_type,
                    'common_connections': {
                        'Source': conn1['Source'],
                        'Body': conn1['Body'],
                        'Drain': conn1['Drain']
                    },
                    'differential_inputs': {
                        'Gate_1': conn1['Gate'],
                        'Gate_2': conn2['Gate']
                    }
                })

    return diff_pairs_XX, diff_pairs



def main():
    # 1. 解析 graph_eda.txt 文件
    graph_file = os.path.join(OUTPUT_DIR["graph"], "graph_eda.txt")
    try:
        device_connections = parse_graph_file(graph_file)
        print(f"Successfully parsed connection information for {len(device_connections)} devices\n")
    except FileNotFoundError:
        print(f"Error: File {graph_file} not found")
        return
    except Exception as e:
        print(f"Error parsing file: {str(e)}")
        return

    # 2. 识别电流镜结构
    current_mirrors_XX, current_mirrors = identify_current_mirrors(device_connections)
    if not current_mirrors_XX:
        print("No simple current mirror structures identified")
        return

    # 3. 输出减少电流镜后器件的参数列表
    print("\nReduced parameter list for current mirror structures:")
    with open(os.path.join(OUTPUT_DIR["graph"], "instances.txt"), "r") as f:
        all_instances = [line.strip() for line in f.readlines()]
    
    # 从实例中移除电流镜
    reduced_instances_1 = [item for item in all_instances if item not in [cm[0] for cm in current_mirrors] and item not in [cm[1] for cm in current_mirrors]]
    
    with open(os.path.join(OUTPUT_DIR["reduce"], "reduced_instances_1.txt"), "w") as out_f:
        for item in reduced_instances_1:
            out_f.write(f"{item}\n")
    
    print("Reduced instance list after removing current mirrors written to reduced_instances_1.txt")

    # 4. 在减少电流镜后的实例基础上识别差分对
    diff_pairs_XX, diff_pairs = identify_diff_pairs(device_connections)
    if not diff_pairs_XX:
        print("No differential pairs identified")
        return

    # 5. 输出减少差分对后的参数列表
    reduced_instances_2 = [item for item in reduced_instances_1 if item not in [dp[0] for dp in diff_pairs] and item not in [dp[1] for dp in diff_pairs]]
    
    with open(os.path.join(OUTPUT_DIR["reduce"], "reduced_instances_2.txt"), "w") as out_f:
        for item in reduced_instances_2:
            out_f.write(f"{item}\n")
    
    print("Reduced instance list after removing differential pairs written to reduced_instances_2.txt")

    # 6. 将电流镜和差分对的结构关系保存到 mirror_pairs.txt 文件中
    with open(os.path.join(OUTPUT_DIR["reduce"], "mirror_pairs.txt"), "w") as f:
        for cm in current_mirrors:
            f.write(f"{cm[0]},{cm[1]}\n")
        for dp in diff_pairs:
            f.write(f"{dp[0]},{dp[1]}\n")
    
    print("Current mirror and differential pair relationships saved to mirror_pairs.txt")

if __name__ == "__main__":
    main()
