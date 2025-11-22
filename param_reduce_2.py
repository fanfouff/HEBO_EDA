import os
from config import OUTPUT_DIR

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


def main():
    # 1️⃣ 读取电路连接信息
    graph_file = os.path.join(OUTPUT_DIR["graph"], "graph_eda_2.txt")
    device_connections = parse_graph_file(graph_file)
    print(f"✅ Parsed {len(device_connections)} devices from graph_eda.txt")

    # 2️⃣ 识别电流镜结构
    current_mirrors_XX, current_mirrors = identify_current_mirrors(device_connections)
    print(f"✅ Found {len(current_mirrors)} current mirror pairs")

    # 3️⃣ 读取原始实例列表
    instance_file = os.path.join(OUTPUT_DIR["graph"], "instances.txt")
    with open(instance_file, "r") as f:
        all_instances = [line.strip() for line in f.readlines() if line.strip()]

    # 4️⃣ 提取镜像管名称（要删除）
    mirror_tubes = {cm['mirror_tube'] for cm in current_mirrors_XX}
    ref_tubes = {cm['reference_tube'] for cm in current_mirrors_XX}

    # 实际去除镜像管
    reduced_instances = [inst for inst in all_instances if inst not in mirror_tubes]

    # 5️⃣ 输出减少结果
    reduce_dir = OUTPUT_DIR["reduce"]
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


if __name__ == "__main__":
    main()
