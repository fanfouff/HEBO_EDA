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

def generate_mapping(current_mirrors_XX):
    """
    generate current mirror structure mapping
    """
    mapping = {}
    for idx, cm in enumerate(current_mirrors_XX, 1):
        pair_key = f"Current_Mirror_{idx}"
        mapping[pair_key] = {
            'Reference_Tube': cm['reference_tube'],
            'Mirror_Tube': cm['mirror_tube'],
            'Transistor_Type': cm['transistor_type'],
            'Common_Gate_Node': cm['common_connections']['Gate'],
            'Common_Source_Node': cm['common_connections']['Source'],
            'Common_Body_Node': cm['common_connections']['Body']
        }
    return mapping

def main():
    # 1. parse the graph_eda.txt file
    graph_file = "./graph_eda.txt"
    try:
        device_connections = parse_graph_file(graph_file)
        print(f"Successfully parsed connection information for {len(device_connections)} devices\n")
    except FileNotFoundError:
        print(f"Error: File {graph_file} not found")
        return
    except Exception as e:
        print(f"Error parsing file: {str(e)}")
        return

    # 2. identify current mirror structures
    current_mirrors_XX, current_mirrors = identify_current_mirrors(device_connections)
    if not current_mirrors_XX:
        print("No simple current mirror structures identified")
        return

    # 3. generate mapping
    cm_mapping = generate_mapping(current_mirrors_XX)

    # 4. output results
    print("Identified simple current mirror structure mapping:")
    print("=" * 80)
    for cm_key, cm_info in cm_mapping.items():
        print(f"\n{cm_key}:")
        for key, value in cm_info.items():
            print(f"  {key}: {value}")
    print("\n" + "=" * 80)
    # 5. output the reduced parameter list
    print("\nReduced parameter list for current mirror structures:")
    with open("instances.txt","r") as f:
        all_instances = [line.strip() for line in f.readlines()]
    for cm_key, cm_info in cm_mapping.items():
        if cm_info['Mirror_Tube'] in all_instances:
            all_instances.remove(cm_info['Reference_Tube'])
    with open("reduced_instances.txt", "w") as out_f:
        for item in all_instances:
            out_f.write(f"{item}\n")
    print("all_instances:", all_instances)
    print("Reduced instance list written to reduced_instances.txt")
    with open("mirror_pairs.txt","w") as f:
        for cm in current_mirrors:
            f.write(f"{cm[0]},{cm[1]}\n")
    print("Current mirror pairs written to mirror_pairs.txt")

if __name__ == "__main__":
    main()