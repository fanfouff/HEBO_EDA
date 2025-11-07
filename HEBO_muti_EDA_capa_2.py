import numpy as np
import pandas as pd
import os
import logging
logger = logging.getLogger()
import sys
import csv
from typing import Dict, List, Tuple
import torch
import threading # 用于在文件名中添加线程/进程ID
from joblib import Parallel, delayed # <<< 导入并行库
import argparse
# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 拼接HEBO库的根目录（假设HEBO文件夹与当前脚本在同一级）
hebo_root = os.path.join(current_dir, 'HEBO')
# 将HEBO根目录添加到Python路径
sys.path.append(hebo_root)
from hebo.design_space import DesignSpace
from hebo.optimizers.bo import BO
from hebo.optimizers.general import GeneralBO
from optimization import SimulatePlatform
from optimization import read_parameters
from counter import get_next_run_number
logger = logging.getLogger()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = {
    "graph": os.path.join(BASE_DIR, "output/graphs"),
    "reduce": os.path.join(BASE_DIR, "output/reduced"),
    "results": os.path.join(BASE_DIR, "output/results"),
    "temp": os.path.join(BASE_DIR, "output/temp"),
    "base": os.path.join(BASE_DIR, "case1_extractcdfVal_0.txt") # eg. ./case1_extractcdfVal_0.txt
}
result_index = get_next_run_number() # 获取当前运行的唯一序号
all_result_y = os.path.join(OUTPUT_DIR["results"], f"results_{result_index}.csv")
all_result_x = os.path.join(OUTPUT_DIR["results"], f"params_{result_index}.csv")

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
    parser.add_argument('--param_file', required=True,help='Parameter file path')
    parser.add_argument('--best_param_file', required=True,help='Output directory path')
    parser.add_argument('--output_path_x', default=all_result_x,help='Output parameter file path')
    parser.add_argument('--output_path_y', default=all_result_y,help='Output result file path')
    # parser.add_argument('--output_file', required=True, help='Output file name',default = "output.log")

    # Optional parameters
    
    return parser.parse_args()
 
def get_graph():
    targets = []  # save instance identifiers
    with open(os.path.join(OUTPUT_DIR["base"]), "r") as f:
        for line in f:
            # Read each line and extract the part after the comma
            part = line.strip().split(",")[1].strip('"')
            # Read "NM" prefix and extract "NM10"
            inst_identifier = part.split("_")[0]  # 修复缩进：与上一行保持同一层级（循环内）
            targets.append(inst_identifier)
        # 注意：以下两行原代码可能缩进错误，需放在循环外（去重应在所有行读取完后执行）
        unique_inst_names = list(set(targets))  # 修复缩进：在for循环外（处理所有行后去重）

    with open(os.path.join(OUTPUT_DIR["graph"], "instances.txt"), "w") as out_f:
        for item in unique_inst_names:
            out_f.write(f"{item}\n")

    # Open design (ensure library, cell, and view are correct)
    cv = ae.dbOpenCV(lib="2025_EDA_case1", cell="OPA", view="schematic")
    # Write topology information to file
    with open(os.path.join(OUTPUT_DIR["graph"], "graph_eda.txt"), "w") as graph_f:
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
    print("topogy info have loaded to graph_eda.txt")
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

def extract_parameters() -> dict:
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
    with open(os.path.join(OUTPUT_DIR["reduce"], "reduced_instances.txt"), "r", encoding="utf-8") as f:
        for line in f:
            inst_name = line.strip()
            if inst_name:  # skip empty lines
                reduced_instances.append(inst_name)

    # 2. parse case1_extractcdfVal_0.txt and store all parameters in a temporary dictionary
    # Temporary dictionary format: {"instance_name_parameter_name": "parameter_value"}, e.g. {"NM7_l": "805n"}
    temp_params = {}
    with open(os.path.join(OUTPUT_DIR["base"]), "r", encoding="utf-8") as f: # eg. ./case1_extractcdfVal_0.txt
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
                    params_list.append({'name': key, 'type': 'int', 'lb': 1, 'ub': 50})
                elif param == 'l': # 晶体管 长度
                    # 范围: 0.13um - 20um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 0.13, 'ub': 20.0})
                elif param == 'fw': # 晶体管 宽度
                    # 范围: 0.15um - 50um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 0.15, 'ub': 50.0}) 
            # R
            elif inst.startswith('R'):
                if param == 'segW': # 电阻/电容 宽度
                    # 范围: 0.42um - 10um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 0.42, 'ub': 10.0})
                elif param == 'segL': # 电阻/电容 长度
                    # 范围: 5um - 100um 
                    params_list.append({'name': key, 'type': 'num', 'lb': 5.0, 'ub': 100.0})
                elif param == 'Segments':
                    # 范围: 1 - 100 (整数) 
                    params_list.append({'name': key, 'type': 'int', 'lb': 1, 'ub': 100})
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
                    params_list.append({'name': key, 'type': 'int', 'lb': 1, 'ub': 100})
            else:
                logger.warning(f"unknown parameter '{param}' (from {key}) will be skipped.")

    logger.info(f"succeeded build search space, a total of {len(params_list)} optimization variables.")
    return DesignSpace().parse(params_list)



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
        elif param_type == "seg":
            # 电阻Segment，整数，无单位
            param_dict[f"{inst_name}_{param_type}"] = str(int(round(param_value)))
        else:
            logging.warning(f"unkonwn param type：{param_type}，skip")
    return param_dict

def write_param_file(param_dict: Dict[str, str], output_path: str) -> None:
    """
    基于赛题初始参数模板，写入HEBO优化后的参数，生成临时参数文件
    输入：param_dict - 解析后的赛题参数，output_path - 临时参数文件路径
    """
    # 读取初始参数文件模板（保留非优化参数，仅替换优化变量）
    with open(os.path.join(OUTPUT_DIR["base"]), "r", encoding="utf-8") as f:
        base_lines = f.readlines()

    # 替换优化变量的值，保留其他参数（如固定偏置）
    # 为避免在模板中相同参数被多次写入（例如多角落/多条目模板），
    # 在替换时记录已写入的参数键，跳过重复写入。
    seen_params = set()

    # 读取镜像对参数列表,将reference参数映射到mirror参数
    with open(os.path.join(OUTPUT_DIR["reduce"], "mirror_pairs.txt"), "r") as mf:
        mirror_lines = mf.readlines()
    mirror_params = {}
    for ml in mirror_lines:
        parts = ml.strip().split(",")
        if len(parts) == 2:
            for key in ["m", "l", "w", "fw"]:
                parts_ref = f"{parts[0]}_{key}"
                parts_mir = f"{parts[1]}_{key}"
                mirror_params[parts_mir] = parts_ref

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
                # 构造新的参数行，替换值
                new_line = f'{param_type},{param_key},{param_dict[param_key]}\n'
                f.write(new_line)
                seen_params.add(param_key)
            else:
                f.write(raw_line + "\n")
    print(f"Generated temporary parameter file: {output_path}")
    logging.info(f"temp file generate：{output_path}")

def reduce_param():
    # 1. parse the graph_eda.txt file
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

    # 2. identify current mirror structures
    current_mirrors_XX, current_mirrors = identify_current_mirrors(device_connections)
    if not current_mirrors_XX:
        print("No simple current mirror structures identified")
        return
   # 3. output the reduced parameter list
    print("\nReduced parameter list for current mirror structures:")
    with open(os.path.join(OUTPUT_DIR["graph"], "instances.txt"), "r") as f:
        all_instances = [line.strip() for line in f.readlines()]
    with open(os.path.join(OUTPUT_DIR["reduce"], "reduced_instances.txt"), "w") as out_f:
        for item in all_instances:
            out_f.write(f"{item}\n")
    print("all_instances:", all_instances)
    print("Reduced instance list written to reduced_instances.txt")
    print("reduce from total",len(all_instances),"to",len(all_instances)-len(current_mirrors))
    with open(os.path.join(OUTPUT_DIR["reduce"], "mirror_pairs.txt"), "w") as f:
        for cm in current_mirrors:
            f.write(f"{cm[0]},{cm[1]}\n")
    print("Current mirror pairs written to mirror_pairs.txt")
# --- Objective Function ---
def calculate_area(param_series: pd.Series) -> float:
    """
    Calculates the preliminary area based on the parameters in a Series
    according to the competition formula. 
    Input: param_series - A pandas Series with parameter names as index and numerical values.
    Output: float - Calculated total area.
    """
    total_area = 0.0
    instance_params = param_series.to_dict() # Convert Series to dict for easier lookup
    instances = set(key.split('_')[0] for key in instance_params.keys())

    for inst in instances:
        try:
            # Fetch parameters safely, defaulting to values that result in 0 area if missing
            l = instance_params.get(f"{inst}_l", 0.0)
            fw = instance_params.get(f"{inst}_fw", 0.0)
            # Use 'w' if 'fw' is missing, following original code's build_design_space logic
            if fw == 0.0:
                w_param = instance_params.get(f"{inst}_w", 0.0)
                if w_param > 0.0:
                    # Decide on precedence or log warning. Let's assume 'fw' takes precedence if both exist,
                    # but use 'w' if 'fw' is absent. The design space should ideally only include one.
                    # For area calculation, PDF uses 'fw' for transistors  but 'W' for R/C.
                    # Let's prioritize 'fw' for transistors and assume 'segW'/'w' might be used for R/C.
                    # This calculation might need refinement based on exact parameter naming in the space.
                    # For now, stick to PDF formula which uses 'fw' for transistor area calculation part.
                    # If 'fw' isn't there, the transistor area contribution using this formula will be 0.
                    pass # Keep fw=0.0 if not found

            m = instance_params.get(f"{inst}_m", 1) # Default multiplier to 1 if not specified
            # Parameters for R/C area (assuming segW and segL based on user code)
            segW = instance_params.get(f"{inst}_segW", 0.0)
            segL = instance_params.get(f"{inst}_segL", 0.0)


            # Determine device type based on prefix (common convention)
            if inst.startswith('N') or inst.startswith('P'): # Transistor 
                 # PDF formula: fw * L * m * 1.5
                 # Ensure m is treated as int
                area = fw * l * int(m) * 1.5
                total_area += area
                # if area > 0: logger.debug(f"Area - Transistor {inst}: fw={fw}, l={l}, m={int(m)} -> area_part={area}")

            elif inst.startswith('R'): # Resistor 
                # PDF formula: W * L * 2. Assuming W=segW, L=segL here.
                area = segW * segL * 2
                total_area += area
                # if area > 0: logger.debug(f"Area - Resistor {inst}: segW={segW}, segL={segL} -> area_part={area}")

            elif inst.startswith('C'): # Capacitor 
                # PDF formula: W * L * 1. Assuming W=segW, L=segL here.
                area = segW * segL * 1
                total_area += area
                # if area > 0: logger.debug(f"Area - Capacitor {inst}: segW={segW}, segL={segL} -> area_part={area}")
            # else: # Ignore other instance types for area calculation
                 # logger.debug(f"Skipping area calculation for instance type: {inst}")

        except Exception as e:
            logger.error(f"Error calculating area for instance {inst} with params {instance_params}: {e}")
            # Continue calculation for other instances

    logger.debug(f"Calculated total area: {total_area}")
    return total_area

def evaluate_single_point(param_series_tuple: Tuple[int, pd.Series]) -> List[float]:
    """
    一个辅助函数，用于评估 HEBO 建议的 *单个* 参数点。
    (已修改：增加了参数四舍五入)
    """
    index, param_series_original = param_series_tuple # 获取原始参数

    # --- 新增：对参数值进行四舍五入 ---
    rounded_values = {}
    for key, value in param_series_original.items():
        if isinstance(value, float):
            param_type = key.split('_')[-1]
            # 'num' 类型的参数保留两位小数
            if param_type in ['l', 'w', 'fw', 'segW', 'segL']:
                rounded_values[key] = round(value, 2)
            # 'int' 类型的参数四舍五入到整数
            elif param_type in ['m', 'seg']:
                rounded_values[key] = round(value) # 四舍五入到整数
            else:
                rounded_values[key] = value # 其他 float 类型 (如果有的话) 保留原样
        else:
            rounded_values[key] = value # 保持原样 (已经是 int 或其他)
    
    # 使用四舍五入后的值进行后续所有操作
    param_series = pd.Series(rounded_values, name=param_series_original.name)
    # --- 四舍五入结束 ---

    current_pid = os.getpid()
    current_tid = threading.get_ident() # 获取进程/线程ID，用于创建唯一文件名
    temp_param_file = None # 确保在 finally 中可访问

    try:
        # 日志将打印四舍五入后的参数
        logger.info(f"Evaluating (Index {index}, PID {current_pid}) Params: {param_series.to_dict()}")

        # --- 为此进程创建本地的仿真器实例 ---
        # 注意：在串行中，PID 和 TID 每次都是一样的
        local_output_path = f"./output_hebo_pid{current_pid}_tid{current_tid}"
        if not os.path.exists(local_output_path):
            os.makedirs(local_output_path, exist_ok=True)
            
        sim_platform_local = SimulatePlatform(
            ae_lib="2025_EDA_case1",
            ae_cell="OPA",
            ae_view="schematic",
            mde_cell="OPA_loopgain",
            mde_view="spe_state1_Corner",
            output_path="./case1_results",
            output_file="output.log")
        # --- 本地实例创建完毕 ---

        # 1. 计算面积 (使用四舍五入后的 param_series)
        area = calculate_area(param_series)
        if not np.isfinite(area):
            logger.warning(f"Area calculation failed (Index {index}). Setting penalty.")
            area = 1e10

        # 2. 准备参数文件 (使用四舍五入后的 param_series)
        param_dict_for_file = parse_hebo_params(param_series.to_frame().T)

        # 3. 写入唯一的临时参数文件
        # TODO : 将参数文件名与输出结果名一一对应，用于之后warm start，将param_dict_for_file写入唯一文件
        temp_param_file = os.path.join(OUTPUT_DIR["temp"], f"temp_params_pid{current_pid}_tid{current_tid}_index{index}.txt")
        write_param_file(param_dict_for_file, temp_param_file)

        if not os.path.exists(temp_param_file):
            logger.error(f"Failed to create temp file: {temp_param_file}")
            raise IOError("Temp file creation failed")

        # 4. 读取参数
        parameters_for_sim = read_parameters(temp_param_file, dummy_devices=[])

        # 5. 运行仿真 (使用本地实例)
        sim_platform_local.only_set_params(parameters_for_sim)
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
        result_scores_for_file = [ugb, pm, gm, dc_gain, i_opa]

        with open(all_result_y, "a") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([f"Index_{index}"])
            writer.writerow(['UGB', 'total_area', 'Phase_Margin', 'Gain_Margin', 'Gain_db', 'I_OPA'])
            writer.writerow(result_scores_for_file)
            writer.writerow([]) # 空行分隔
        logger.info(f"Saved detailed results to {all_result_y}")

        if not all(np.isfinite([ugb, pm, gm, dc_gain, i_opa])):
            logger.warning(f"Non-finite score(s) detected (Index {index}).")
            raise ValueError("Non-finite simulation score")
        # 保存参数到文件
        with open(all_result_x,"a") as csvfile:
            writer = csv.writer(csvfile) # eg. params_index.csv
            writer.writerow([f"Index_{index}"]) 
            writer.writerow(param_series.index)
            writer.writerow(param_series.values)
            writer.writerow([]) # 空行分隔
            
        logger.info(f"Saved parameters to {all_result_x}")
        # 7. 计算 HEBO 目标和约束
        obj1 = -ugb       # 最小化 -UGB (即最大化 UGB)
        obj2 = area       # 最小化 Area
        c1 = 50.0 - pm    # PM >= 50  -> 50 - PM <= 0
        c2 = gm + 10.0    # GM <= -10 -> GM + 10 <= 0
        c3 = 80.0 - dc_gain # DCGain > 80 -> 80 - DCGain <= 0
        c4 = i_opa - 3.0  # IOPA <= 3mA -> IOPA - 3 <= 0

        return [obj1, obj2, c1, c2, c3, c4]

    except Exception as e:
        logger.error(f"Error evaluating (Index {index}): {e}. Appending penalties.")
        # 返回惩罚值 [obj1, obj2, c1, c2, c3, c4]
        return [1e10, 1e10, 1e6, 1e6, 1e6, 1e6] # 高目标值，正约束（不满足）
    
    finally:
        # 8. 清理临时文件
        if temp_param_file and os.path.exists(temp_param_file):
            try:
                os.remove(temp_param_file)
            except OSError as e:
                logger.warning(f"Could not remove temp file {temp_param_file}: {e}")

def obj(params_df: pd.DataFrame) -> np.ndarray:
    """
    HEBO 的目标函数 (已修改：串行版本)。
    一个一个地循环评估 HEBO 建议的参数点。
    注意：参数四舍五入在 evaluate_single_point 内部完成。
    """
    
    logger.info(f"Evaluating {params_df.shape[0]} suggestions in serial (one by one)...")
    
    results = []
    
    # 迭代 DataFrame 的每一行 (每个建议)
    # params_df.iterrows() 会生成 (index, row_Series) 元组
    for item in params_df.iterrows():
        # item 就是 'evaluate_single_point' 期望的 (index, row_Series) 元组
        # 依次调用评估函数
        result_list = evaluate_single_point(item) # eg. [obj1, obj2, c1, c2, c3, c4]
        results.append(result_list)
    
    logger.info("All simulation jobs for this iteration completed.")
    
    # 将结果列表转换为 numpy 数组
    results_array = np.array(results)
    return results_array

import time # <<< 确保导入 time
from pymoo.util.dominator import Dominator # <<< 确保导入 Dominator
def dict_to_panda(param_dicts: List[Dict]) -> pd.DataFrame:
    """
    Convert a list of parameter dictionaries to a pandas DataFrame.
    Input: param_dicts - List of parameter dictionaries
    Output: param_df - DataFrame with parameters as columns
    """
    param_df = pd.DataFrame(param_dicts) # eg. param:dicts: [{"NM7_m": 10, "NM7_l": 0.8, "NM7_fw": 2.5}, ...] 
    return param_df # eg. columns: ["NM7_m", "NM7_l", "NM7_fw"], rows: samples
def main():
    try:
        args = parse_arguments()
        # 初始化目录结构
        if not os.path.isdor(args.output_path_x):
            # 确保输出目录存在
            for dir_path in OUTPUT_DIR.values():
                if dir_path != OUTPUT_DIR["base"]:
                    os.makedirs(dir_path, exist_ok=True)
        # 得到连接关系文件
        if not os.path.exists(os.path.join(OUTPUT_DIR["graph"], "graph_eda.txt")):
            get_graph()

        # 得到减少参数文件
        if not os.path.exists(os.path.join(OUTPUT_DIR["reduce"], "reduced_params.txt")):
            reduce_param()


        # 1. 提取初始参数以构建空间
        initial_params_num = extract_parameters()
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
            'num_epochs': 100,
            'num_restarts': 5   
        }
        
        opt = GeneralBO(
            space=design_space, 
            num_obj=num_obj, 
            num_constr=num_constr, 
            model_config=opt_config
        )

        # -----------------------------------------------------------------
        # (新增) 5. 初始设计 (Warm-up) 阶段
        # -----------------------------------------------------------------
        n_init = 1  # 定义初始随机采样点的数量 (可以调整)
        
        logger.info(f"--- Starting Initial Design (Random Sampling) ---")
        logger.info(f"Sampling {n_init} initial points...")
        
        # 5a. 随机采样
        #init_x = design_space.sample(n_init)
        flat_params_dict = {}
        for inst, params in initial_params_num.items():
            for param, value in params.items():
                key = f"{inst}_{param}"
                flat_params_dict[key] = value
        initial_params_num = [flat_params_dict]  # eg. [{"NM7_m": 10, "NM7_l": 0.8, "NM7_fw": 2.5}, ...]
        init_x = dict_to_panda(initial_params_num) # eg
        
        # 5b. 评估这些点 (这将使用你现有的并行 obj 函数)
        init_y = obj(init_x)
        
        # 5c. 将初始数据 "喂" 给优化器
        opt.observe(init_x, init_y)
        # -----------------------------------------------------------------

        # 6. 定义优化循环参数
        num_iterations = 20       # 智能优化的迭代次数
        suggestions_per_iter = 3  # 每次迭代“建议”多少个点 (并行评估)
        
        logger.info(f"Iterations: {num_iterations}, Suggestions per iteration: {suggestions_per_iter}")
        # 总评估次数 = n_init + (num_iterations * suggestions_per_iter)
        logger.info(f"Total simulations to run: {n_init + num_iterations * suggestions_per_iter}")

        start_time = time.time()

        # 7. 运行 BO 智能循环
        for i in range(num_iterations):
            logger.info(f"--- BO Iteration {i+1}/{num_iterations} ---")

            # 7a. 获取建议 (基于已有的 n_init 个点)
            rec_df = opt.suggest(n_suggestions=suggestions_per_iter)
            
            # 7b. 评估建议
            eval_results = obj(rec_df)
            
            # 7c. 将结果“喂”回给优化器
            opt.observe(rec_df, eval_results)
            
            # (可选) 打印当前最佳结果
            if opt.y is not None and len(opt.y) > 0:
                y_data = opt.y
                all_constraint = y_data[:, num_obj:] # 约束部分
                constraint_to_check = all_constraint[:,[0,1,3,4,5]] <= 0 # 约束满足矩阵
                feasible_mask = (constraint_to_check <= 0).all(axis=1)
                
                if feasible_mask.any():
                    feasible_points = y_data[feasible_mask][:, :num_obj]
                    dom_matrix = Dominator().calc_domination_matrix(feasible_points, None)
                    is_optimal = (dom_matrix >= 0).all(axis = 1)
                    pareto_front = feasible_points[is_optimal]
                    
                    min_obj1 = pareto_front[:, 0].min() # 最佳 -UGB
                    min_obj2 = pareto_front[:, 1].min() # 最佳 Area
                    logger.info(f"Iteration {i+1} Best Feasible: UGB = {-min_obj1:.2e}, Area = {min_obj2:.2f}")
                else:
                    logger.info(f"Iteration {i+1}: No feasible points found yet.")

        end_time = time.time()
        logger.info(f"--- Optimization Finished ---")
        print(f"Total optimization time (BO loop only): {end_time - start_time:.2f} seconds")

        # 8. 提取并保存最终的帕累托前沿
        if opt.y is not None and len(opt.y) > 0:
            y_data = opt.y
            x_data = opt.X # 对应的参数
            all_constraint = y_data[:, num_obj:] # 约束部分
            constraint_to_check = all_constraint[:,[0,1,3,4,5]] <= 0 # 约束满足矩阵
            feasible_mask = (constraint_to_check <= 0).all(axis=1)
            #feasible_mask = (y_data[:, num_obj:] <= 0).all(axis=1) # eg. [True, False, ...]
            
            if feasible_mask.any():
                feasible_x_df = x_data[feasible_mask]
                feasible_y = y_data[feasible_mask]

                dom_matrix = Dominator().calc_domination_matrix(feasible_y[:, :num_obj], None)
                is_optimal = (dom_matrix >= 0).all(axis = 1)
                
                final_pareto_x_df = feasible_x_df.iloc[is_optimal]
                final_pareto_y = feasible_y[is_optimal]

                logger.info(f"Found {len(final_pareto_y)} total feasible Pareto optimal points.")
                
                results_df = final_pareto_x_df.copy()
                results_df['obj_neg_UGB'] = final_pareto_y[:, 0]
                results_df['obj_Area'] = final_pareto_y[:, 1]
                results_df['const_PM_margin'] = final_pareto_y[:, 2] 
                results_df['const_GM_margin'] = final_pareto_y[:, 3] 
                results_df['const_DCGain_margin'] = final_pareto_y[:, 4]
                results_df['const_IOPA_margin'] = final_pareto_y[:, 5]

                results_filename = os.path.join(args.best_param_file, "hebo_pareto_results.csv")
                results_df.to_csv(results_filename, index=False)
                logger.info(f"Saved final Pareto results to {results_filename}")

            else:
                logger.warning("Optimization finished, but no feasible solutions were found.")
    except Exception as e:
        logger.error(f"Error during initial design phase: {e}")
        return
if __name__ == "__main__":
    main()