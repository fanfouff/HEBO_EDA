# 实现并行evaluation的HEBO多目标优化主程序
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
from pymoo.util.dominator import Dominator # <<< 确保导入 Dominator
from typing import Dict, List, Tuple
import torch
import shutil  # <-- 1. 新增：用于清理临时仿真目录
import argparse # <-- 2. 新增：用于类型提示
import threading # 用于在文件名中添加线程/进程ID
from joblib import Parallel, delayed # <<< 导入并行库
from utils import monitor_processes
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
        logging.DEBUG: grey + base_format + reset,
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
def param_reduce(args):
    # 1. parse the graph_eda.txt file
    graph_file = os.path.join(OUTPUT_MUTI_DIR["graph"], "graph_eda.txt")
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
    with open(os.path.join(OUTPUT_MUTI_DIR["graph"], "instances.txt"), "r") as f:
        all_instances = [line.strip() for line in f.readlines()]
    with open(os.path.join(OUTPUT_MUTI_DIR["reduce"], "reduced_instances.txt"), "w") as out_f:
        for item in all_instances:
            out_f.write(f"{item}\n")
    print("all_instances:", all_instances)
    print("Reduced instance list written to reduced_instances.txt")
    print("reduce from total",len(all_instances),"to",len(all_instances)-len(current_mirrors))
    with open(os.path.join(OUTPUT_MUTI_DIR["reduce"], "mirror_pairs.txt"), "w") as f:
        for cm in current_mirrors:
            f.write(f"{cm[0]},{cm[1]}\n")
    print("Current mirror pairs written to mirror_pairs.txt")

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
    parser.add_argument('--iter', type=int, help='Number of optimization iterations',default=20,)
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
                elif param == 'Segments':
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
        elif param_type == "seg":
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
            for key in ["m", "l", "w", "fw"]:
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
                # 构造新的参数行，替换值
                new_line = f'{param_type},{param_key},{param_dict[param_key]}\n'
                f.write(new_line)
                seen_params.add(param_key)
            else:
                f.write(raw_line + "\n")
    print(f"Generated temporary parameter file: {output_path}")
    logging.info(f"temp file generate：{output_path}")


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

def evaluate_single_point(task_id,param_dataframe ,args:argparse.Namespace, status_queue) -> Tuple[List[float], Dict]:
    """
    一个辅助函数，用于评估 HEBO 建议的 *单个* 参数点。
    (已修改：返回 (hebo_results, log_dict) 以实现并行安全)
    """
    print(f"Child process {task_id} started: [PID={multiprocessing.current_process().pid}]")
    # Prepare empty params_dict and Defensive check: if an empty DataFrame was passed (e.g. requested more
    # processes than suggestions), return penalty results immediately to avoid
    # IndexError when accessing .index[0] or .iloc[0].
    params_dict = {}
    if param_dataframe is None or param_dataframe.empty:
        logger.error(f"Empty parameter DataFrame received by evaluate_single_point (task_id={task_id}). Returning penalties.")
        hebo_penalties = [1, 1e10, 1e3, 1e3, 1e3, 1e3]
        
        # Report back via status_queue so the parent process can collect results
        try:
            status_queue.put((task_id, "ERROR", f"{hebo_penalties}"))
        except Exception:
            pass
        return hebo_penalties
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
            elif param_type in ['m', 'seg']:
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

        # 1. 计算面积
        area = calculate_area(param_series)
        if not np.isfinite(area):
            logger.warning(f"Area calculation failed (Index {index}). Setting penalty.")
            area = 1e10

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
            pm = -1e6       # (使得 50.0 - pm 约束值变得极大)
            gm = 1e6        # (使得 gm + 10.0 约束值变得极大)
            dc_gain = -1e6  # (使得 80.0 - dc_gain 约束值变得极大)
            i_opa = 1e6     # (使得 i_opa - 3.0 约束值变得极大)

        # --- (删除) CSV 写入代码 (已移至 write_log_to_csv) ---
        
        # 7. 计算 HEBO 目标和约束
        obj1 = -ugb 
        obj2 = area
        c1 = 50.0 - pm
        c2 = gm + 10.0
        c3 = 80.0 - dc_gain
        c4 = i_opa - 3.0
        hebo_results = [obj1, obj2, c1, c2, c3, c4]
        status_queue.put((task_id, "ALIVE", hebo_results)) # 将结果放入队列 eg. (task_id, "ALIVE", "[-1.2e+09, 1500.0, -10.0, 5.0, -20.0, 0.5]")
 

    
    finally:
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

def evaluate_multiple_points(param_df: pd.DataFrame, origin_args: argparse.Namespace) -> Tuple[np.ndarray, List[Dict]]:
    """
    Evaluate multiple parameter points in parallel using joblib.
    Input: param_df - DataFrame of HEBO suggested parameters
    Output: results_array - numpy array of shape (num_suggestions, num_objectives + num_constraints)
            log_dicts - list of log dictionaries for each evaluation
    Note: Parameter rounding is handled inside evaluate_single_point.
    """
    
    # logger.info(f"Evaluating {param_df.shape[0]} suggestions in parallel...")
    
    # --- 修正开始 ---
    # 1. 创建两个列表分别存储 HEBO 结果
    hebo_results_list = []
    # --- 修正结束 ---
    results_dict = {}
    num_tasks_started = param_df.shape[0] # 您启动的任务总数

    status_queue = multiprocessing.Queue()
        # Create child processes with different configurations
    processes = []
    for i in range(param_df.shape[0]):
        # copy args
        copy_args = copy.deepcopy(origin_args)

        # copy lib
        copy_args.ae_lib = copy_args.ae_lib + f"_task{i}"
        # ae.aeCopyLib(origin_args.ae_lib, copy_args.ae_lib)
        # Only create a task if the corresponding row exists. If the requested
        # number of processes is greater than the number of suggestions,
        # param_df.iloc[i:i+1] will be empty — avoid starting a process in that case.
        if i >= param_df.shape[0]:
            logger.debug(f"Skipping worker {i}: no corresponding suggestion row (param_df has {param_df.shape[0]} rows)")
            continue
        param = param_df.iloc[i:i+1].copy()
        p = multiprocessing.Process(
            target=evaluate_single_point,
            args=(i, param, copy_args, status_queue),
            name=f"Worker-{i}"
        )
        processes.append(p)
        p.start()
        print(f"\n\n======== Started task {i} ========")
    
    success = monitor_processes(processes, status_queue)
                
      # 2. (修改) 修改队列处理逻辑
    collected_count = 0
    
    # 持续从队列读取，直到收集到所有已启动任务的结果
    while collected_count < num_tasks_started:
        try:
            # 使用带超时的 get，以防万一有进程崩溃未放入结果
            # 注意：monitor_processes 应该已确保进程结束，但安全起见
            item = status_queue.get(timeout=10.0) 
            
            if len(item) != 3:
                logger.warning(f"Invalid queue item format: {item}")
                continue
                
            task_id, status, hebo_results = item
            
            # 3. (关键) 按 task_id 存入字典
            if task_id not in results_dict:
                results_dict[task_id] = hebo_results
                collected_count += 1
                logger.info(f"Main process received result from Task {task_id} (Status: {status}). Collected {collected_count}/{num_tasks_started}.")
            else:
                 logger.warning(f"Received duplicate result for Task {task_id}. Ignoring.")

        except Exception as e: # 比如 queue.Empty (超时)
            logger.error(f"Failed to process queue item or timed out waiting: {e}")
            logger.warning(f"Only collected {collected_count} out of {num_tasks_started} results.")
            break # 退出循环，避免卡死

    # 4. (关键) 按 task_id 顺序 (0, 1, 2...) 重建列表
    ordered_results_list = []
    for i in range(num_tasks_started):
        if i in results_dict:
            ordered_results_list.append(results_dict[i])
        else:
            # 如果某个任务失败了，必须填充一个“惩罚”结果，以保持数组形状一致
            logger.error(f"Missing result for Task {i}! Appending penalty values.")
            # 您的标准惩罚值 [obj1, obj2, c1, c2, c3, c4]
            penalty = [1e10, 1e10, 1e3, 1e3, 1e3, 1e3] 
            ordered_results_list.append(penalty)

    # 5. 返回按 Task ID 顺序排列的Numpy数组
    return np.array(ordered_results_list)
    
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
def obj(param_df: pd.DataFrame, args: argparse.Namespace) -> Tuple[np.ndarray, List[Dict]]:
    """
    Objective function for HEBO optimization.
    Input: param_df - DataFrame of HEBO suggested parameters
    Output: results_array - numpy array of shape (num_suggestions, num_objectives + num_constraints)
            log_dicts - list of log dictionaries for each evaluation
    """
    num_suggestions = param_df.shape[0] # Number of suggested points
    results_array = np.zeros((num_suggestions, 6)) # 2 objectives + 4 constraints
        # Evaluate in parallel
    results_array = evaluate_multiple_points(param_df, args)

    return results_array
# write result(shape (suggestions_per_iter, 6),type: np.ndarray) to all_result_y.csv
def save_results(results: np.ndarray, file_path: str, index_name: str = "index") -> None:
    """
    Save the results array to a txt file.eg. all_result_y.txt
    Input: results - numpy array of shape (num_suggestions, 6)
           file_path - path to the output txt file
    6 columns: ["UGB","Area","PM","GM","DCGain","IOPA"]
    """
    df = pd.DataFrame(results,columns=["UGB","Area","PM","GM","DCGain","IOPA"]) # Convert to DataFrame,eg.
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
def load_and_save_best_results(all_result_y_path: str, all_result_x_path: str, args) -> None:
    """
    从 save_results/save_param 生成的 txt 读取已保存的结果和对应参数，
    找到可行点的 Pareto 前沿并把其中一个“最佳”参数写入 best_param_file（使用 write_param_file）。
    返回 True 表示成功写入，False 表示未找到可行解或发生错误。
    假设 y 文件列顺序：["UGB","Area","PM","GM","DCGain","IOPA"]
    其中这些列其实是 hebo 返回的 [obj1, obj2, c1, c2, c3, c4]（与 run_muti_bo 中一致）。
    可行性判断：PM<=0, GM<=0, IOPA<=0 （对应 c1,c2,c4 <= 0）
    """
    try:
        # 读取所有结果和参数
        y_df = pd.read_csv(all_result_y_path) 
        x_df = pd.read_csv(all_result_x_path)
        if y_df.shape[0] == 0 or x_df.shape[0] == 0:
            logger.warning("No rows in results/params files.")
            return False
        # align lengths (use min to be safe)
        n = min(len(y_df), len(x_df))
        y = y_df.iloc[:n].values  # shape (n,6)
        x = x_df.iloc[:n].reset_index(drop=True)

        # 找到可行解
        feasible_mask = (y_df.iloc[:,2]<= 0) & (y_df.iloc[:,3]<= 0) & (y_df.iloc[:,5]<= 0) # PM>=50, GM>=10, IOPA<=3
        if not feasible_mask.any():
            logger.warning("No feasible points found in saved results.")
            return False

        feasible_points = y[feasible_mask][:, :2]

        dom_matrix = Dominator().calc_domination_matrix(feasible_points, None) # eg.use to find pareto front,value eg. [[ 0, -1,  1],
        is_optimal = (dom_matrix >= 0).all(axis=1)
        if not is_optimal.any():
            logger.warning("No Pareto-optimal point identified among feasible points.")
            return False

        pareto_pts = feasible_points[is_optimal] # eg. shape (m,2) type: np.ndarray
        #从pareto_pte计算ugb分数和area分数并根据总分数来得到最佳点，
        # ugb_score = min((scores['UGB'] / args.ugb_base * 15.0), 15.0)， self.area_score = min((args.area_base / scores['Total_Area'] * 25.0), 25.0)
        ugb_scores = np.minimum(( -pareto_pts[:,0] / args.ugb_base * 15.0), 15.0)
        area_scores = np.minimum(( args.area_base / pareto_pts[:,1] * 25.0), 25.0)
        total_scores = ugb_scores + area_scores
        # 找到总分数最高的点
        best_index = np.argmax(total_scores)
        best_pareto_point = pareto_pts[best_index] # eg. shape (2,) type: np.ndarray

        # choose one best by the same heuristic used earlier: min obj1 then min obj2
        min_obj1 = best_pareto_point[0]
        min_obj2 = best_pareto_point[1]
        # 当UGB接近90000000且Area接近7000时,I_OPA接近2将args.break_iter设为True
        convergence = ((y_df.iloc[:,0]<args.convergence_value[0]) & 
            (y_df.iloc[:,1]<args.convergence_value[1]) & 
            (y_df.iloc[:,5]>args.convergence_value[5]))
        convergence_2 = (y_df.iloc[:,4]<0) 
        if convergence.all():
            args.break_iter = True
        elif convergence_2.all():
            args.break_iter = True
        # map back to original index in y/x
        feasible_indices = np.where(feasible_mask)[0]
        optimal_feasible_indices = feasible_indices[np.where(is_optimal)[0]]

        # try exact match first (with tolerance)
        tol = 1e-9
        match_idx = None
        for oi in optimal_feasible_indices:
            if (np.isclose(y[oi, 0], min_obj1, atol=tol) and np.isclose(y[oi, 1], min_obj2, atol=tol)):
                match_idx = oi
                break
        if match_idx is None:
            # fallback to first optimal feasible index
            match_idx = int(optimal_feasible_indices[0])

        best_params_series = x.iloc[match_idx] # eg. NM7_m, NM7_l, NM7_fw, ...
        best_result_series = y[match_idx] # eg. UGB, Area, PM, GM, DCGain, IOPA
        # 将best_result_series转化为原来的数值形式
        
        best_result_series_converted = pd.Series({ 
            "UGB": -best_result_series[0],
            "Area": best_result_series[1],
            "PM": 50-best_result_series[2],
            "GM": -10+best_result_series[3],
            "DCGain": 80-best_result_series[4],
            "IOPA": 3+best_result_series[5]
        }) # eg. {"UGB": 1.2e9, "Area": 1500.0, "PM": 60.0, "GM": 15.0, "DCGain": 85.0, "IOPA": 2.5}
        # 写入 best_result_file
         # eg. best_param.txt -> best_param_result.txt
        with open(args.best_result_file, "w", encoding="utf-8") as f:
            for key, value in best_result_series_converted.items():
                f.write(f"{key}: {value}\n")
        logger.info(f"Saved best results (row={match_idx}) to {args.best_result_file}")
        # parse_hebo_params expects a one-row DataFrame
        best_params_dict = parse_hebo_params(best_params_series.to_frame().T) # EG. {"NM7_m": "10", "NM7_l": "0.8", "NM7_fw": "2.5", ...}
         
        write_param_file(best_params_dict, args.best_param_file,args)
        logger.info(f"Saved best parameters (row={match_idx}) to {args.best_param_file}")
        return True

    except Exception as e:
        logger.error(f"----------------------------Failed to load/save best params: {e}---------------------------------------------------")
        return False
def run_muti_bo(args: argparse.Namespace):
    """
    运行多进程 HEBO 优化主循环。
    1. 提取初始参数构建设计空间
    2. 配置 HEBO 优化器
    3. 初始设计 (Warm-up) 阶段
    4. 运行 BO 智能循环
    5. 提取并保存最终的帕累托前沿
    6. 日志记录和结果保存
    7. 并行评估支持
    8. 错误处理和鲁棒性增强
    9. 可配置的并行作业数
    10. 独立的仿真实例以避免冲突
    """
    result_index = get_next_run_number() 
    all_result_y_path = os.path.join(OUTPUT_MUTI_DIR["results"], f"results_{result_index}.csv")
    all_result_x_path = os.path.join(OUTPUT_MUTI_DIR["results"], f"params_{result_index}.csv")
    try:
        # 1. 提取初始参数以构建空间
        initial_params_num = extract_parameters(args) # eg. {'NM7': {'m': 10, 'l': 0.8, 'fw': 2.5}, ...}
        if not initial_params_num:
            logger.error("Failed to extract initial parameters.")
            return
        logger.info(f"Extracted {len(initial_params_num)} instances for optimization.")

        # 2. 构建设计空间
        design_space = build_design_space(initial_params_num) # 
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
                'num_epochs': 100, # 训练轮数
                'num_restarts': 5, # 重启次数
                'pred_likelihood': 'Gaussian', # 预测似然
                'kernel':{
                    'name': 'rbf', # 核函数类型
                    'lengthscale': 0.15, # 核函数参数
                    'variance': 0.4, # 核函数参数
                    'ard': True # 自动相关检测
                } # 核函数配置
            },
            'acq_config': {
                'acq_name':'GeneralAcq', # 采集函数类型
                'kappa':0.3, # 采集函数参数
                'c_kappa':0.05,
                'use_noise':False
            }, # 获取采集函数配置
            'trust_region': {
                'initial_scale': 0.15,
                'min_scale': 0.05,
                'decay_rate': 0.95,
            },  # 信赖域配置
            'evo_pop':100,
            'evo_iters':100 # 进化算法配置
        }    
        opt = GeneralBO(
            space=design_space, 
            num_obj=num_obj, 
            num_constr=num_constr, 
            model_config=opt_config          
        )

        # 5. 初始设计 (Warm-up) 阶段
        n_init = args.init_num  # 初始采样点数
        # -----------------------------------------------------------------
         # 5a. 生成初始采样点 (随机采样)
        logger.info(f"--- Starting Initial Design (Random Sampling) ---")
        logger.info(f"Sampling {n_init} initial points...")
        flat_params_dict = {}
        for inst, params in initial_params_num.items():
            for param, value in params.items():
                key = f"{inst}_{param}"
                flat_params_dict[key] = value
        initial_params_num = [flat_params_dict]  # eg. [{"NM7_m": 10, "NM7_l": 0.8, "NM7_fw": 2.5}, ...]
        init_x = dict_to_panda(initial_params_num)  # eg. columns: ["NM7_m", "NM7_l", "NM7_fw"], rows: samples,shape: (1, num_vars)

       # init_y_hebo = obj(init_x, args) # eg. columns: ["UGB","Area","PM","GM","DCGain","IOPA"], rows: samples, shape: (1, 6)
        # 5b. 评估初始采样点
        init_x_warm = opt.suggest(n_suggestions=n_init - 1) # eg. shape: (n_init, num_vars),type: pd.DataFrame
        # 分批处理初始点使每批args.process个task
        NUM_AVATIVA_TASKS = args.process # eg. 9个task并行
        init_x_all = pd.concat([init_x, init_x_warm],ignore_index=True)
        init_x_batches = pd.DataFrame()
        all_y_batches = []
        for i in range(0,n_init,NUM_AVATIVA_TASKS):
            init_x_batches = init_x_all.iloc[i:i+NUM_AVATIVA_TASKS]
            if init_x_batches.empty:
                continue
            # if i == 0:
            #     # 加入init_x至init_x_batches
            #     first_x_batches = init_x_warm.iloc[i:i+NUM_AVATIVA_TASKS-1] # eg. shape: (min(NUM_AVATIVA_TASKS, n_init-i), num_vars),type: pd.DataFrame
            #     init_x_batches = pd.concat([init_x, first_x_batches],ignore_index=True) 
            #     # 评估init_x_batches
            #     init_y_batches = obj(init_x_batches, args)  # eg. shape (num_suggestions, 6),type: np.ndarray
            #     init_y_warm = init_y_batches
            #     save_param(init_x_batches, all_result_x_path)
            #     save_results(init_y_batches, all_result_y_path) # eg.value: np.ndarray shape (num_suggestions, 6)
            #     load_and_save_best_results(all_result_y_path, all_result_x_path, args.best_param_file)  
            init_y_batches = obj(init_x_batches, args)
            all_y_batches.append(init_y_batches)
            save_param(init_x_batches, all_result_x_path)
            save_results(init_y_batches, all_result_y_path)
            load_and_save_best_results(all_result_y_path, all_result_x_path, args)
        init_y_warm = np.vstack(all_y_batches) # eg. shape (n_init, 6),type: np.ndarray
        init_x_warm = pd.concat([init_x, init_x_warm],ignore_index=True)
        # 过滤极大值点
        init_x_warm, init_y_warm = filter_abnormal_values(init_x_warm, init_y_warm, threshold=1e9)
      

        # 5c. 将初始数据 "喂" 给优化器
        opt.observe(init_x_warm, init_y_warm)
        logger.info(f"Initial design completed with {n_init} points.")

        
        # -----------------------------------------------------------------

        # 6. 定义优化循环参数
        num_iterations = args.iter  # BO 迭代次数      
        suggestions_per_iter = args.process  # 每次迭代建议的点数与并行进程数相同
        
        logger.info(f"Iterations: {num_iterations}, Suggestions per iteration: {suggestions_per_iter}")
        logger.info(f"Total simulations to run: {n_init + num_iterations * suggestions_per_iter}")

        start_time = time.time() 

        # 7. 运行 BO 智能循环
        for i in range(num_iterations):
            logger.info(f"--- BO Iteration {i+1}/{num_iterations} ---")

            rec_df = opt.suggest(n_suggestions=suggestions_per_iter)
            
            # (修改) 捕获 HEBO 结果
            eval_results_hebo = obj(rec_df, args) # eg. shape (suggestions_per_iter, 6),type: np.ndarray
            save_param(rec_df, all_result_x_path)
            save_results(eval_results_hebo, all_result_y_path) # eg.value: np.ndarray
            # 过滤掉极大值
            rec_df, eval_results_hebo = filter_abnormal_values(rec_df, eval_results_hebo, threshold=1e9)
            # finite_mask = np.all(np.isfinite(eval_results_hebo), axis=1)
            # rec_df = rec_df[finite_mask]
            # eval_results_hebo = eval_results_hebo[finite_mask]
            # 7c. 将结果“喂”回给优化器
            opt.observe(rec_df, eval_results_hebo)
            # 每2轮打印一次当前最佳结果
            if (i + 1) % 2 == 0:
                load_and_save_best_results(all_result_y_path, all_result_x_path, args)
                if args.break_iter == True:
                    logger.info(f"--- Convergence criteria met. Stopping optimization early at iteration {i+1}. ---")
                    break
                  

        end_time = time.time()
        logger.info(f"--- Optimization Finished ---")
        with open(all_result_y_path , "a", encoding="utf-8") as f:
            f.write(f"Total optimization time (BO loop only): {end_time - start_time:.2f} seconds\n")
            # 初始点数量，并行数量和迭代数量
            f.write(f"Initial points: {n_init}, Suggestions per iteration: {suggestions_per_iter}, Iterations: {args.iter}\n")


    except Exception as e:
        logger.error(f"Error during main optimization phase: {e}")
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
    # logging.basicConfig(level=logging.INFO, 
    #                     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    #                     handlers=[logging.StreamHandler(sys.stdout)])
    # 1. 获取 root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO) # 设置全局级别

    # 2. (重要) 清除所有可能已存在的 handler
    #    (防止 basicConfig 或其他地方的重复日志)
    if logger.hasHandlers():
        logger.handlers.clear()

    # 3. 创建一个 StreamHandler (输出到 stdout)
    handler = logging.StreamHandler(sys.stdout)
    
    # 4. (关键) 将 handler 的 formatter 设置为我们的 CustomFormatter 实例
    handler.setFormatter(CustomFormatter())

    # 5. 将 handler 添加到 logger
    logger.addHandler(handler)
    # 运行主优化
    main()
        

