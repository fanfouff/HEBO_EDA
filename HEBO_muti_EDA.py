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
from config import OUTPUT_MUTI_DIR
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
from optimization import SimulatePlatform
from optimization import read_parameters
from counter import get_next_run_number
logger = logging.getLogger()
# result_index = get_next_run_number() # 获取当前运行的唯一序号
# all_result_y = os.path.join(OUTPUT_DIR["temp"], f"results_{result_index}.csv")
# all_result_x = os.path.join(OUTPUT_DIR["temp"], f"params_{result_index}.csv")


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
    parser.add_argument('--param_file', help='Parameter file path',default= f"{os.path.join(OUTPUT_MUTI_DIR['base'])}")

    parser.add_argument('--output_path', help='Output directory path',default = f"./case1_results")
    # parser.add_argument('--output_file', required=True, help='Output file name',default = "output.log")

    # Optional parameters
    
    parser.add_argument('--process', type=int, default=1,
                        help='Number of process') 
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose output for debugging')
    parser.add_argument('--copy', action='store_true',
                        help='Only copy lib')
    
    return parser.parse_args()
def copy_multi_process_libs(args): # eg.args是parse_arguments()的返回值

    for i in range(ae_parallel):

        # copy lib
        lib_name = args.ae_lib + f"_task{i}"
        ret = ae.aeCopyLib(args.ae_lib, lib_name)
        if (ret == True):
            print(f"==== Copy {args.ae_lib} to {lib_name} success!!!")
        else:
            print(f"==== Copy {args.ae_lib} to {lib_name} failed!!!")


def write_log_to_csv(log_data:Dict,x_path:str,y_path:str):
    """
    辅助函数，将单个评估日志附加到csv文件中。
    这是进程安全的,因为从主进程调用
    """
    try:
        index = log_data['index']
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
    with open(os.path.join(OUTPUT_MUTI_DIR["reduce"], "reduced_instances.txt"), "r", encoding="utf-8") as f:
        for line in f:
            inst_name = line.strip()
            if inst_name:  # skip empty lines
                reduced_instances.append(inst_name)

    # 2. parse case1_extractcdfVal_0.txt and store all parameters in a temporary dictionary
    # Temporary dictionary format: {"instance_name_parameter_name": "parameter_value"}, e.g. {"NM7_l": "805n"}
    temp_params = {}
    with open(os.path.join(OUTPUT_MUTI_DIR["base"]), "r", encoding="utf-8") as f: # eg. ./case1_extractcdfVal_0.txt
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

def write_param_file(param_dict: Dict[str, str], output_path: str) -> None:
    """
    基于赛题初始参数模板，写入HEBO优化后的参数，生成临时参数文件
    输入：param_dict - 解析后的赛题参数，output_path - 临时参数文件路径
    """
    # 读取初始参数文件模板（保留非优化参数，仅替换优化变量）
    with open(os.path.join(OUTPUT_MUTI_DIR["base"]), "r", encoding="utf-8") as f:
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
        hebo_penalties = [1e10, 1e10, 1e6, 1e6, 1e6, 1e6]
        log_data = {
            "index": -1,
            "UGB": 0.0, "total_area": 1e10, "Phase_Margin": 0.0, "Gain_Margin": 0.0, "Gain_db": 0.0, "I_OPA": 1e6,
            "params": {},
            "hebo_results": hebo_penalties,
            "error": "empty_param_dataframe"
        }
        # Report back via status_queue so the parent process can collect results
        try:
            status_queue.put((task_id, "ERROR", f"{hebo_penalties}"))
        except Exception:
            pass
        return hebo_penalties, log_data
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
        write_param_file(param_dict_for_file, temp_param_file)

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
            logger.warning(f"Non-finite score(s) detected (Index {index}).")
            raise ValueError("Non-finite simulation score")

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
# def evaluate_multiple_points(param_df: pd.DataFrame, origin_args: argparse.Namespace) -> Tuple[np.ndarray, List[Dict]]:
#     """
#     Evaluate multiple parameter points in parallel using joblib.
#     Input: param_df - DataFrame of HEBO suggested parameters
#     Output: results_array - numpy array of shape (num_suggestions, num_objectives + num_constraints)
#             log_dicts - list of log dictionaries for each evaluation
#     Note: Parameter rounding is handled inside evaluate_single_point.
#     """
    
#     #logger.info(f"Evaluating {param_df.shape[0]} suggestions in parallel...")
#     results = []
#     status_queue = multiprocessing.Queue()
#         # Create child processes with different configurations
#     processes = []
#     for i in range(origin_args.process):
#         # copy args
#         copy_args = copy.deepcopy(origin_args)

#         # copy lib
#         # copy_args.ae_lib = copy_args.ae_lib + f"_task{i}"
#         # ae.aeCopyLib(origin_args.ae_lib, copy_args.ae_lib)
#         # Only create a task if the corresponding row exists. If the requested
#         # number of processes is greater than the number of suggestions,
#         # param_df.iloc[i:i+1] will be empty — avoid starting a process in that case.
#         if i >= param_df.shape[0]:
#             logger.debug(f"Skipping worker {i}: no corresponding suggestion row (param_df has {param_df.shape[0]} rows)")
#             continue
#         param = param_df.iloc[i:i+1].copy()
#         p = multiprocessing.Process(
#             target=evaluate_single_point,
#             args=(i, param, copy_args, status_queue),
#             name=f"Worker-{i}"
#         )
#         processes.append(p)
#         p.start()
#         print(f"\n\n======== Started task {i} ========")
#     success = monitor_processes(processes, status_queue)
                
#         # Cleanup queue
#     # 修改 evaluate_multiple_points 中的队列处理
#     results = []
#     while not status_queue.empty():
#         item = status_queue.get()  # 一次读取完整元组
#         if len(item) != 3:
#             logger.warning(f"Invalid queue item format: {item}")
#             continue
#         task_id, status, result_str = item
#         # 解析结果字符串（假设 result_str 是可序列化的）
#         try:
#             result = eval(result_str)  # 或使用 json 解析更安全
#             results.append(result)
#         except Exception as e:
#             logger.error(f"Failed to parse result: {result_str}, error: {e}")
#     return np.array(results)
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
                
        # Cleanup queue
    # 修改 evaluate_multiple_points 中的队列处理
    
    # --- 修正开始 ---
    while not status_queue.empty():
        try:
            item = status_queue.get(timeout=1.0)  # 一次读取完整元组 (增加超时) eg. (task_id, "ALIVE", "[-1.2e+09, 1500.0, -10.0, 5.0, -20.0, 0.5]")
            
            # 2. 检查 3 个条目
            if len(item) != 3:
                logger.warning(f"Invalid queue item format (expected 3, got {len(item)}): {item}")
                continue
                
            # 3. 解包 3 个条目
            task_id, status, hebo_results = item
            
            # 4. 分别存入两个列表
            hebo_results_list.append(hebo_results)
            
            logger.info(f"Main process received result from Task {task_id} (Status: {status})")

        except Exception as e:
            logger.error(f"Failed to process queue item: {e}")
    
    # 5. 取回所有值返回np数组
    return np.array(hebo_results_list)
    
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
    all_result_y_path = os.path.join(OUTPUT_MUTI_DIR["result"], f"results_{result_index}.csv")
    all_result_x_path = os.path.join(OUTPUT_MUTI_DIR["result"], f"params_{result_index}.csv")
    try:
        # 1. 提取初始参数以构建空间
        initial_params_num = extract_parameters() # eg. {'NM7': {'m': 10, 'l': 0.8, 'fw': 2.5}, ...}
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

        # 5. 初始设计 (Warm-up) 阶段
        n_init = 1  
        logger.info(f"--- Starting Initial Design (Random Sampling) ---")
        logger.info(f"Sampling {n_init} initial points...")
        flat_params_dict = {}
        for inst, params in initial_params_num.items():
            for param, value in params.items():
                key = f"{inst}_{param}"
                flat_params_dict[key] = value
        initial_params_num = [flat_params_dict]  # eg. [{"NM7_m": 10, "NM7_l": 0.8, "NM7_fw": 2.5}, ...]
        init_x = dict_to_panda(initial_params_num) 
        
        # (修改) 捕获 HEBO 结果和日志列表
        init_y_hebo = obj(init_x, args)
        
        # 5c. 将初始数据 "喂" 给优化器
        opt.observe(init_x, init_y_hebo)
        logger.info(f"Initial design completed with {n_init} points.")

        # (新增) 在主进程中写入日志
        # for log_data in init_logs:
        #     write_log_to_csv(log_data, all_result_x_path, all_result_y_path)
        # -----------------------------------------------------------------

        # 6. 定义优化循环参数
        num_iterations = 20       
        suggestions_per_iter = args.process  # 每次迭代建议的点数与并行进程数相同
        
        logger.info(f"Iterations: {num_iterations}, Suggestions per iteration: {suggestions_per_iter}")
        logger.info(f"Total simulations to run: {n_init + num_iterations * suggestions_per_iter}")

        start_time = time.time()

        # 7. 运行 BO 智能循环
        for i in range(num_iterations):
            logger.info(f"--- BO Iteration {i+1}/{num_iterations} ---")

            rec_df = opt.suggest(n_suggestions=suggestions_per_iter)
            
            # (修改) 捕获 HEBO 结果
            eval_results_hebo = obj(rec_df, args) # eg. shape (suggestions_per_iter, 6)
            # 将结果写入all_result_y_path 和 all_result_x_path
            eval_logs = []
            for idx in range(rec_df.shape[0]):
                param_series = rec_df.iloc[idx]
                hebo_result = eval_results_hebo[idx]
                ugb = -hebo_result[0]
                area = hebo_result[1]
                pm_margin = hebo_result[2]
                gm_margin = hebo_result[3]
                dcgain_margin = hebo_result[4]
                iopa_margin = hebo_result[5]

                log_data = {
                    "index": -1,  # Index can be set if needed
                    "UGB": ugb,
                    "total_area": area,
                    "Phase_Margin": 50.0 - pm_margin,
                    "Gain_Margin": gm_margin - 10.0,
                    "Gain_db": 80.0 - dcgain_margin,
                    "I_OPA": 3.0 + iopa_margin,
                    "params": param_series.to_dict(),
                    "hebo_results": hebo_result.tolist()
                }
                eval_logs.append(log_data)
                write_log_to_csv(log_data, all_result_x_path, all_result_y_path)
            # 7c. 将结果“喂”回给优化器
            opt.observe(rec_df, eval_results_hebo)
            
            
            # (可选) 打印当前最佳结果
            if opt.y is not None and len(opt.y) > 0:
                y_data = opt.y

                feasible_mask = (y_data[:, num_obj:] <= 0).all(axis=1)
                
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
            x_data = opt.X 
            
            feasible_mask = (y_data[:, num_obj:] <= 0).all(axis=1)
            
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

                results_filename = os.path.join(OUTPUT_MUTI_DIR["results"], "hebo_pareto_results.csv")
                results_df.to_csv(results_filename, index=False)
                logger.info(f"Saved final Pareto results to {results_filename}")

            else:
                logger.warning("Optimization finished, but no feasible solutions were found.")
    except Exception as e:
        logger.error(f"Error during main optimization phase: {e}")
        return
    

        # (新增) 在 main 函数中定义日志文件路径
        
def main():
    # 12. (修改) 在 main 的开头解析 args
    args = parse_arguments()
    if args.verbose: # eg. --verbose
        print("\n[VERBOSE] Starting optimization with parameters:")
        print(f"  Aether Library: {args.ae_lib}")
        print(f"  Aether Cell: {args.ae_cell}, View: {args.ae_view}")
        print(f"  MDE Cell: {args.mde_cell}, View: {args.mde_view}")
        print(f"  Output Path: {args.output_path}")
        print(f"  Output File: {args.output_file}")
        print(f"  Parameter File: {args.param_file}")
    if args.copy == True:
        copy_multi_process_libs(args) # 复制多进程库
    run_muti_bo(args)

    

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)])
    
    # (新增) 调用你之前遗漏的库复制函数
    # 这对于多进程访问设计库可能是必需的
    # try:
    #     args_for_copy = parse_arguments()
    #     if hasattr(args_for_copy, 'copy') and args_for_copy.copy: # --copy 参数,hasattr 检查属性是否存在
    #          from utils import copy_multi_process_libs 
    #          copy_multi_process_libs(args_for_copy)
    #          logger.info("Library copy complete.")
        
        # 运行主优化
    main()
        
    # except ImportError:
    #      logger.warning("Could not import or run 'copy_multi_process_libs'. Proceeding with optimization...")
    #      sys.exit(1) # <-- 退出
    # except Exception as e:
    #      logger.error(f"An error occurred in __main__: {e}")
    #      sys.exit(1) # <-- 退出