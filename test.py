import numpy as np
import pandas as pd
import os
import logging
logger = logging.getLogger()
import sys
import csv
from typing import Dict
# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 拼接HEBO库的根目录（假设HEBO文件夹与当前脚本在同一级）
hebo_root = os.path.join(current_dir, 'HEBO')
# 将HEBO根目录添加到Python路径
sys.path.append(hebo_root)
from hebo.design_space import DesignSpace
from hebo.optimizers.bo import BO
logger = logging.getLogger()
PARAMS_BASE_DIR = current_dir  # 参数文件存放的基础目录)
REDUCED_INSTANCES_FILE = os.path.join(current_dir, 'reduced_instances.txt')  # 包含待优化实例名称的文件
BASE_PARAM_FILE = os.path.join(current_dir, 'case1_extractcdfVal_0.txt')  # 基础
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
    with open(REDUCED_INSTANCES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            inst_name = line.strip()
            if inst_name:  # skip empty lines
                reduced_instances.append(inst_name)

    # 2. parse case1_extractcdfVal_0.txt and store all parameters in a temporary dictionary
    # Temporary dictionary format: {"instance_name_parameter_name": "parameter_value"}, e.g. {"NM7_l": "805n"}
    temp_params = {}
    with open(BASE_PARAM_FILE, "r", encoding="utf-8") as f:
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
            if param == 'm': # Multiplier(m)
                # 范围: 1, 2, ..., 20 (整数) 
                params_list.append({'name': key, 'type': 'int', 'lb': 1, 'ub': 20})
            elif param == 'l': # 晶体管 长度
                # 范围: 0.13um - 10um 
                params_list.append({'name': key, 'type': 'num', 'lb': 0.13, 'ub': 10.0})
            elif param == 'w': # 晶体管 宽度
                # 范围: 0.13um - 20um 
                params_list.append({'name': key, 'type': 'num', 'lb': 0.13, 'ub': 20.0})
            elif param == 'fw': # 晶体管 宽度
                # 范围: 0.13um - 20um 
                params_list.append({'name': key, 'type': 'num', 'lb': 0.13, 'ub': 20.0})
            elif param in ['segW', 'segL']: # 电阻/电容 宽度/长度
                # 范围: 0.13um - 20um 
                params_list.append({'name': key, 'type': 'num', 'lb': 0.13, 'ub': 20.0})
            else:
                logger.warning(f"unknown parameter '{param}' (from {key}) will be skipped.")

    logger.info(f"succeeded build search space, a total of {len(params_list)} optimization variables.")
    return DesignSpace().parse(params_list)


def write_param_file(params_df: pd.DataFrame, base_param_dict: dict, iter_id: str) -> str:
    """
    将HEBO建议的参数写入一个新的仿真参数文件。
    使用基础参数字典作为模板，确保所有参数都被保留。
    """
    # 1. 将HEBO的DataFrame行转换为字典
    hebo_params = params_df.iloc[0].to_dict()
    
    # 2. 复制基础参数字典，用于修改
    new_param_dict = base_param_dict.copy()
    
    # 3. 遍历HEBO建议的参数，更新字典
    for key, value in hebo_params.items():
        if key in new_param_dict:
            # 将数值转换回带单位的字符串
            if key.endswith('_m') or key.endswith('_seg'):
                new_val_str = str(int(round(value))) # 整数
            else:
                # 浮点数，保留合理精度并添加 'u' 单位
                new_val_str = f"{max(0.001, value):.4f}u" 
                
            # 更新字典中的值
            original_parts = new_param_dict[key]
            new_param_dict[key] = [original_parts[0], original_parts[1], new_val_str]
        else:
            logger.warning(f"from {key} in {BASE_PARAM_FILE} cannot be found,will be ignore。")
            
    # 4. 写入新的参数文件
    if not os.path.exists(PARAMS_BASE_DIR):
        os.makedirs(PARAMS_BASE_DIR)
    new_file_path = os.path.join(PARAMS_BASE_DIR, f'params_{iter_id}.txt')
    
    try:
        with open(new_file_path, "w", encoding="utf-8", newline='') as f:
            writer = csv.writer(f, quoting=csv.QUOTE_ALL)
            writer.writerows(new_param_dict.values())
        
        logger.info(f"have generate new param file: {new_file_path}")
        return new_file_path
    except IOError as e:
        logger.error(f"write param failed: {e}")
        raise

def obj(params_df: pd.DataFrame) -> np.ndarray:
    pass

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
            logging.warning(f"无效参数名：{col}，跳过")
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
            logging.warning(f"未知参数类型：{param_type}，跳过")
    return param_dict
# def write_param_file(param_dict: Dict[str, str], output_path: str) -> None:
#     """
#     基于赛题初始参数模板，写入HEBO优化后的参数，生成临时参数文件
#     输入：param_dict - 解析后的赛题参数，output_path - 临时参数文件路径
#     """
#     # 读取初始参数文件模板（保留非优化参数，仅替换优化变量）
#     with open(BASE_PARAM_FILE, "r", encoding="utf-8") as f:
#         base_lines = f.readlines()
    
#     # 替换优化变量的值，保留其他参数（如固定偏置）
#     with open(output_path, "w", encoding="utf-8") as f:
#         for line in base_lines:
#             line = line.strip()
#             if not line or len(line.split(",")) != 3:
#                 f.write(line + "\n")
#                 continue
#             param_type, param_key, _ = line.split(",")
#             for i in ["w" , "l", "fw", "segW", "segL"]:
#                 param_key = f"param_key_{i}"

#                 # 仅替换“parameter”类型且在优化变量中的参数
#                 if param_type == "parameter" and param_key in param_dict:
#                     new_line = f"{param_type},{param_key},{param_dict[param_key]}\n"
#                     f.write(new_line)
#                 else:
#                     f.write(line + "\n")
#     logging.info(f"临时参数文件生成：{output_path}")
def write_param_file(param_dict: Dict[str, str], output_path: str) -> None:
    """
    基于赛题初始参数模板，写入HEBO优化后的参数，生成临时参数文件
    输入：param_dict - 解析后的赛题参数，output_path - 临时参数文件路径
    """
    # 读取初始参数文件模板（保留非优化参数，仅替换优化变量）
    with open(BASE_PARAM_FILE, "r", encoding="utf-8") as f:
        base_lines = f.readlines()
    
    # 替换优化变量的值，保留其他参数（如固定偏置）
    # 为避免在模板中相同参数被多次写入（例如多角落/多条目模板），
    # 在替换时记录已写入的参数键，跳过重复写入。
    seen_params = set()
    with open(output_path, "w", encoding="utf-8") as f:
        for line in base_lines:
            raw_line = line.rstrip("\n")
            stripped = raw_line.strip()
            if not stripped or len(stripped.split(",")) != 3:
                f.write(raw_line + "\n")
                continue
            param_type, param_key, _ = [p.strip() for p in stripped.split(",", 2)]
            # 仅替换“parameter”类型且在优化变量中的参数
            if param_type == "parameter" and param_key in param_dict:
                if param_key in seen_params:
                    # 已经替换/写入过该参数，跳过重复行（保留第一个替换值）
                    continue
                new_line = f"{param_type},{param_key},{param_dict[param_key]}\n"
                f.write(new_line)
                seen_params.add(param_key)
            else:
                f.write(raw_line + "\n")
    logging.info(f"临时参数文件生成：{output_path}")
def main():
    # Extract parameters from files
    initial_params = extract_parameters()
    print("Initial Parameters:")
    print(initial_params)
    # Build design space for HEBO
    design_space = build_design_space(initial_params)
    sample = design_space.sample(5)
    hebo_param = parse_hebo_params(sample)
    write_param_file(hebo_param, os.path.join(PARAMS_BASE_DIR, "temp_params.txt"))
    # print("Sampled Design Space:")
    # print(sample)
    # print("HEBO Parameters:")
    # print(hebo_param)


    x,xe = design_space.transform(sample)
    # print("Transformed Sampled Data (x):")
    # print(x)
    # print("Transformed Sampled Data (xe):")
    # print(xe)
    # write_param_file(sample, initial_params, "test")

    
    # Initialize HEBO optimizer
    # bo_optimizer = BO(design_space)
    
    # Placeholder for further optimization steps
    # ...
if __name__ == "__main__":
    main()