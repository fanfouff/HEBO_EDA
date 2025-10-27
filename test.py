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
from optimization import SimulatePlatform
from optimization import read_parameters

logger = logging.getLogger()
PARAMS_BASE_DIR = current_dir  # 参数文件存放的基础目录)
REDUCED_INSTANCES_FILE = os.path.join(current_dir, 'reduced_instances.txt')  # 包含待优化实例名称的文件
BASE_PARAM_FILE = os.path.join(current_dir, 'case1_extractcdfVal_0.txt')  # 基础
MIRROR_PAIRS_PATH = os.path.join(current_dir, 'mirror_pairs.txt')  # 镜像对文件路径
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


def obj(params_df: pd.DataFrame) -> np.ndarray:
    """
    Objective function for HEBO.
    Takes parameters suggested by HEBO, runs the simulation, calculates objectives
    (minimize -UGB, minimize Area) and constraints (<= 0), and returns them.
    """
    if sim_platform_global is None:
        logger.error("SimulatePlatform is not initialized. Cannot run objective function.")
        # Return penalties for all objectives and constraints for all suggestions
        num_suggestions = params_df.shape[0]
        # Objectives: -UGB, Area. Constraints: 50-PM, GM+10, 80-DCGain, IOPA-3
        num_metrics = 2 + 4
        # Use large values for minimization objectives and positive values for constraints
        penalties = np.array([[1e10, 1e10, 1e6, 1e6, 1e6, 1e6]] * num_suggestions)
        return penalties

    results = []
    current_pid = os.getpid() # Get process ID for unique filenames

    for index, row in params_df.iterrows():
        try:
            param_series = row # The row is a pandas Series
            logger.info(f"Evaluating parameters (index {index}):\n{param_series.to_string()}")

            # 1. Calculate Area (Objective 2 - Minimize)
            # Use the numerical values directly from the Series (row)
            area = calculate_area(param_series)
            if not np.isfinite(area):
                 logger.warning(f"Area calculation resulted in non-finite value ({area}). Setting penalty.")
                 area = 1e10 # Penalize non-finite area

            # 2. Prepare parameters for simulation file
            # parse_hebo_params expects a DataFrame, convert the Series row back
            param_dict_for_file = parse_hebo_params(param_series.to_frame().T)

            # 3. Write temporary parameter file
            temp_param_file = os.path.join(PARAMS_BASE_DIR, f"temp_params_{current_pid}_{index}.txt")
            write_param_file(param_dict_for_file, temp_param_file)

            # Check if file was created successfully
            if not os.path.exists(temp_param_file):
                 logger.error(f"Failed to create temporary parameter file: {temp_param_file}")
                 raise IOError("Temp file creation failed")


            # 4. Read parameters for simulation platform
            # Ensure dummy_devices list is correct or empty if not needed
            parameters_for_sim = read_parameters(temp_param_file, dummy_devices=[])

            # 5. Run Simulation
            # Use the global instance
            sim_platform_global.only_set_params(parameters_for_sim)
            scores = sim_platform_global.evaluate() # Assume returns dict or object

             # Check if simulation succeeded and returned scores
            if scores is None:
                 logger.warning(f"Simulation failed for parameters index {index}. Returning penalties.")
                 raise ValueError("Simulation returned None")


            # 6. Extract results (ensure keys match what evaluate() returns)
            # Handle potential KeyError if scores structure is different
            ugb = scores.get('UGB', 0.0)        # Objective 1: Maximize UGB -> Minimize -UGB
            pm = scores.get('PM', 0.0)         # Constraint 1: PM >= 50 -> 50 - PM <= 0
            gm = scores.get('GM', 0.0)         # Constraint 2: GM <= -10 -> GM + 10 <= 0
            dc_gain = scores.get('DCGain', 0.0) # Constraint 3: DCGain > 80 -> 80 - DCGain <= 0
            i_opa = scores.get('IOPA', 0.0)     # Constraint 4: IOPA <= 3mA -> IOPA - 3 <= 0

            # Unit Conversion Check: Assume evaluate() returns I_OPA in mA as required by constraint 
            # If evaluate() returns in Amps, convert: i_opa = i_opa * 1000

            # Log extracted scores
            logger.info(f"Scores index {index}: UGB={ugb}, Area={area}, PM={pm}, GM={gm}, DCGain={dc_gain}, IOPA={i_opa}")

            # Handle non-finite simulation results with penalties
            if not all(np.isfinite([ugb, pm, gm, dc_gain, i_opa])):
                 logger.warning(f"Non-finite score(s) detected for index {index}. Returning penalties.")
                 raise ValueError("Non-finite simulation score")


            # 7. Calculate HEBO objectives (minimization form) and constraints (<= 0 form)
            obj1 = -ugb # Minimize negative UGB (Maximize UGB)
            obj2 = area  # Minimize Area

            # Constraints 
            c1 = 50.0 - pm    # PM >= 50
            c2 = gm + 10.0  # GM <= -10
            c3 = 80.0 - dc_gain # DCGain > 80 (using <= 0 for BO)
            c4 = i_opa - 3.0  # IOPA <= 3mA

            # Append results for this parameter set: [obj1, obj2, c1, c2, c3, c4]
            results.append([obj1, obj2, c1, c2, c3, c4])

        except Exception as e:
            logger.error(f"Error evaluating parameters index {index}: {e}. Appending penalties.")
            # Append penalty values if any step fails
            # Objectives: -UGB, Area. Constraints: 50-PM, GM+10, 80-DCGain, IOPA-3
            penalties = [1e10, 1e10, 1e6, 1e6, 1e6, 1e6] # Large objectives, positive constraints
            results.append(penalties)
        finally:
            # 8. Clean up temporary file
            if 'temp_param_file' in locals() and os.path.exists(temp_param_file):
                try:
                    os.remove(temp_param_file)
                except OSError as e:
                    logger.warning(f"Could not remove temporary file {temp_param_file}: {e}")

    # Convert results list to NumPy array
    results_array = np.array(results)
    logger.debug(f"Objective function returning array:\n{results_array}")
    return results_array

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
    with open(BASE_PARAM_FILE, "r", encoding="utf-8") as f:
        base_lines = f.readlines()

    # 替换优化变量的值，保留其他参数（如固定偏置）
    # 为避免在模板中相同参数被多次写入（例如多角落/多条目模板），
    # 在替换时记录已写入的参数键，跳过重复写入。
    seen_params = set()

    # 读取镜像对参数列表,将reference参数映射到mirror参数
    with open(MIRROR_PAIRS_PATH, "r") as mf:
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
            print(f"mir param {mirror_key} use ref param {ref_key}'s value")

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


def main():
    # 提取初始参数
    initial_params = extract_parameters()
    print("Initial Parameters:", initial_params)

    # 构建设计空间
    design_space = build_design_space(initial_params)
    sample = design_space.sample(5)
    hebo_param = parse_hebo_params(sample) # eg. {'NM7_l': '0.805u', 'NM7_fw': '11.0u', ...},转为字典

    # 写入参数文件
    temp_param_file = "temp_params.txt"
    write_param_file(hebo_param, temp_param_file)
    # 读取参数文件以供仿真平台使用
    parameters = read_parameters(temp_param_file, dummy_devices=[])
    
    # 初始化 SimulatePlatform
    sim_platform = SimulatePlatform(
        ae_lib="my_library",
        ae_cell="my_cell",
        ae_view="my_view",
        mde_cell="my_mde_cell",
        mde_view="my_mde_view",
        output_path="./output",
        output_file="results.txt"
    )

    # 设置参数并运行仿真
    sim_platform.only_set_params(parameters) # eg. set parameters using specific param_file

    scores = sim_platform.evaluate() # eg. get simulation scores,
    print("Simulation Scores:", scores)
    with open("simulation_scores.txt", "w") as score_file:
        for score in scores:
            score_file.write(f"{score}\n")
    print("Simulation scores written to simulation_scores.txt")

if __name__ == "__main__":
    main()