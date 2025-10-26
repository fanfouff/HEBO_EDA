import os
import numpy as np
import pandas as pd
import subprocess
import logging
from typing import Dict, Tuple

# --------------------------
# 1. 赛题全局配置（需与赛题环境匹配）
# --------------------------
# 仿真脚本与输出路径（赛题提供的自动化脚本）
SIM_SCRIPT = "./run_opt_command.sh"  # 赛题给定的仿真调用脚本
BASE_PARAM_FILE = "./extractcdfVal_0.txt"  # 初始参数文件模板
RESULTS_DIR = "./sim_results_obj"  # 临时仿真结果目录
PARAM_TEMP_FILE = "./temp_param.txt"  # 临时参数文件（HEBO生成的参数写入此处）

# 赛题约束条件（第八章评分标准）
PM_MIN = 50.0       # 相位裕度 ≥ 50°
GM_MAX = -10.0      # 增益裕度 ≤ -10dB
GAIN_MIN = 80.0     # 直流增益 ≥ 80dB
IOPA_MAX = 3e-3     # 工作电流 ≤ 3mA（3e-3 A）

# 赛题目标权重（多目标优化：UGB最大化→转为负数值最小化，面积最小化）
OBJ_UGB_WEIGHT = -1.0  # UGB越大越好，乘以-1转为“最小化”目标
OBJ_AREA_WEIGHT = 1.0  # 面积越小越好，直接作为“最小化”目标

# 器件面积计算系数（赛题第八章定义）
AREA_COEFF = {
    "transistor": 1.5,  # 晶体管面积系数：fw*L*m*1.5
    "resistor": 2.0,    # 电阻面积系数：segW*segL*2
    "capacitor": 1.0    # 电容面积系数：segW*segL*1
}

# --------------------------
# 2. 辅助函数（支撑obj核心逻辑）
# --------------------------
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
        if param_type in ["W", "L", "fw", "segW", "segL"]:
            # 晶体管/电阻/电容的尺寸参数，单位为"u"（微米）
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

def write_param_file(param_dict: Dict[str, str], output_path: str) -> None:
    """
    基于赛题初始参数模板，写入HEBO优化后的参数，生成临时参数文件
    输入：param_dict - 解析后的赛题参数，output_path - 临时参数文件路径
    """
    # 读取初始参数文件模板（保留非优化参数，仅替换优化变量）
    with open(BASE_PARAM_FILE, "r", encoding="utf-8") as f:
        base_lines = f.readlines()
    
    # 构建镜像替换映射，并写出最终参数文件
    mirror_replacements = {}
    mirror_file = "mirror_pairs.txt"
    try:
        with open(mirror_file, "r", encoding="utf-8") as mf:
            mirror_lines = [l.strip() for l in mf.readlines() if l.strip()]
    except FileNotFoundError:
        mirror_lines = []

    # helper: parse value string like '0.5u' or '500n' or '3' -> numeric in micrometers (for geometry)
    def _parse_size_to_um(s: str) -> float:
        if s is None:
            return None
        s = str(s).strip()
        # integer multiplier
        if s.isdigit():
            return float(s)
        # unit-aware
        if s.endswith('n'):
            try:
                return float(s[:-1]) * 0.001
            except ValueError:
                return None
        if s.endswith('u'):
            try:
                return float(s[:-1])
            except ValueError:
                return None
        # fallback: try float
        try:
            return float(s)
        except Exception:
            return None

    # helper: format micrometer value back to string consistent with parse_hebo_params
    def _format_um_to_str(v: float, is_integer=False) -> str:
        if v is None:
            return ""
        if is_integer:
            return str(int(round(v)))
        if v < 1.0:
            return f"{round(v * 1000, 6)}n"
        else:
            return f"{round(v, 6)}u"

    # Build replacements for mirror pairs. Expected mirror file lines: "REF, MIR" or "REF, MIR, RATIO"
    for ml in mirror_lines:
        parts = [p.strip().strip('"') for p in ml.split(',') if p.strip()]
        if len(parts) < 2:
            continue
        ref, mir = parts[0], parts[1]
        # ratio precedence: explicit ratio in file > computed from m values in param_dict > 1.0
        ratio = None
        if len(parts) >= 3:
            try:
                ratio = float(parts[2])
            except Exception:
                ratio = None

        # if ratio not provided, try to infer from multiplier 'm' if present in param_dict
        if ratio is None:
            ref_m_key = f"{ref}_m"
            mir_m_key = f"{mir}_m"
            if ref_m_key in param_dict and mir_m_key in param_dict:
                try:
                    ref_m = float(param_dict[ref_m_key])
                    mir_m = float(param_dict[mir_m_key])
                    if ref_m != 0:
                        ratio = mir_m / ref_m
                except Exception:
                    ratio = None

        if ratio is None:
            ratio = 1.0

        # for each geometry param, create replacement value
        for suffix in ["l", "fw", "segW", "segL"]:
            ref_key = f"{ref}_{suffix}"
            mir_key = f"{mir}_{suffix}"
            if ref_key in param_dict:
                ref_val_um = _parse_size_to_um(param_dict[ref_key])
                if ref_val_um is not None:
                    mir_val_um = ref_val_um * ratio
                    mirror_replacements[mir_key] = _format_um_to_str(mir_val_um, is_integer=False)

        # handle multiplier 'm' as integer mapping
        ref_m_key = f"{ref}_m"
        mir_m_key = f"{mir}_m"
        if ref_m_key in param_dict:
            try:
                ref_m_val = float(param_dict[ref_m_key])
                mir_m_val = ref_m_val * ratio
                mirror_replacements[mir_m_key] = _format_um_to_str(mir_m_val, is_integer=True)
            except Exception:
                pass

    seen_params = set()
    with open(output_path, "w", encoding="utf-8") as f:
        for line in base_lines:
            raw_line = line.rstrip("\n")
            stripped = raw_line.strip()
            if not stripped or len(stripped.split(",")) != 3:
                f.write(raw_line + "\n")
                continue
            param_type, param_key, _ = [p.strip() for p in stripped.split(",", 2)]
            # remove surrounding quotes if any
            param_key = param_key.strip('"')
            param_type = param_type.strip('"')

            # Only replace 'parameter' lines. Use mirror_replacements first, then param_dict.
            if param_type == "parameter":
                # if this param is a mirror target and we have a computed replacement, use it
                if param_key in mirror_replacements:
                    if param_key in seen_params:
                        continue
                    new_line = f'"{param_type}","{param_key}",{mirror_replacements[param_key]}\n'
                    f.write(new_line)
                    seen_params.add(param_key)
                    continue

                # otherwise, if present in param_dict, write optimized value
                if param_key in param_dict:
                    if param_key in seen_params:
                        continue
                    new_line = f'"{param_type}","{param_key}",{param_dict[param_key]}\n'
                    f.write(new_line)
                    seen_params.add(param_key)
                    continue

            # default: write original line
            f.write(raw_line + "\n")
    logging.info(f"临时参数文件生成：{output_path}")

def run_pvt_simulation(param_file: str) -> str:
    """
    调用赛题仿真脚本run_opt_command.sh，执行PVT仿真，返回结果文件路径
    输入：param_file - 优化后的参数文件路径
    输出：summary_path - 仿真结果总结文件（Results4_summary.csv）路径
    """
    # 1. 清理并创建临时结果目录
    if os.path.exists(RESULTS_DIR):
        import shutil
        shutil.rmtree(RESULTS_DIR)
    os.makedirs(RESULTS_DIR)
    
    # 2. 构建赛题仿真命令（匹配run_opt_command.sh参数格式，第八章）
    sim_command = [
        "sh", SIM_SCRIPT,
        "--ae_lib", "2025_EDA_case1",  # 赛题给定的Lib名（蓝色部分，固定）
        "--ae_cell", "OPA",            # 赛题给定的Cell名（固定）
        "--ae_view", "schematic",      # 赛题给定的View名（固定）
        "--mde_cell", "OPA_LoopGain",  # 赛题给定的TestBench名（固定）
        "--mde_view", "spe_statel_corner",  # 赛题给定的MDE视图（固定）
        "--output_path", RESULTS_DIR,  # 仿真结果输出路径（绿色部分，自定义）
        "--output_file", "sim_log.log",# 仿真日志文件（自定义）
        "--param_file", param_file     # 优化后的参数文件（红色部分，HEBO生成）
    ]
    
    # 3. 执行仿真（超时30分钟，匹配赛题仿真环境）
    logging.info(f"执行PVT仿真：{' '.join(sim_command)}")
    try:
        result = subprocess.run(
            sim_command, capture_output=True, text=True, check=True, timeout=1800
        )
        logging.info(f"仿真日志：{result.stdout[-500:]}")
    except subprocess.CalledProcessError as e:
        logging.error(f"仿真失败（返回码{e.returncode}）：{e.stderr}")
        raise RuntimeError(f"PVT仿真失败：{e.stderr}")
    except subprocess.TimeoutExpired:
        logging.error("仿真超时（30分钟）")
        raise RuntimeError("PVT仿真超时")
    
    # 4. 检查结果文件（赛题要求的Results4_summary.csv）
    summary_path = os.path.join(RESULTS_DIR, "Results4_summary.csv")
    if not os.path.exists(summary_path):
        logging.error(f"仿真结果文件缺失：{summary_path}")
        raise FileNotFoundError(f"未找到Results4_summary.csv")
    return summary_path

def parse_simulation_results(summary_path: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    解析赛题仿真结果文件，提取PVT最坏情况的性能指标
    输入：summary_path - Results4_summary.csv路径
    输出：
        perf_dict - 性能指标字典（UGB、面积）
        constr_dict - 约束指标字典（PM、GM、DC Gain、I_OPA）
    """
    # 读取结果文件（赛题格式：Output列是指标名，Min/Max列是PVT最坏值）
    df = pd.read_csv(summary_path, index_col="Output", skipinitialspace=True)
    df.columns = df.columns.str.strip()  # 清理列名空格
    
    # 1. 提取约束指标（取PVT最坏情况，第八章评分标准）
    constr_dict = {
        "PM": df.loc["Phase Margin", "Min"],    # PM≥50°：取最小值（最坏）
        "GM": df.loc["Gain Margin", "Max"],    # GM≤-10dB：取最大值（最坏）
        "DC_Gain": df.loc["Gain db", "Min"],   # DC Gain≥80dB：取最小值（最坏）
        "I_OPA": df.loc["I OPA", "Max"]        # I_OPA≤3mA：取最大值（最坏）
    }
    # 单位转换：确保I_OPA为安培（赛题输出可能为mA，需转为A）
    if "mA" in str(df.loc["I OPA", "Max"]):
        constr_dict["I_OPA"] = float(df.loc["I OPA", "Max"].replace("mA", "")) * 1e-3
    else:
        constr_dict["I_OPA"] = float(df.loc["I OPA", "Max"])
    
    # 2. 提取目标指标（UGB取PVT最小值，面积需单独计算）
    perf_dict = {
        "UGB": float(df.loc["UGB", "Min"])  # UGB最大化：取PVT最小值（最坏）
    }
    return perf_dict, constr_dict

def calculate_total_area(param_df: pd.DataFrame) -> float:
    """
    按赛题第八章面积公式，计算总电路面积（单位：μm²）
    输入：param_df - HEBO生成的参数DataFrame
    输出：total_area - 总面积（所有器件面积之和）
    """
    total_area = 0.0
    # 遍历所有参数，按器件类型计算面积
    for col in param_df.columns:
        if "_" not in col:
            continue
        inst_name, param_type = col.split("_", 1)
        param_value = param_df[col].iloc[0]
        
        # 1. 晶体管面积：fw * L * m * 1.5（需匹配同一晶体管的多个参数）
        if inst_name.startswith(("M", "NM", "PM")) and param_type == "W":
            # 检查是否有对应L和m参数
            l_col = f"{inst_name}_L"
            m_col = f"{inst_name}_m"
            if l_col in param_df.columns and m_col in param_df.columns:
                fw = param_value
                L = param_df[l_col].iloc[0]
                m = int(round(param_df[m_col].iloc[0]))
                transistor_area = fw * L * m * AREA_COEFF["transistor"]
                total_area += transistor_area
                logging.debug(f"晶体管{inst_name}面积：{transistor_area:.2f}μm²")
        
        # 2. 电阻面积：segW * segL * 2（需匹配同一电阻的segW/segL）
        elif inst_name.startswith("R") and param_type == "segW":
            segL_col = f"{inst_name}_segL"
            if segL_col in param_df.columns:
                segW = param_value
                segL = param_df[segL_col].iloc[0]
                resistor_area = segW * segL * AREA_COEFF["resistor"]
                total_area += resistor_area
                logging.debug(f"电阻{inst_name}面积：{resistor_area:.2f}μm²")
        
        # 3. 电容面积：segW * segL * 1（需匹配同一电容的segW/segL）
        elif inst_name.startswith("C") and param_type == "segW":
            segL_col = f"{inst_name}_segL"
            if segL_col in param_df.columns:
                segW = param_value
                segL = param_df[segL_col].iloc[0]
                capacitor_area = segW * segL * AREA_COEFF["capacitor"]
                total_area += capacitor_area
                logging.debug(f"电容{inst_name}面积：{capacitor_area:.2f}μm²")
    
    logging.info(f"总电路面积：{total_area:.2f}μm²")
    return total_area

# --------------------------
# 3. 赛题适配的HEBO目标函数（obj）
# --------------------------
def obj(param_df: pd.DataFrame) -> np.ndarray:
    """
    赛题适配的HEBO目标函数：输入参数→输出“目标值+约束值”
    输入：param_df - HEBO生成的参数DataFrame（n_samples=1，列名如M1_W、M1_L、R1_seg）
    输出：np.ndarray - 形状(1, 2+4)，格式：[目标1（-UGB）, 目标2（面积）, 约束1（PM）, 约束2（GM）, 约束3（DC Gain）, 约束4（I_OPA）]
         注：HEBO要求“目标最小化”“约束c≤0可行”
    """
    try:
        # 步骤1：解析HEBO参数，转换为赛题格式
        param_dict = parse_hebo_params(param_df)
        
        # 步骤2：写入临时参数文件（适配赛题仿真脚本）
        write_param_file(param_dict, PARAM_TEMP_FILE)
        
        # 步骤3：执行PVT仿真，获取结果文件
        summary_path = run_pvt_simulation(PARAM_TEMP_FILE)
        
        # 步骤4：解析仿真结果，提取性能与约束指标
        perf_dict, constr_dict = parse_simulation_results(summary_path)
        
        # 步骤5：计算总电路面积（赛题第八章公式）
        total_area = calculate_total_area(param_df)
        
        # 步骤6：构建目标值（HEBO要求“最小化”，2个目标）
        # 目标1：-UGB（因UGB需最大化，转为负数值最小化）
        # 目标2：面积（直接最小化）
        objectives = np.array([
            [OBJ_UGB_WEIGHT * perf_dict["UGB"], OBJ_AREA_WEIGHT * total_area]
        ])
        
        # 步骤7：构建约束值（HEBO要求“c≤0可行”，4个约束）
        # 约束1：PM→50 - PM（PM≥50→c≤0）
        # 约束2：GM→GM - (-10)（GM≤-10→c≤0）
        # 约束3：DC Gain→80 - DC Gain（DC Gain≥80→c≤0）
        # 约束4：I_OPA→I_OPA - 3e-3（I_OPA≤3mA→c≤0）
        constraints = np.array([[
            PM_MIN - constr_dict["PM"],
            constr_dict["GM"] - GM_MAX,
            GAIN_MIN - constr_dict["DC_Gain"],
            constr_dict["I_OPA"] - IOPA_MAX
        ]])
        
        # 步骤8：拼接目标与约束，返回HEBO要求格式
        result = np.hstack([objectives, constraints])
        logging.info(f"obj函数输出：目标（-UGB={result[0][0]:.2e}, 面积={result[0][1]:.2f}），约束（PM={result[0][2]:.2f}, GM={result[0][3]:.2f}, DC Gain={result[0][4]:.2f}, I_OPA={result[0][5]:.2e}）")
        return result
    
    except Exception as e:
        # 仿真/计算失败时，返回“极差结果”（HEBO会自动规避）
        logging.error(f"obj函数执行失败：{str(e)}")
        return np.array([[np.inf, np.inf, 1e6, 1e6, 1e6, 1e6]])  # 目标无穷大，约束全违反