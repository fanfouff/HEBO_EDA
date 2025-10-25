import os
import shutil
import subprocess
import logging
import csv
import numpy as np
import pandas as pd

# 确保HEBO库在Python路径中
# 假设HEBO文件夹与此脚本在同一目录下
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'HEBO')))

try:
    from hebo.design_space.design_space import DesignSpace
    from hebo.optimizers.hebo import HEBO
    from hebo.optimizers.util import get_pareto_front
except ImportError:
    print("error:Please ensure HEBO library is installed and accessible in PYTHONPATH.")
    sys.exit(1)

# --- 1. 全局配置与常量 ---

# --- 仿真脚本配置 ---
# 请根据您的环境修改这些路径
SIM_SCRIPT = './run_opt_command.sh'  # 赛题提供的仿真脚本 
REDUCED_INST_FILE = 'reduced_instances.txt' # 包含要优化的器件实例名称
BASE_PARAM_FILE = './case1_extractcdfVal_0.txt' # 包含所有参数的初始文件 [cite: 97]

# --- 赛题输入参数 (来自PDF P7/P14) ---
# 这些参数需要传递给 run_opt_command.sh [cite: 90-94, 465-469]
AE_LIB = "input_2025_Competition_lib_name"
AE_CELL = "input_OPA"
AE_VIEW = "input_schematic"
MDE_CELL = "input_OPA_LoopGain"
MDE_VIEW = "input_spe_statel_corner"

# --- 优化结果目录 ---
RESULTS_BASE_DIR = './sim_results' # 存放每次迭代的仿真结果
PARAMS_BASE_DIR = './sim_params'   # 存放每次迭代生成的参数文件

# --- 赛题约束 (来自PDF P18)  ---
PM_MIN = 50.0       # 相位裕度 (PM) > 50°
GM_MAX = -10.0      # 增益裕度 (GM) <= -10dB
GAIN_MIN = 80.0     # 直流增益 (DC Gain) > 80dB
IOPA_MAX = 3e-3     # 工作电流 (I_OPA) <= 3mA

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("optimization.log"),
                              logging.StreamHandler(sys.stdout)])
logger = logging.getLogger()

# --- 2. 原始辅助函数 (来自用户) ---

def convert_parameters(params_dict):
    """
    (用户提供的函数)
    convert the parameter dictionary units to micrometers (u) and remove unit symbols.
    Conversion rules: 1n = 0.001u, keep the numeric value as is.
    """
    converted_dict = {}
    for inst, params in params_dict.items():
        converted_params = {}
        for param, value in params.items():
            if param in ['l', 'fw', 'segW', 'segL']:
                num_str = ''.join([c for c in value if c.isdigit() or c == '.'])
                unit = ''.join([c for c in value if c.isalpha()])
                num = float(num_str)
                if unit == 'n':
                    converted_num = num * 0.001
                else:
                    converted_num = num
                converted_params[param] = round(converted_num, 6)
            elif param == 'm':
                converted_params[param] = int(value)
        
        converted_dict[inst] = converted_params
    return converted_dict

def extract_parameters(reduced_inst_file, base_param_file) -> (dict, dict):
    """
    (修改自用户函数)
    get parameters from file and return as dictionary.
    返回:
    - initial_params_dict: 转换单位后的初始参数 {instance: {param: value}}
    - base_param_dict: 包含所有参数的原始文件字典 {key: [type, key, value_str]}
    """
    # 1. read reduced_instances.txt
    reduced_instances = []
    try:
        with open(reduced_inst_file, "r", encoding="utf-8") as f:
            for line in f:
                inst_name = line.strip()
                if inst_name:
                    reduced_instances.append(inst_name)
    except FileNotFoundError:
        logger.error(f"error cannot find: {reduced_inst_file}")
        sys.exit(1)

    # 2. parse base_param_file
    temp_params = {}
    base_param_dict = {}
    try:
        with open(base_param_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for parts in reader:
                if not parts or len(parts) != 3:
                    continue
                param_type, param_key, param_value = parts[0], parts[1], parts[2]
                if param_type == "parameter":
                    temp_params[param_key] = param_value
                base_param_dict[param_key] = parts # 存储原始行
    except FileNotFoundError:
        logger.error(f"error cannot find param file: {base_param_file}")
        sys.exit(1)

    # 3. organize parameters by instance name
    result_dict_raw = {}
    for inst in reduced_instances:
        result_dict_raw[inst] = {}
        for param in ["m", "l", "fw", "segW", "segL"]: # 假设的参数类型
            param_key = f"{inst}_{param}"
            if param_key in temp_params:
                result_dict_raw[inst][param] = temp_params[param_key]
    
    # 4. convert units
    initial_params_dict = convert_parameters(result_dict_raw)
    
    return initial_params_dict, base_param_dict

# --- 3. HEBO 流程辅助函数 (新增) ---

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
            elif param == 'fw': # 晶体管 宽度
                # 范围: 0.13um - 20um 
                params_list.append({'name': key, 'type': 'num', 'lb': 0.13, 'ub': 20.0})
            elif param == 'seg': # 电阻 Seg
                # 范围: 1, 2, ..., 20 (整数) 
                params_list.append({'name': key, 'type': 'int', 'lb': 1, 'ub': 20})
            elif param in ['segW', 'segL']: # 电阻/电容 宽度/长度
                # 范围: 0.13um - 20um 
                params_list.append({'name': key, 'type': 'num', 'lb': 0.13, 'ub': 20.0})
            else:
                logger.warning(f"unknown parameter '{param}' (from {key}) will be skipped.")

    logger.info(f"succeeded build search space, a total of {len(params_list)} optimization variables.")
    return DesignSpace.parse(params_list)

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
            logger.warning(f"来自HEBO的参数 {key} 在基础参数文件 {BASE_PARAM_FILE} 中未找到，将被忽略。")
            
    # 4. 写入新的参数文件
    if not os.path.exists(PARAMS_BASE_DIR):
        os.makedirs(PARAMS_BASE_DIR)
    new_file_path = os.path.join(PARAMS_BASE_DIR, f'params_{iter_id}.txt')
    
    try:
        with open(new_file_path, "w", encoding="utf-8", newline='') as f:
            writer = csv.writer(f, quoting=csv.QUOTE_ALL)
            writer.writerows(new_param_dict.values())
        
        logger.info(f"已生成新的参数文件: {new_file_path}")
        return new_file_path
    except IOError as e:
        logger.error(f"写入参数文件失败: {e}")
        raise

def run_simulation(param_file: str, iter_id: str) -> str:
    """
    调用赛题的 .sh 脚本执行仿真。
    [cite: 88-97, 463-475]
    """
    output_path = os.path.join(RESULTS_BASE_DIR, iter_id)
    summary_file = os.path.join(output_path, 'Results4_summary.csv')

    # 1. 清理并创建输出目录
    if os.path.exists(output_path):
        shutil.rmtree(output_path)
    os.makedirs(output_path)

    # 2. 构建命令
    command = [
        'sh', SIM_SCRIPT,
        '--ae_lib', AE_LIB,
        '--ae_cell', AE_CELL,
        '--ae_view', AE_VIEW,
        '--mde_cell', MDE_CELL,
        '--mde_view', MDE_VIEW,
        '--output_path', output_path,
        '--output_file', 'output.log',
        '--param_file', param_file
    ]
    
    logger.info(f"执行仿真: {' '.join(command)}")

    # 3. 执行仿真
    try:
        proc = subprocess.run(command, capture_output=True, text=True, check=True, timeout=1800) # 30分钟超时
        logger.info(f"仿真 {iter_id} STDOUT: {proc.stdout[-500:]}")
        logger.info(f"仿真 {iter_id} STDERR: {proc.stderr}")
    except subprocess.CalledProcessError as e:
        logger.error(f"仿真 {iter_id} 失败 (返回码 {e.returncode}):")
        logger.error(f"STDOUT: {e.stdout}")
        logger.error(f"STDERR: {e.stderr}")
        raise RuntimeError(f"仿真 {iter_id} 失败。")
    except subprocess.TimeoutExpired as e:
        logger.error(f"仿真 {iter_id} 超时。")
        raise RuntimeError(f"仿真 {iter_id} 超时。")
        
    # 4. 检查结果文件
    if not os.path.exists(summary_file):
        logger.error(f"仿真 {iter_id} 成功，但未找到结果文件: {summary_file}")
        raise FileNotFoundError(f"未找到结果文件: {summary_file}")
        
    logger.info(f"仿真 {iter_id} 成功，结果已保存至 {output_path}")
    return summary_file

def calculate_area(params_df: pd.DataFrame, all_inst_names: list) -> float:
    """
    根据HEBO的参数和赛题公式计算面积。
    
    """
    hebo_params = params_df.iloc[0].to_dict()
    
    # 重新按实例组织参数
    devices = {}
    for key, val in hebo_params.items():
        try:
            inst, param_name = key.split('_')
            if inst not in devices: devices[inst] = {}
            devices[inst][param_name] = val
        except ValueError:
            logger.warning(f"面积计算：无法解析参数键 '{key}'")

    total_area = 0.0
    
    # 遍历所有已知的实例名称
    for inst in all_inst_names:
        params = devices.get(inst, {})
        
        # 检查是否为晶体管 (有 fw, l, m)
        # 晶体管面积: fw * L * m * 1.5 
        if 'fw' in params and 'l' in params and 'm' in params:
            try:
                area = params['fw'] * params['l'] * params['m'] * 1.5
                total_area += area
            except TypeError:
                 logger.warning(f"计算晶体管 {inst} 面积时出错: {params}")

        # 检查是否为电阻/电容 (有 segW, segL)
        # 假设: 电阻 (W*L*2) 
        # 假设: 电容 (W*L*1) 
        # 我们采用更不利的电阻公式作为惩罚
        elif 'segW' in params and 'segL' in params:
            try:
                # 采用电阻公式 W*L*2 
                area = params['segW'] * params['segL'] * 2.0
                total_area += area
            except TypeError:
                logger.warning(f"计算电阻/电容 {inst} 面积时出错: {params}")
                
    logger.info(f"计算面积: {total_area}")
    return total_area

def parse_results(summary_file_path: str) -> (list, list):
    """
    解析 Results4_summary.csv 文件，提取约束和目标的最差情况值。
    [cite: 490-497, 556, 563]
    """
    try:
        df = pd.read_csv(summary_file_path, index_col=0, skipinitialspace=True)
        # 清理列名和索引中的多余空格
        df.columns = df.columns.str.strip()
        df.index = df.index.str.strip()
        
        # 确保 "Min", "Max" 列存在
        if 'Min' not in df.columns or 'Max' not in df.columns:
            logger.error(f"结果文件 {summary_file_path} 缺少 'Min' 或 'Max' 列。")
            logger.error(f"可用列: {df.columns.tolist()}")
            raise KeyError("缺少 'Min'/'Max' 列")

        # 1. 提取用于约束的"最差"性能值
        # PM > 50 -> 检查 Min 
        pm_worst = float(df.loc['Phase Margin', 'Min'])
        # GM <= -10 -> 检查 Max 
        gm_worst = float(df.loc['Gain Margin', 'Max'])
        # Gain > 80 -> 检查 Min 
        gain_worst = float(df.loc['Gain db', 'Min'])
        # I_OPA <= 3mA -> 检查 Max 
        iopa_worst = float(df.loc['I OPA', 'Max'])
        
        # 2. 提取用于目标的"最差"性能值
        # UGB 越大越好 -> 检查 Min (因为评分基于最坏情况) 
        ugb_worst = float(df.loc['UGB', 'Min'])

        # 3. 计算约束违反值 (HEBO要求 c(x) <= 0)
        c_pm = PM_MIN - pm_worst        # e.g., 50 - 60 = -10 (OK)
        c_gm = gm_worst - GM_MAX        # e.g., -8 - (-10) = 2 (Fail)
        c_gain = GAIN_MIN - gain_worst    # e.g., 80 - 90 = -10 (OK)
        c_iopa = iopa_worst - IOPA_MAX    # e.g., 4e-3 - 3e-3 = 1e-3 (Fail)

        constraints = [c_pm, c_gm, c_gain, c_iopa]
        objectives = [ugb_worst]
        
        logger.info(f"解析结果: PM_worst={pm_worst:.2f} (c={c_pm:.2f}), GM_worst={gm_worst:.2f} (c={c_gm:.2f})")
        logger.info(f"         Gain_worst={gain_worst:.2f} (c={c_gain:.2f}), IOPA_worst={iopa_worst:.2e} (c={c_iopa:.2e})")
        logger.info(f"         UGB_worst={ugb_worst:.2e}")
        
        return constraints, objectives

    except FileNotFoundError:
        logger.error(f"解析失败：找不到结果文件 {summary_file_path}")
        raise
    except KeyError as e:
        logger.error(f"解析失败：在 {summary_file_path} 中找不到键 {e}。")
        logger.error(f"可用索引: {df.index.tolist()}")
        raise
    except Exception as e:
        logger.error(f"解析结果时发生未知错误: {e}")
        raise

# --- 4. 主优化流程 ---

# 定义一个全局变量，用于存储迭代计数和基础参数字典
class OptimizationState:
    def __init__(self, base_param_dict, all_inst_names):
        self.iteration_counter = 0
        self.base_param_dict = base_param_dict
        self.all_inst_names = all_inst_names

def main():
    logger.info("--- 开始模拟电路自动尺寸优化 ---")
    
    # 1. 加载初始参数并构建搜索空间
    try:
        initial_params_dict, base_param_dict = extract_parameters(REDUCED_INST_FILE, BASE_PARAM_FILE)
        space = build_design_space(initial_params_dict)
        all_inst_names = list(initial_params_dict.keys())
    except Exception as e:
        logger.error(f"初始化失败: {e}")
        return

    # 2. 初始化优化状态
    state = OptimizationState(base_param_dict, all_inst_names)

    # 3. 定义目标函数 (作为闭包)
    def objective_func(params_df: pd.DataFrame) -> np.ndarray:
        """
        HEBO调用的目标函数。
        返回: np.ndarray, shape=(n_samples, num_obj + num_constr)
              [Obj1(-UGB), Obj2(Area), Constr1(PM), Constr2(GM), Constr3(Gain), Constr4(IOPA)]
        """
        state.iteration_counter += 1
        iter_id = f"iter_{state.iteration_counter}"
        
        try:
            # 1. 写参数文件
            param_file = write_param_file(params_df, state.base_param_dict, iter_id)
            
            # 2. 运行仿真
            summary_file = run_simulation(param_file, iter_id)
            
            # 3. 解析结果
            constraints, objectives = parse_results(summary_file)
            
            # 4. 计算面积
            area = calculate_area(params_df, state.all_inst_names)
            
            # 5. 组合HEBO的返回值
            # 目标: [-UGB (最小化), Area (最小化)]
            obj_values = np.array([[-objectives[0], area]])
            # 约束: [c_pm, c_gm, c_gain, c_iopa]
            constr_values = np.array([constraints])
            
            result = np.hstack((obj_values, constr_values))
            
            logger.info(f"Iter {iter_id}: Objs={obj_values.tolist()}, Constr={constr_values.tolist()}")

        except Exception as e:
            logger.error(f"迭代 {iter_id} 失败: {e}")
            # 失败时返回极差的值 (高目标值, 高约束违反)
            obj_values = np.array([[np.inf, np.inf]])
            constr_values = np.array([[1e6] * 4]) # 4个约束
            result = np.hstack((obj_values, constr_values))
            
        return result

    # 4. 初始化HEBO
    # 2个目标 (-UGB, Area), 4个约束 (PM, GM, Gain, IOPA)
    opt = HEBO(space=space, num_objective=2, num_constraint=4, rand_sample=20) # 增加初始随机采样点

    # 5. 评估并观察初始点 (非常重要)
    logger.info("--- 评估初始点 ---")
    
    # 构建初始点的DataFrame
    initial_point_flat = {}
    for inst, params in initial_params_dict.items():
        for param, value in params.items():
            key = f"{inst}_{param}"
            if key in space.para_names:
                initial_point_flat[key] = value
            
    initial_df = pd.DataFrame([initial_point_flat])
    
    # 运行一次目标函数以获取初始点的指标
    initial_metrics = objective_func(initial_df)
    opt.observe(initial_df, initial_metrics)
    logger.info(f"已观察初始点: Metrics={initial_metrics.tolist()}")

    # 6. 运行优化循环
    max_iter = 100 # 总迭代次数 (不含初始点)
    logger.info(f"--- 开始 {max_iter} 次迭代优化 ---")
    
    for i in range(max_iter):
        logger.info(f"--- [迭代 {i+1}/{max_iter}] (总计 {state.iteration_counter}) ---")
        try:
            rec_params_df = opt.suggest(n_suggestions=1)
            metrics = objective_func(rec_params_df)
            opt.observe(rec_params_df, metrics)
        except Exception as e:
            logger.error(f"迭代 {i+1} 中断: {e}")
            # 即使suggest/observe失败，也尝试继续
            continue
            
    logger.info("--- 优化循环结束 ---")

    # 7. 分析并打印最终结果
    try:
        all_params_df = opt.X
        all_metrics_np = opt.y
        
        # 提取目标和约束
        objectives = all_metrics_np[:, :2]  # [-UGB, Area]
        constraints = all_metrics_np[:, 2:] # [c_pm, c_gm, c_gain, c_iopa]
        
        # 筛选可行解 (所有约束 <= 0)
        is_feasible = (constraints <= 1e-6).all(axis=1) # 允许微小的容忍度
        
        if not np.any(is_feasible):
            logger.warning("未找到任何可行解。")
            logger.warning("将显示所有尝试过的点中约束违反最小的点：")
            # 找到约束违反总和最小的点
            constr_sum = np.maximum(0, constraints).sum(axis=1)
            best_infeasible_idx = np.argmin(constr_sum)
            best_params = all_params_df.iloc[best_infeasible_idx]
            best_metrics = all_metrics_np[best_infeasible_idx]
            logger.warning(f"  参数: {best_params.to_dict()}")
            logger.warning(f"  指标: Objs(UGB={-best_metrics[0]:.2e}, Area={best_metrics[1]:.2f}), Constr={best_metrics[2:].tolist()}")

        else:
            feasible_params_df = all_params_df[is_feasible]
            feasible_objectives = objectives[is_feasible]
            
            logger.info(f"共找到 {len(feasible_params_df)} 个可行解。")
            
            # 找到帕累托前沿
            pareto_mask = get_pareto_front(feasible_objectives)
            pareto_params_df = feasible_params_df.iloc[pareto_mask]
            pareto_objectives = feasible_objectives[pareto_mask]
            
            logger.info("--- 帕累托最优解 (Pareto Front) ---")
            for i in range(len(pareto_params_df)):
                params_dict = pareto_params_df.iloc[i].to_dict()
                objs = pareto_objectives[i]
                ugb_val = -objs[0] # 转换回正UGB
                area_val = objs[1]
                
                logger.info(f"解 {i+1}: UGB = {ugb_val:.4e}, Area = {area_val:.4f}")
                # 打印参数 (可以精简一下)
                # logger.info(f"  参数: {params_dict}")

            # 打印最佳UGB和最佳Area
            best_ugb_idx = np.argmax(feasible_objectives[:, 0] * -1) # 最大化UGB
            best_area_idx = np.argmin(feasible_objectives[:, 1])   # 最小化Area
            
            logger.info("--- 最佳单项解 (来自可行解) ---")
            logger.info(f"最佳 UGB: {(-feasible_objectives[best_ugb_idx][0]):.4e} (Area: {feasible_objectives[best_ugb_idx][1]:.4f})")
            logger.info(f"  参数: {feasible_params_df.iloc[best_ugb_idx].to_dict()}")
            
            logger.info(f"最佳 Area: {feasible_objectives[best_area_idx][1]:.4f} (UGB: {(-feasible_objectives[best_area_idx][0]):.4e})")
            logger.info(f"  参数: {feasible_params_df.iloc[best_area_idx].to_dict()}")

    except Exception as e:
        logger.error(f"分析最终结果时失败: {e}")

if __name__ == "__main__":
    # 确保基础目录存在
    if not os.path.exists(RESULTS_BASE_DIR):
        os.makedirs(RESULTS_BASE_DIR)
    if not os.path.exists(PARAMS_BASE_DIR):
        os.makedirs(PARAMS_BASE_DIR)
        
    main()
