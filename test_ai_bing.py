import numpy as np
import pandas as pd
import os
import logging
import sys
import csv
from typing import Dict, List, Tuple
import threading # 用于在文件名中添加线程/进程ID
from joblib import Parallel, delayed # <<< 导入并行库
# Assuming these imports are correct based on the user's file structure
# and the optimisation.py file exists alongside test.py
# If HEBO is installed system-wide, the sys.path modification might not be needed
current_dir = os.path.dirname(os.path.abspath(__file__))
hebo_root = os.path.join(current_dir, 'HEBO')
if hebo_root not in sys.path:
    sys.path.append(hebo_root)

# Try importing HEBO components; handle potential errors if paths are wrong
try:
    from hebo.design_space import DesignSpace
    from hebo.optimizers.bo import BO
    from hebo.optimizers.general import GeneralBO
except ImportError as e:
    logging.error(f"Failed to import HEBO components: {e}")
    logging.error(f"Please ensure HEBO library is in the path: {sys.path}")
    sys.exit(1)

# Assuming optimisation.py is in the same directory or Python path
try:
    from optimization import SimulatePlatform, read_parameters
except ImportError as e:
    logging.error(f"Failed to import from optimization.py: {e}")
    logging.error("Please ensure optimization.py is in the same directory as test.py or in the Python path.")
    sys.exit(1)


logger = logging.getLogger(__name__) # Use __name__ for logger
# Configure basic logging if not already configured elsewhere
if not logger.hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


PARAMS_BASE_DIR = current_dir
REDUCED_INSTANCES_FILE = os.path.join(current_dir, 'reduced_instances.txt')
BASE_PARAM_FILE = os.path.join(current_dir, 'case1_extractcdfVal_0.txt')
MIRROR_PAIRS_PATH = os.path.join(current_dir, 'mirror_pairs.txt')

# --- Existing Functions from test.py (convert_parameters, extract_parameters, build_design_space, parse_hebo_params, write_param_file) ---
# It's good practice to keep them here or import them if they were in a separate utility module.
# For brevity, assuming they exist as defined in the user's `test.py` file.

def convert_parameters(params_dict):
    """
    convert the parameter dictionary units to micrometers (u) and remove unit symbols.
    Conversion rules: 1n = 0.001u, keep the numeric value as is.
    """
    converted_dict = {}
    for inst, params in params_dict.items():
        converted_params = {}
        for param, value in params.items():
            # process params（l、w、fw、segW、segL） - Added 'w' here
            if param in ['l', 'w', 'fw', 'segW', 'segL']:
                # Ensure value is treated as string for parsing
                value_str = str(value)
                # get numeric value and unit
                num_str = ''.join([c for c in value_str if c.isdigit() or c == '.'])
                unit = ''.join([c for c in value_str if c.isalpha()])

                # convert to micrometers（u）
                try:
                    num = float(num_str)
                    if unit == 'n':
                        converted_num = num * 0.001  # convert nanometers to micrometers
                    elif unit == 'u' or not unit: # Handle 'u' or no unit explicitly
                        converted_num = num
                    else:
                        logger.warning(f"Unexpected unit '{unit}' for {inst}_{param}={value_str}. Assuming base unit.")
                        converted_num = num # Default to treating as base unit if unknown

                    # keep reasonable decimal places (avoid scientific notation)
                    converted_params[param] = round(converted_num, 6)
                except ValueError:
                     logger.error(f"Could not convert numeric part '{num_str}' from {inst}_{param}={value_str} to float.")
                     converted_params[param] = 0.0 # Assign a default or handle error appropriately

            # process params without unit (m is integer)
            elif param == 'm':
                 try:
                    converted_params[param] = int(value)
                 except ValueError:
                    logger.error(f"Could not convert multiplier '{value}' for {inst}_{param} to int.")
                    converted_params[param] = 1 # Assign a default multiplier

            # Added handling for 'seg' based on PDF - assuming it's an integer
            elif param == 'seg':
                 try:
                    converted_params[param] = int(value)
                 except ValueError:
                    logger.error(f"Could not convert segment '{value}' for {inst}_{param} to int.")
                    converted_params[param] = 1 # Assign a default segment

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
    # Check if files exist
    if not os.path.exists(REDUCED_INSTANCES_FILE):
        logger.error(f"File not found: {REDUCED_INSTANCES_FILE}")
        return {}
    if not os.path.exists(BASE_PARAM_FILE):
        logger.error(f"File not found: {BASE_PARAM_FILE}")
        return {}

    # 1. read reduced_instances.txt，get instance names to extract parameters
    reduced_instances = []
    try:
        with open(REDUCED_INSTANCES_FILE, "r", encoding="utf-8") as f:
            for line in f:
                inst_name = line.strip()
                if inst_name:  # skip empty lines
                    reduced_instances.append(inst_name)
    except IOError as e:
        logger.error(f"Error reading {REDUCED_INSTANCES_FILE}: {e}")
        return {}

    # 2. parse case1_extractcdfVal_0.txt and store all parameters in a temporary dictionary
    temp_params = {}
    try:
        with open(BASE_PARAM_FILE, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for parts in reader:
                 # Check if the row has the expected format
                if len(parts) == 3 and parts[0].strip('"') == "parameter":
                    param_key = parts[1].strip('"')  # e.g. "NM7_l"
                    param_value = parts[2].strip('"')  # e.g. "805n"
                    temp_params[param_key] = param_value
                # else: # Optionally log skipped lines
                #     if parts: logger.debug(f"Skipping line in {BASE_PARAM_FILE}: {','.join(parts)}")

    except IOError as e:
        logger.error(f"Error reading {BASE_PARAM_FILE}: {e}")
        return {}
    except csv.Error as e:
        logger.error(f"CSV error reading {BASE_PARAM_FILE}: {e}")
        return {}


    # 3. organize parameters by instance name into the target dictionary structure
    result_dict = {}
    possible_params = ["m", "w", "l", "fw", "segW", "segL", "seg"] # Added 'seg' based on PDF
    for inst in reduced_instances:
        result_dict[inst] = {}
        for param in possible_params:
            param_key = f"{inst}_{param}"
            if param_key in temp_params:
                result_dict[inst][param] = temp_params[param_key]

    # 4. convert units to micrometers (u) and remove unit symbols
    result_dict_converted = convert_parameters(result_dict) # Pass the original structure

    return result_dict_converted # Return the dictionary with numerical values in micrometers

def build_design_space(initial_params_dict: dict) -> DesignSpace:
    """
    Builds the HEBO DesignSpace based on the initial parameter dictionary
    and the ranges specified in the competition PDF.
    """
    params_list = []
    # Use the keys from the processed initial_params_dict which should contain
    # all relevant instances after reading reduced_instances.txt.
    for inst in initial_params_dict.keys():
        # Infer parameter existence and types from typical naming conventions and PDF
        # Transistors (assuming N* or P* prefix)
        if inst.startswith('N') or inst.startswith('P'):
            # Multiplier (m) - Integer [1, 20] [cite: 80, 685]
            params_list.append({'name': f"{inst}_m", 'type': 'int', 'lb': 1, 'ub': 20})
            # Length (l) - Numeric [0.13um, 10um] [cite: 79, 80, 684, 685]
            params_list.append({'name': f"{inst}_l", 'type': 'num', 'lb': 0.13, 'ub': 10.0})
            # Finger Width (fw) - Numeric [0.13um, 20um] [cite: 79, 80, 684, 685]
            # Also handle 'w' if it appears instead of 'fw'
            params_list.append({'name': f"{inst}_fw", 'type': 'num', 'lb': 0.13, 'ub': 20.0})
            # Add 'w' with the same range if it exists for transistors in some cases
            params_list.append({'name': f"{inst}_w", 'type': 'num', 'lb': 0.13, 'ub': 20.0})

        # Resistors (assuming R* prefix)
        elif inst.startswith('R'):
             # Segment (seg) - Integer [1, 20] [cite: 80, 685] - NOTE: PDF table uses 'Seg', but code uses 'seg'. Assuming 'seg'.
            params_list.append({'name': f"{inst}_seg", 'type': 'int', 'lb': 1, 'ub': 20})
            # Width (W or segW) - Numeric [0.13um, 20um] [cite: 80] - Assuming W refers to width here. PDF doesn't explicitly list W for Resistor, but L. Let's assume W and L exist.
            # Using segW as seen in user's code.
            params_list.append({'name': f"{inst}_segW", 'type': 'num', 'lb': 0.13, 'ub': 20.0})
             # Length (L or segL) - Numeric [0.13um, 20um] [cite: 80] - Using segL as seen in user's code.
            params_list.append({'name': f"{inst}_segL", 'type': 'num', 'lb': 0.13, 'ub': 20.0})

        # Capacitors (assuming C* prefix)
        elif inst.startswith('C'):
             # Width (W or segW) - Numeric [0.13um, 20um] [cite: 80] - PDF lists L, assuming W also exists and follows typical range. Using segW as in user code.
            params_list.append({'name': f"{inst}_segW", 'type': 'num', 'lb': 0.13, 'ub': 20.0})
            # Length (L or segL) - Numeric [0.13um, 20um] [cite: 80, 685] - Using segL as in user code.
            params_list.append({'name': f"{inst}_segL", 'type': 'num', 'lb': 0.13, 'ub': 20.0})
        else:
            logger.warning(f"Unknown instance type prefix for '{inst}'. Cannot determine parameter ranges.")

    # Remove duplicates that might arise from adding both 'w' and 'fw'
    seen_names = set()
    unique_params_list = []
    for param_def in params_list:
        if param_def['name'] not in seen_names:
            unique_params_list.append(param_def)
            seen_names.add(param_def['name'])
        # Handle cases where user code might use 'w' but PDF uses 'fw' for transistors
        # Keep 'fw' if 'w' is also present for the same transistor instance
        elif param_def['name'].endswith('_w') and f"{param_def['name'][:-2]}_fw" in seen_names:
             logger.debug(f"Parameter {param_def['name']} ignored, using {param_def['name'][:-2]}_fw instead based on PDF convention.")
             continue # Skip adding _w if _fw already added
        elif param_def['name'].endswith('_fw') and f"{param_def['name'][:-3]}_w" in seen_names:
             # Remove the previously added _w and add _fw
             unique_params_list = [p for p in unique_params_list if p['name'] != f"{param_def['name'][:-3]}_w"]
             unique_params_list.append(param_def)
             # Update seen_names - remove _w, add _fw
             seen_names.remove(f"{param_def['name'][:-3]}_w")
             seen_names.add(param_def['name'])
             logger.debug(f"Parameter {param_def['name'][:-3]}_w replaced with {param_def['name']} based on PDF convention.")


    logger.info(f"Successfully built search space with {len(unique_params_list)} optimization variables.")
    # Filter unique_params_list to only include parameters actually present in the initial_params_dict keys
    # This aligns the design space strictly with the parameters being extracted.
    initial_param_keys_flat = {f"{inst}_{param}" for inst, params in initial_params_dict.items() for param in params.keys()}
    final_params_list = [p for p in unique_params_list if p['name'] in initial_param_keys_flat]

    if not final_params_list:
        logger.error("Design space is empty. Check parameter extraction and naming conventions.")
        # Return an empty DesignSpace or raise an error
        return DesignSpace()

    logger.info(f"Final design space includes {len(final_params_list)} variables matching extracted parameters.")
    return DesignSpace().parse(final_params_list)

def parse_hebo_params(param_df: pd.DataFrame) -> Dict[str, str]:
    """
    Parses the DataFrame parameters generated by HEBO into the
    competition's required "device_parameter=value+unit" string format dictionary.
    Input: param_df - HEBO output parameter DataFrame (single row expected for obj)
    Output: param_dict - Competition parameter dictionary (key: device_parameter, value: string with unit)
    """
    if param_df.shape[0] != 1:
        logger.warning(f"Expected single row DataFrame in parse_hebo_params, got {param_df.shape[0]}. Using first row.")

    param_dict = {}
    row = param_df.iloc[0] # Get the first (and likely only) row as a Series

    for col_name, param_value in row.items():
        if "_" not in col_name:
            logger.warning(f"Invalid parameter name format: {col_name}, skipping.")
            continue
        inst_name, param_type = col_name.split("_", 1)

        # Add units based on competition rules (Chapter 5, Parameter Ranges table) [cite: 80, 685]
        # and matching the format expected by write_param_file/read_parameters
        if param_type in ["w", "l", "fw", "segW", "segL"]:
             # Transistor/Resistor/Capacitor dimensions, unit "u" (micrometers)
             # Round to avoid excessive precision/scientific notation issues
             param_dict[col_name] = f"{round(param_value, 6)}u"
        elif param_type == "m":
             # Transistor Multiplier, integer, no unit
             param_dict[col_name] = str(int(round(param_value)))
        elif param_type == "seg":
             # Resistor Segment, integer, no unit [cite: 80, 685]
            param_dict[col_name] = str(int(round(param_value)))
        else:
            logger.warning(f"Unknown parameter type: {param_type} for {col_name}, skipping unit addition.")
            param_dict[col_name] = str(param_value) # Store as string without unit if type unknown
    return param_dict


def write_param_file(param_dict: Dict[str, str], output_path: str) -> None:
    """
    Writes the HEBO-optimized parameters to a temporary file based on the
    initial parameter template, handling mirror pairs.
    Input: param_dict - Parsed competition parameters, output_path - Temporary parameter file path
    """
    # Check if base and mirror files exist
    if not os.path.exists(BASE_PARAM_FILE):
        logger.error(f"Base parameter file not found: {BASE_PARAM_FILE}")
        return

    if not os.path.exists(MIRROR_PAIRS_PATH):
        logger.warning(f"Mirror pairs file not found: {MIRROR_PAIRS_PATH}. Proceeding without mirroring.")
        mirror_params = {}
    else:
        # Read mirror pairs
        mirror_params = {}
        try:
            with open(MIRROR_PAIRS_PATH, "r", encoding="utf-8") as mf:
                reader = csv.reader(mf)
                for parts in reader:
                    if len(parts) == 2:
                        ref_inst, mirror_inst = parts[0].strip(), parts[1].strip()
                        # Assume mirror applies to m, l, w, fw based on original code context
                        for key in ["m", "l", "w", "fw"]:
                            ref_key = f"{ref_inst}_{key}"
                            mirror_key = f"{mirror_inst}_{key}"
                            mirror_params[mirror_key] = ref_key
        except IOError as e:
            logger.error(f"Error reading mirror pairs file {MIRROR_PAIRS_PATH}: {e}")
            mirror_params = {}  # Proceed without mirroring if file read fails
        except csv.Error as e:
            logger.error(f"CSV error reading mirror pairs file {MIRROR_PAIRS_PATH}: {e}")
            mirror_params = {}

    # Update param_dict to include mirrored values
    param_dict_copy = param_dict.copy()
    for mirror_key, ref_key in mirror_params.items():
        # Only add mirror value if the reference parameter exists in the optimized set
        # AND the mirror parameter itself is NOT being directly optimized
        if ref_key in param_dict_copy and mirror_key not in param_dict_copy:
            param_dict[mirror_key] = param_dict_copy[ref_key]
            logger.debug(f"Mirroring: Set {mirror_key} = {ref_key} value ({param_dict_copy[ref_key]})")
        # If both exist, prefer optimized value (no action needed)

    # Read initial parameter file template
    try:
        with open(BASE_PARAM_FILE, "r", encoding="utf-8") as f_base:
            base_rows = list(csv.reader(f_base))
    except IOError as e:
        logger.error(f"Error reading base parameter file {BASE_PARAM_FILE}: {e}")
        return
    except csv.Error as e:
        logger.error(f"CSV error reading base parameter file {BASE_PARAM_FILE}: {e}")
        return

    # Write the new parameter file, substituting values
    seen_params = set()
    try:
        with open(output_path, "w", encoding="utf-8", newline='') as f_out:
            writer = csv.writer(f_out, quoting=csv.QUOTE_MINIMAL)  # safer default
            for parts in base_rows:
                if len(parts) == 3:
                    param_type_base = parts[0].strip().strip('"')
                    param_key_base = parts[1].strip().strip('"')
                    original_value = parts[2]

                    # Substitute if it's a 'parameter' type and in our optimized/mirrored dict
                    if param_type_base == "parameter" and param_key_base in param_dict:
                        if param_key_base not in seen_params:
                            # Write the modified line: keep quotes around type and key, write value as-is (no extra quotes)
                            # Use writer to handle commas, but we want quotes around first two fields to match original format
                            # So build the row manually preserving expected quoting
                            f_out.write(f'"{param_type_base}","{param_key_base}",{param_dict[param_key_base]}\n')
                            seen_params.add(param_key_base)
                        else:
                            # Duplicate parameter line in template: skip writing duplicate optimized value
                            continue
                    else:
                        # Write the original line preserving original formatting
                        # Reconstruct row exactly as in template
                        # If original parts had quotes, preserve them by joining with commas
                        f_out.write(",".join(parts).rstrip('\n') + '\n')
                else:
                    # Write non-standard lines as-is (join parts if any)
                    if parts:
                        f_out.write(",".join(parts).rstrip('\n') + '\n')
                    else:
                        f_out.write('\n')

        logger.info(f"Generated temporary parameter file: {output_path}")

    except IOError as e:
        logger.error(f"Error writing temporary parameter file {output_path}: {e}")

# --- Global SimulatePlatform Instance (Optional) ---
# Initialize it once if it can be reused for multiple evaluations within obj
# Ensure thread-safety if using parallel execution frameworks with HEBO
try:
    # These values might need adjustment based on the actual competition case
    sim_platform_global = SimulatePlatform(
        ae_lib="input_2025_Competition_lib_name", # From PDF [cite: 93, 466, 698, 711, 921]
        ae_cell="input_OPA",                 # From PDF [cite: 94, 467, 700, 713, 922]
        ae_view="input_schematic",           # From PDF [cite: 95, 468, 701, 715, 923]
        mde_cell="input_OPA_LoopGain",       # From PDF [cite: 96, 469, 702, 716, 924]
        mde_view="input_spe_statel_corner",  # From PDF [cite: 97, 470, 703, 717, 925]
        output_path="./output_hebo", # Use a dedicated output path for HEBO runs
        output_file="results_hebo.txt" # Use a dedicated output file
    )
    logger.info("Global SimulatePlatform initialized.")
except NameError:
    logger.error("SimulatePlatform class not found. Make sure optimization.py is imported correctly.")
    sim_platform_global = None
except Exception as e:
    logger.error(f"Error initializing SimulatePlatform: {e}")
    sim_platform_global = None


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
                if area > 0: logger.debug(f"Area - Transistor {inst}: fw={fw}, l={l}, m={int(m)} -> area_part={area}")

            elif inst.startswith('R'): # Resistor 
                # PDF formula: W * L * 2. Assuming W=segW, L=segL here.
                area = segW * segL * 2
                total_area += area
                if area > 0: logger.debug(f"Area - Resistor {inst}: segW={segW}, segL={segL} -> area_part={area}")

            elif inst.startswith('C'): # Capacitor 
                # PDF formula: W * L * 1. Assuming W=segW, L=segL here.
                area = segW * segL * 1
                total_area += area
                if area > 0: logger.debug(f"Area - Capacitor {inst}: segW={segW}, segL={segL} -> area_part={area}")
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
    这是在并行进程中执行的函数。
    """
    index, param_series = param_series_tuple
    current_pid = os.getpid()
    current_tid = threading.get_ident() # 获取进程/线程ID，用于创建唯一文件名
    temp_param_file = None # 确保在 finally 中可访问

    try:
        logger.info(f"Evaluating (Index {index}, PID {current_pid}, TID {current_tid})")

        # --- 为此进程/线程创建本地的仿真器实例 ---
        # 确保输出路径是唯一的，以避免冲突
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

        # 1. 计算面积
        area = calculate_area(param_series)
        if not np.isfinite(area):
            logger.warning(f"Area calculation failed (Index {index}). Setting penalty.")
            area = 1e10

        # 2. 准备参数文件
        param_dict_for_file = parse_hebo_params(param_series.to_frame().T)

        # 3. 写入唯一的临时参数文件
        temp_param_file = os.path.join(PARAMS_BASE_DIR, f"temp_params_{current_pid}_{current_tid}_{index}.txt")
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
        pm = scores.get('PM', 0.0)
        gm = scores.get('GM', 0.0)
        dc_gain = scores.get('DCGain', 0.0)
        i_opa = scores.get('IOPA', 0.0)

        logger.info(f"Scores (Index {index}): UGB={ugb:.2e}, Area={area:.2f}, PM={pm:.2f}, GM={gm:.2f}, DCGain={dc_gain:.2f}, IOPA={i_opa:.3f}")

        if not all(np.isfinite([ugb, pm, gm, dc_gain, i_opa])):
            logger.warning(f"Non-finite score(s) detected (Index {index}).")
            raise ValueError("Non-finite simulation score")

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
    HEBO 的目标函数 (已优化)。
    使用 joblib 在多个进程上并行运行 `evaluate_single_point`。
    """

    # HEBO 建议的参数点数量 (例如 8)
    num_suggestions = params_df.shape[0]
    
    # 设置并行运行的任务数
    # 设为建议的数量，或CPU核心数，取较小者。
    # -1 表示使用所有核心。
    # n_parallel_jobs = -1 
    # 或者，精确匹配建议数：
    n_parallel_jobs = num_suggestions
    
    # 准备任务列表 (传递 (index, row) 元组)
    tasks = [delayed(evaluate_single_point)(item) for item in params_df.iterrows()]

    logger.info(f"Dispatching {len(tasks)} simulation jobs in parallel (n_jobs={n_parallel_jobs})...")
    
    # backend="multiprocessing" (多进程) 通常对于黑盒仿真器更安全
    # backend="threading" (多线程) 在仿真器是I/O密集型或能释放GIL时更快
    # 我们优先使用 "multiprocessing" 保证安全
    results = Parallel(n_jobs=n_parallel_jobs, backend="multiprocessing")(tasks)
    
    logger.info("All simulation jobs for this iteration completed.")

    results_array = np.array(results)
    return results_array

# --- Main Execution (Optional - for testing obj function directly) ---
def main():
    try:
        # 1. Extract initial parameters to build the space
        initial_params_num = extract_parameters()
        if not initial_params_num:
            logger.error("Failed to extract initial parameters.")
            return
        logger.info(f"Extracted initial parameters (numerical, micrometers):\n{initial_params_num}")

        # 2. Build design space based on extracted parameters
        design_space = build_design_space(initial_params_num)
        if not design_space.paras:
             logger.error("Design space construction failed or is empty.")
             return

        # 3. Sample some parameters from the design space (for testing obj)
        num_samples = 2
        logger.info(f"Sampling {num_samples} parameter set(s) from the design space...")
        sample_df = design_space.sample(num_samples)
        logger.info(f"Sampled DataFrame for obj function:\n{sample_df.to_string()}")


        # 4. Call the objective function with the sample
        logger.info("Calling obj function with the sample...")
        eval_results = obj(sample_df)

        # 5. Print the results returned by obj
        logger.info(f"Results returned by obj function (shape: {eval_results.shape}):")
        logger.info("Columns: [-UGB, Area, 50-PM, GM+10, 80-DCGain, IOPA-3]")
        logger.info(f"\n{eval_results}")

        # Example of how to interpret the results for the first sample
        if eval_results.shape[0] > 0:
            first_result = eval_results[0]
            print("\n--- Interpretation of first sample result ---")
            print(f"  Input Params:\n{sample_df.iloc[0].to_string()}")
            print(f"  -UGB (Objective 1): {first_result[0]:.4f} (Implied UGB: {-first_result[0]:.4f})")
            print(f"  Area (Objective 2): {first_result[1]:.4f}")
            print(f"  Constraint 1 (50-PM <= 0): {first_result[2]:.4f} (Implied PM: {50.0 - first_result[2]:.4f})")
            print(f"  Constraint 2 (GM+10 <= 0): {first_result[3]:.4f} (Implied GM: {first_result[3] - 10.0:.4f})")
            print(f"  Constraint 3 (80-DCGain <= 0): {first_result[4]:.4f} (Implied DCGain: {80.0 - first_result[4]:.4f})")
            print(f"  Constraint 4 (IOPA-3 <= 0): {first_result[5]:.4f} (Implied IOPA: {first_result[5] + 3.0:.4f} mA)")
            print("--- End Interpretation ---")


    except Exception as e:
        logger.exception(f"An error occurred in main execution: {e}")
import time # <<< 确保导入 time

def main():
    try:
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
        # 'model_name': 'gpy' (高斯过程) 是多目标优化的良好默认值
        opt_config = {
            'model_name': 'gpy', 
            'num_epochs': 100,  # 内部代理模型的训练轮数
            'num_restarts': 5   # GP 超参数优化的重启次数
        }
        
        opt = GeneralBO(
            space=design_space, 
            num_obj=num_obj, 
            num_constr=num_constr, 
            model_config=opt_config
        )

        # 5. 定义优化循环参数
        num_iterations = 50       # 总共的 BO 迭代次数
        suggestions_per_iter = 8  # 每次迭代“建议”多少个点 (并行评估)
        
        logger.info(f"--- Starting HEBO Optimization ---")
        logger.info(f"Iterations: {num_iterations}, Suggestions per iteration: {suggestions_per_iter}")
        logger.info(f"Total simulations to run: {num_iterations * suggestions_per_iter}")

        start_time = time.time()

        for i in range(num_iterations):
            logger.info(f"--- Iteration {i+1}/{num_iterations} ---")
            
            # 6. 获取建议 (HEBO 的“智能”部分)
            rec_df = opt.suggest(n_suggestions=suggestions_per_iter)
            
            # 7. 评估建议 (调用我们优化的并行 `obj` 函数)
            eval_results = obj(rec_df)
            
            # 8. 将结果“喂”回给优化器
            opt.observe(rec_df, eval_results)
            
            # (可选) 打印当前最佳结果
            if opt.y is not None and len(opt.y) > 0:
                y_data = opt.y
                # 检查约束 (c1..c4 <= 0)
                feasible_mask = (y_data[:, num_obj:] <= 0).all(axis=1)
                
                if feasible_mask.any():
                    feasible_points = y_data[feasible_mask][:, :num_obj]
                    # 找到可行解中的帕累托前沿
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
        logger.info(f"Total optimization time: {end_time - start_time:.2f} seconds")

        # 9. 提取并保存最终的帕累托前沿
        if opt.y is not None and len(opt.y) > 0:
            y_data = opt.y
            x_data = opt.X # 对应的参数
            
            feasible_mask = (y_data[:, num_obj:] <= 0).all(axis=1)
            
            if feasible_mask.any():
                feasible_x_df = x_data[feasible_mask]
                feasible_y = y_data[feasible_mask]

                # 从所有可行解中提取最终的帕累托前沿
                dom_matrix = Dominator().calc_domination_matrix(feasible_y[:, :num_obj], None)
                is_optimal = (dom_matrix >= 0).all(axis = 1)
                
                final_pareto_x_df = feasible_x_df.iloc[is_optimal]
                final_pareto_y = feasible_y[is_optimal]

                logger.info(f"Found {len(final_pareto_y)} total feasible Pareto optimal points.")
                
                # 将结果保存到 CSV
                results_df = final_pareto_x_df.copy()
                results_df['obj_neg_UGB'] = final_pareto_y[:, 0]
                results_df['obj_Area'] = final_pareto_y[:, 1]
                # (可选) 保存约束裕量
                results_df['const_PM_margin'] = final_pareto_y[:, 2] # 50-PM
                results_df['const_GM_margin'] = final_pareto_y[:, 3] # GM+10
                results_df['const_DCGain_margin'] = final_pareto_y[:, 4] # 80-DCGain
                results_df['const_IOPA_margin'] = final_pareto_y[:, 5] # IOPA-3
                
                results_filename = "hebo_pareto_results.csv"
                results_df.to_csv(results_filename, index=False)
                logger.info(f"Saved final Pareto results to {results_filename}")

            else:
                logger.warning("Optimization finished, but no feasible solutions were found.")
        
    except Exception as e:
        logger.exception(f"An error occurred in main optimization: {e}")


if __name__ == "__main__":
    # ... (保留 if __name__ == "__main__": 中现有的文件检查) ...
    
    # 确保检查文件后调用的是 *新* 的 main 函数
    essential_files = [REDUCED_INSTANCES_FILE, BASE_PARAM_FILE]
    missing_files = [f for f in essential_files if not os.path.exists(f)]
    if missing_files:
       logger.error("Essential files missing, cannot run optimization:")
       for f in missing_files:
           logger.error(f" - {f}")
    else:
       # 运行优化
       main()