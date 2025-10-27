import numpy as np
import pandas as pd
import os
import logging
import sys
import csv
from typing import Dict, List, Tuple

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
            mirror_params = {} # Proceed without mirroring if file read fails
        except csv.Error as e:
             logger.error(f"CSV error reading mirror pairs file {MIRROR_PAIRS_PATH}: {e}")
             mirror_params = {}

    # Update param_dict to include mirrored values
    # Create a copy to iterate over while modifying the original
    param_dict_copy = param_dict.copy()
    for mirror_key, ref_key in mirror_params.items():
         # Only add mirror value if the reference parameter exists in the *optimized* set
         # AND the mirror parameter itself is NOT being directly optimized
        if ref_key in param_dict_copy and mirror_key not in param_dict_copy:
            param_dict[mirror_key] = param_dict_copy[ref_key]
            logger.debug(f"Mirroring: Set {mirror_key} = {ref_key} value ({param_dict_copy[ref_key]})")
        elif ref_key in param_dict_copy and mirror_key in param_dict_copy:
             # If both ref and mirror are optimized, HEBO might assign different values.
             # Log a warning, but let HEBO's direct optimization take precedence.
            #  logger.warning(f"Both reference ({ref_key}) and mirror ({mirror_key}) parameters are in the optimization set. Using HEBO's value for {mirror_key}.")
        # No need to log if ref_key isn't in param_dict_copy, as it means the ref wasn't optimized.


    # Read initial parameter file template
    try:
        with open(BASE_PARAM_FILE, "r", encoding="utf-8") as f_base:
            base_lines = f_base.readlines()
    except IOError as e:
        logger.error(f"Error reading base parameter file {BASE_PARAM_FILE}: {e}")
        return

    # Write the new parameter file, substituting values
    seen_params = set()
    try:
        with open(output_path, "w", encoding="utf-8") as f_out:
            writer = csv.writer(f_out, quoting=csv.QUOTE_NONE, escapechar='\\') # Avoid adding extra quotes
            reader = csv.reader(base_lines) # Read lines using csv reader to handle potential commas in values correctly
            for parts in reader:
                if len(parts) == 3:
                    param_type_base, param_key_base, _ = parts
                    param_type_base = param_type_base.strip('"')
                    param_key_base = param_key_base.strip('"')

                    # Substitute if it's a 'parameter' type and in our optimized/mirrored dict
                    if param_type_base == "parameter" and param_key_base in param_dict:
                        if param_key_base not in seen_params:
                            # Write the modified line with quotes around type and key, but not value
                            writer.writerow([f'"{param_type_base}"', f'"{param_key_base}"', param_dict[param_key_base]])
                            seen_params.add(param_key_base)
                        # else: # Skip duplicate parameter lines in the template
                             # logger.debug(f"Skipping duplicate write for {param_key_base} in template.")
                    else:
                        # Write the original line as is, preserving original formatting
                        f_out.write(",".join(parts).rstrip('\n') + '\n')
                else:
                     # Write non-CSV or incorrectly formatted lines directly
                     if parts: # Avoid writing empty lines if base_lines contained them incorrectly
                        f_out.write(",".join(parts).rstrip('\n') + '\n')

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


def obj(params_df: pd.DataFrame) -> np.ndarray:
    """
    Objective function for HEBO.
    Takes parameters suggested by HEBO, runs the simulation, calculates objectives
    (minimize -UGB, minimize Area) and constraints (<= 0), and returns them.
    """
    if sim_platform_global is None:
        logger.error("SimulatePlatform is not initialized. Cannot run objective function.")
        # Return penalties for all objectives and constraints for all suggestions
        num_suggestions = params_df.shape[0] # eg. 5
        # Objectives: -UGB, Area. Constraints: 50-PM, GM+10, 80-DCGain, IOPA-3
        num_metrics = 2 + 4
        # Use large values for minimization objectives and positive values for constraints
        penalties = np.array([[1e10, 1e10, 1e6, 1e6, 1e6, 1e6]] * num_suggestions)
        return penalties

    results = []
    current_pid = os.getpid() # Get process ID for unique filenames

    for index, row in params_df.iterrows(): # Iterate over each suggested parameter set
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


if __name__ == "__main__":
    # Check if essential files exist before running main
     essential_files = [REDUCED_INSTANCES_FILE, BASE_PARAM_FILE]
     missing_files = [f for f in essential_files if not os.path.exists(f)]
     if missing_files:
         logger.error("Essential files missing, cannot run main test:")
         for f in missing_files:
             logger.error(f" - {f}")
     elif sim_platform_global is None:
          logger.error("SimulatePlatform could not be initialized, cannot run main test.")
     else:
         main()