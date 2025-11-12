# utils.py：公共工具函数，供 optimization_multi.py 和 HEBO_muti_EDA.py 调用
import multiprocessing
import time
import signal
import pyAether as ae
import multiprocessing
import time
import signal
import os
from typing import Dict, Optional, Callable, List, Tuple
import re
import argparse
import shutil
import numpy as np

def merge_files(file_list, output_file):
    """Merge multiple files into a single output file"""
    with open(output_file, 'w') as output:
        for file_name in file_list:
            with open(file_name, 'r') as input_file:
                output.write(input_file.read())
                output.write("\n\n")
def monitor_processes(processes, status_queue, timeout=3600):
    """
    修改后的监控函数：
    - 只监控进程是否存活 (is_alive)。
    - 不再从 status_queue 中 .get() 任何数据。
    - 确保在返回前 .join() 所有已完成的进程。
    """
    print(f"Main process started [PID={multiprocessing.current_process().pid}]")
    start_time = time.time()
    
    def handle_signal(signum, frame):
        print("\nTermination signal received, stopping child processes...")
        for p in processes:
            if p.is_alive():
                p.terminate()
        exit(1)
    
    signal.signal(signal.SIGINT, handle_signal)
    
    # --- 修正开始 ---
    # 主监控循环
    while time.time() - start_time < timeout:
        
        # 1. 检查有多少进程仍在运行
        active_count = sum(1 for p in processes if p.is_alive())
        
        # 2. 如果所有进程都结束了
        if active_count == 0:
            print("All child processes completed!")
            
            # 3. (关键) 必须 join() 所有进程，以确保它们完全退出
            #    并已将所有数据刷新到队列中，然后才能返回。
            print("Joining all child processes...")
            for p in processes:
                p.join() # 等待进程完全终止
            
            return True # 成功返回
        
        # 4. 如果还有进程在运行，短暂休眠后继续检查
        time.sleep(1)
    # --- 修正结束 ---
    
    # --- 以下是旧代码中保留的超时逻辑 ---
    print(f"\nTimeout warning: {timeout} seconds reached, terminating remaining processes")
    for p in processes:
        if p.is_alive():
            p.terminate() # 强制终止
            p.join() # 等待终止完成
    return False

def copy_multi_process_libs(args, ae_parallel=4):
    """原 HEBO_muti_EDA.py 中的 copy_multi_process_libs 函数，迁移至此（补充参数默认值）"""
    for i in range(ae_parallel):
        lib_name = args.ae_lib + f"_task{i}"
        ret = ae.aeCopyLib(args.ae_lib, lib_name)
        if ret:
            print(f"==== Copy {args.ae_lib} to {lib_name} success!!!")
        else:
            print(f"==== Copy {args.ae_lib} to {lib_name} failed!!!")

def extract_params(lib, cell, view, param_file_name):
    cv = ae.dbOpenCV(lib, cell, view)
    if(cv is None):
        print("dbOpenCV failed !!!")
        return

    with open(param_file_name, 'w') as param_file:
        insts = cv.instances
        for inst in insts:
            # print("=====start ", inst.name, "=====")
            if (inst.name[0] == "R"  or  inst.name[0] == 'r'):
                retVal = ae.aeEmyInstGetParameter('segW', inst)
                strlog = f"parameter, {inst.name}_segW, {retVal}\n"
                param_file.write(strlog)

                retVal = ae.aeEmyInstGetParameter('segL', inst)
                strlog = f"parameter, {inst.name}_segL, {retVal}\n"
                param_file.write(strlog)

            elif (inst.name[0] == "C"  or  inst.name[0] == 'c'):
                retVal = ae.aeEmyInstGetParameter('l', inst)
                strlog = f"parameter, {inst.name}_l, {retVal}\n"
                param_file.write(strlog)

            elif (str(inst.name).startswith("PM")  or  str(inst.name).startswith("NM")):
                retVal = ae.aeEmyInstGetParameter('m', inst)
                strlog = f"parameter, {inst.name}_m, {retVal}\n"
                param_file.write(strlog)

                retVal = ae.aeEmyInstGetParameter('l', inst)
                strlog = f"parameter, {inst.name}_l, {retVal}\n"
                param_file.write(strlog)

                retVal = ae.aeEmyInstGetParameter('fw', inst)
                strlog = f"parameter, {inst.name}_fw, {retVal}\n"
                param_file.write(strlog)

            else:
                # print(f"==== Instance {inst.name} no params need extract.")
                continue

            # print("=====finish ", inst.name, "=====")
    ae.dbCloseCV(cv)

def param_convert(s: str) -> float:
    """
    Convert a string with unit to micrometers (\u03bcm).
    Supported units: 
        'u' or '\u03bcm' for micrometers (default unit)
        'n' or 'nm' for nanometers
        No unit indicates meters
    Supports scientific notation (e.g., '1.5e-3u') and sign prefixes
    
    Parameters:
        s (str): Input string with optional unit
    Returns:
        float: Value converted to micrometers
    Raises:
        ValueError: For unrecognized units or invalid number formats
    """
    # Regular expression pattern to match optional sign, number (with scientific notation), and optional unit
    pattern = r'^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([a-zA-Z]*)\s*$'
    match = re.match(pattern, s)
    
    # Handle cases where input doesn't match expected pattern
    if not match:
        raise ValueError(f"Unparseable input format: '{s}'")
    
    # Extract number and unit components from matched groups
    number_str, unit = match.groups()
    
    try:
        # Convert number string to float (supports scientific notation)
        value = float(number_str)
    except ValueError:
        raise ValueError(f"Invalid number format: '{number_str}'")
    
    # Normalize unit string: lowercase and replace micro symbol (\u03bc) with 'u'
    unit = unit.lower().replace('\u03bc', 'u').replace('m', '')
    
    # Convert value based on detected unit
    if unit == '' or unit == 'u':  # No unit (meters) or micrometers
        return value if unit == 'u' else value * 1e6
    elif unit == 'n':  # Nanometers
        return value * 0.001
    else:
        raise ValueError(f"Unrecognized unit: '{unit}'. Supported units: 'u' (micrometers), 'n' (nanometers), or no unit (meters)")

class Parameter:
    """Represents an optimization parameter with constraints"""
    def __init__(
        self,
        name: str,
        param_type: str = 'continuous',
        value: float = None,
        min_val: float = None,
        max_val: float = None,
        is_dummy: bool = False
    ):
        self.name = name
        self.type = param_type
        self.value = value
        self.min = min_val
        self.max = max_val
        self.is_dummy = is_dummy

    def format_value(self, value: float) -> str:
        """Format value according to parameter type and unit"""
        if self.type == 'integer':
            return str(int(round(value)))
        else:
            if (value < 1.0):
                return f"{value * 1000}n"
            else:
                return f"{value}u"

    def format(self) -> str:
        """Format value according to parameter type and unit"""
        if self.type == 'integer':
            return str(int(round(self.value)))
        else:
            if (self.value < 1.0):
                return f"{self.value * 1000}n"
            else:
                return f"{self.value}u"

    def normalize(self, value: float) -> float:
        """Normalize a value to [0, 1] range based on parameter bounds"""
        if self.max == self.min:
            return 0.0  # Avoid division by zero
        return (value - self.min) / (self.max - self.min)

    def denormalize(self, norm_value: float) -> float:
        """Convert a normalized value back to the original range"""
        return self.min + norm_value * (self.max - self.min)
    
def read_parameters(file_name, dummy_devices: List[str] = None) -> Dict[str, Parameter]:
    """Read parameters from a configuration file"""
    parameters = {}
    if dummy_devices is None:
        dummy_devices = []

    with open(file_name, 'r') as param_file:
        lines = param_file.readlines()
        for line in lines:
            fields = line.strip().replace('"', '').replace(" ", "").split(',')
            # save_file_path = "~/Desktop/param_opti.txt"
            # save_file_path_1 = os.path.expanduser(save_file_path)
            # with open(save_file_path_1, 'w') as f:
            #     f.write(f"change_qian:{line}")
            #     f.write("\n\n")
           # print(f"{fields}")
            if fields[0] == "parameter":
                name = fields[1]
                index = name.rfind("_")
                inst_name = fields[1][:index]
                param_name = name[(index+1):]

                # Check if this is a dummy device
                is_dummy = inst_name in dummy_devices
            
                if param_name == "m":
                    min_val = 1
                    max_val = 20
                    param_value = float(fields[2])
                    if (int(round(param_value)) < min_val) or (int(round(param_value)) > max_val):
                        RuntimeError(f'The param {param_name} of instance {inst_name} is out of range [{min_val}, {max_val}]!!!')
                    param = Parameter(name, 'integer', param_value, min_val, max_val, is_dummy)
                else:
                    min_val = 0.13
                    max_val = 20.0
                    param_value = param_convert(fields[2])
                    if (param_value < min_val) or (param_value > max_val):
                        RuntimeError(f'The param {param_name} of instance {inst_name} is out of range [{min_val}, {max_val}]!!!')
                    param = Parameter(name, 'continuous', param_value, min_val, max_val, is_dummy)
                parameters[name] = param
        print(f'==== Read {len(parameters)} parameters successfully, param file: {file_name} ====\n')


    return parameters

class SimulatePlatform:
    """Platform for circuit optimization using Aether tools"""
    def __init__(
        self,
        ae_lib: str = None,
        ae_cell: str = None,
        ae_view: str = None,
        mde_cell: str = None,
        mde_view: str = None,
        output_path: str = None,
        output_file: str = None,
        dummy_params: Dict[str, Parameter] = None
    ):
        self.origin_lib = ae_lib
        self.ae_lib = ae_lib
        self.ae_cell = ae_cell
        self.ae_view = ae_view
        self.mde_cell = mde_cell
        self.mde_view = mde_view
        self.output_path = output_path
        self.output_file = output_file
        self.dummy_params = dummy_params or {}
        self.best_fitness = 1e10
        self.best_iter = 0
        self.best_path = ''
        self.iter_count = 0  # Track iterations
        self.param_mapping = {}  # original param ---> reduced param
        self.reverse_mapping = {}  # Reverse mapping from reduced to original parameters
        self.base_ugb = 0.0
        self.base_area = 0.0

        if os.path.exists(self.output_path):
            shutil.rmtree(self.output_path)
            print(f"delete old dir: {self.output_path}")
    
        os.makedirs(self.output_path, exist_ok=True)
        print(f"create new dir: {self.output_path}")
        

    def calc_area(self):
        """Compute total area of the chip"""
        cv = ae.dbOpenCV(self.ae_lib, self.ae_cell, self.ae_view)
        if not cv:
            raise RuntimeError(f'ae.dbOpenCV({self.ae_lib}, {self.ae_cell}, {self.ae_view}) failed, please check !!!')

        insts = cv.instances
        self.total_area = 0.0
        for inst in insts:
            if (inst.name[0] == "R"  or  inst.name[0] == 'r'):
                # segW * segL * segments * 2.0
                segW = str(ae.aeEmyInstGetParameter('segW', inst))
                segL = str(ae.aeEmyInstGetParameter('segL', inst))
                segments = str(ae.aeEmyInstGetParameter('segments', inst))
                r_area = param_convert(segW) * param_convert(segL) * float(segments) * 2.0
                # print(f'======== {inst.name} area:  {segW} * {segL} * {segments} * 2.0 = {r_area}')
                self.total_area += r_area

            elif (inst.name[0] == "C"  or  inst.name[0] == 'c'):
                # fw * l* m * 1.0
                fw = str(ae.aeEmyInstGetParameter('fw', inst))
                l = str(ae.aeEmyInstGetParameter('l', inst))
                m = str(ae.aeEmyInstGetParameter('m', inst))
                c_area = param_convert(fw) * param_convert(l) * float(m)
                # print(f'======== {inst.name} area:  {fw} * {l} * {m} * 1.0 = {c_area}')
                self.total_area += c_area

            elif (str(inst.name).startswith("PM")  or  str(inst.name).startswith("NM")):
                # fw * l * m * 1.5
                fw = str(ae.aeEmyInstGetParameter('fw', inst))
                l = str(ae.aeEmyInstGetParameter('l', inst))
                m = str(ae.aeEmyInstGetParameter('m', inst))
                m_area = param_convert(fw) * param_convert(l) * float(m) * 1.5
                # print(f'======== {inst.name} area:  {fw} * {l} * {m} * 1.5 = {m_area}')
                self.total_area += m_area

            else:
                continue
                # print(f'======== {inst.name} area:  not counted!!! ==========================')
        print(f'\n==== total area:  {self.total_area}')
        ae.dbCloseCV(cv)


    def set_params(self, reduced_params: Dict[str, Parameter], values: np.ndarray):
        """Apply parameter values to the circuit design"""
        cv = ae.dbOpenCV(self.ae_lib, self.ae_cell, self.ae_view)
        if not cv:
            raise RuntimeError(f'ae.dbOpenCV({self.ae_lib}, {self.ae_cell}, {self.ae_view}) failed')

        # Map reduced parameter values back to original parameters
        reduced_param_items = list(reduced_params.items())

        # Apply parameter values
        for i, (reduced_name, param) in enumerate(reduced_param_items):
            # Get all original parameters corresponding to this reduced parameter
            original_params = self.reverse_mapping.get(reduced_name, [reduced_name])
            for orig_name in original_params:
                # Parse instance name and parameter name
                index = orig_name.rfind("_")
                inst_name = orig_name[:index]
                param_name = orig_name[(index+1):]

                instId = ae.dbFindInst(cv=cv, name=inst_name)
                if not instId:
                    print(f'Warning: Instance {inst_name} not found')
                    continue

                formatted_value = param.format_value(values[i])
                # print(f"Set {inst_name} {param_name} = {formatted_value}")

                # Set params
                ret = ae.cdfSetParam(instId, param_name, formatted_value)
                if not ret:
                    print(f'Warning: Set {orig_name}={formatted_value} failed')

        # Set dummy parameters to their minimum values
        for dummy_name, dummy_param in self.dummy_params.items():
            # Parse instance name and parameter name
            index = dummy_name.rfind("_")
            inst_name = dummy_name[:index]
            param_name = dummy_name[(index+1):]
            
            instId = ae.dbFindInst(cv=cv, name=inst_name)
            if not instId:
                print(f'Warning: Dummy instance {inst_name} not found')
                continue
            
            # Set dummy parameter to minimum value
            formatted_value = dummy_param.format_value(dummy_param.min)
            ret = ae.cdfSetParam(instId, param_name, formatted_value)
            if not ret:
                print(f'Warning: Set dummy {dummy_name}={formatted_value} failed')
            # else:
            #     print(f'Set dummy {dummy_name} to minimum value: {formatted_value}')

        save_result = ae.dbCheckAndSaveDesign(cv)
        print(f'Design save result: {save_result}')
        ae.dbCloseCV(cv)

    def only_set_params(self, params: Dict[str, Parameter]):
        """Apply parameter values to the circuit design"""
        cv = ae.dbOpenCV(self.ae_lib, self.ae_cell, self.ae_view)
        if not cv:
            raise RuntimeError(f'ae.dbOpenCV({self.ae_lib}, {self.ae_cell}, {self.ae_view}) failed')

        param_items = list(params.items())
        # Apply parameter values
        for i, (orig_name, param) in enumerate(param_items):
            # Parse instance name and parameter name
            index = orig_name.rfind("_")
            inst_name = orig_name[:index]
            param_name = orig_name[(index + 1):]

            instId = ae.dbFindInst(cv=cv, name=inst_name)
            if not instId:
                print(f'Warning: Instance {inst_name} not found')
                continue

            formatted_value = param.format_value(param.value)
            # print(f"Set {inst_name} {param_name} = {formatted_value}")

            # Set params
            ret = ae.cdfSetParam(instId, param_name, formatted_value)
            if not ret:
                print(f'Warning: Set {orig_name}={formatted_value} failed')

        save_result = ae.dbCheckAndSaveDesign(cv)
        print(f'Design save result: {save_result}')
        ae.dbCloseCV(cv)


    def normalize_values(self, reduced_params: Dict[str, Parameter], real_values: np.ndarray) -> np.ndarray:
        """Normalize real parameter values to [0, 1] range"""
        normalized_values = np.zeros_like(real_values)
        reduced_param_items = list(reduced_params.items())
        
        for i, (name, param) in enumerate(reduced_param_items):
            normalized_values[i] = param.normalize(real_values[i])
            
        return normalized_values




    def evaluate(self) -> Dict[str, float]:
        """Run simulation and collect results"""

        # Create unique output directory for this evaluation
        self.iter_count += 1
        eval_path = f"{self.output_path}/iter_{self.iter_count}"

        # compute area
        self.calc_area()

        # open mde
        mde = ae.MdeSession.open(self.ae_lib, self.mde_cell, self.mde_view)
        if mde:
            print(f"\n==== iter {self.iter_count} ae.MdeSession.open({self.ae_lib}, {self.mde_cell}, {self.mde_view}) successfully ====")
        else:
            print(f"\n==== iter {self.iter_count} ae.MdeSession.open({self.ae_lib}, {self.mde_cell}, {self.mde_view}) failed. Reason: {ae.MdeSession.staticLastError()}")
            return ""

        print(f'\n==== iter {self.iter_count} Project directory: {mde.getSetting().getProjectDirectory()}')
        setting = mde.getSetting()
        print(f'\n==== iter {self.iter_count} Current settings: {setting}')
        # print(f'\n==== SPE outputs: {setting.getAllSpeOutputs()}')
	
        if (mde.createSimulationNetlist()):
            print("Creating simulation netlist succeeds.")
        else:
            print("Creating simulation netlist fails.")
 
        # Execute simulation
        scores = {}
        print(f"\n==== iter {self.iter_count} Begin simulate ====")
        result = mde.netlistAndRun()
        if result:
            print(f"\n==== iter {self.iter_count} Simulation completed successfully ====")
        else:
            print(f'\n==== iter {self.iter_count} Simulation failed. Reason: {mde.lastError()}')
            mde.close()
            return scores
	    
        if not result.isValid():
            print(f'\n==== iter {self.iter_count} Invalid results. Reason: {result.lastError()}')
            mde.close()
            return scores
	    
        # Save results in CSV format
        result.saveResultsToDir(eval_path)
        if not result.isValid():
            print(f'\n==== iter {self.iter_count} Results are invalid. Reason: {result.lastError()}')
            mde.close()
            return scores
        

        # Copy simulation log file
        src_path = f"{mde.getSetting().getProjectDirectory()}/{self.ae_lib}/{self.mde_cell}/{self.mde_view}/Results/{result.name()[len('Results'):]}"
        try:
            shutil.copy2(f"{src_path}/emy2netlist.log", f"{eval_path}/emy2netlist.log")
        except Exception as e:
            print(f"Failed to copy emy2netlist.log, details: {str(e)}")
    
        if mde.close():
            print(f"==== iter {self.iter_count} Succeeds in closing MDE ====")
        else:
            print(f"==== iter {self.iter_count} Fails to close MDE, reason: {mde.lastError()}")

        # Combine results into single log file
        print(f'\n==== iter {self.iter_count} Result name: {result.name()}')
        merge_files([f"{eval_path}/{result.name()}_summary.csv"], f"{eval_path}/{self.output_file}")

        # Save simulation result
        with open(f"{eval_path}/{self.output_file}", 'r') as csvfile:
            with open(f"{eval_path}/result.txt", 'w') as f:
                import csv
                reader = csv.DictReader(csvfile)
                for row in reader:
                    if (row['Output'] == "Phase_Margin") or (row['Output'] == "Gain_db") or (row['Output'] == "UGB"):
                        strlog = f"{row['Output']} {row['Min']}\n"
                        f.write(strlog)
                        if row['Min'] == '':
                            scores[row['Output']] = -float("inf")
                        else:
                            scores[row['Output']] = float(row['Min'])
                    elif (row['Output'] == "Gain_Margin") or (row['Output'] == "I_OPA"):
                        strlog = f"{row['Output']} {row['Max']}\n"
                        f.write(strlog)
                        if row['Max'] == '':
                            scores[row['Output']] = float("inf")
                        else:
                            scores[row['Output']] = float(row['Max'])
                    else:
                        continue

                # save total area
                strlog = f"Total_Area {self.total_area}\n"
                scores['Total_Area'] = self.total_area
                f.write(strlog)

        # Save params
        extract_params(self.ae_lib, self.ae_cell, self.ae_view, f"{eval_path}/params.txt")
        print(f"\n========== Evaluation result of iter {self.iter_count} ==========")
        print(f"====== UGB          : {scores['UGB']} Hz")
        print(f"====== Phase_Margin : {scores['Phase_Margin']} deg")
        print(f"====== Gain_db      : {scores['Gain_db']} db")
        print(f"====== Gain_Margin  : {scores['Gain_Margin']} deg")
        print(f"====== I_OPA        : {scores['I_OPA'] * 1000.0} mA")
        print(f"====== Total_Area   : {scores['Total_Area']} um^2\n")
        return scores


    def optimization_objective(self, normalized_values: np.ndarray, 
                            reduced_params: Dict[str, Parameter]) -> float:
        """Objective function for optimization"""

        real_values = self.denormalize_values(reduced_params, normalized_values)

        # Run simulation and get performance score
        self.set_params(reduced_params, real_values)  # set params
        scores = self.evaluate()

        # Compute fitness
        fitness = 0.0
        phase_margin = scores['Phase_Margin']
        if (phase_margin == -float("inf")):
            fitness += 1e9
        elif (phase_margin < 0.1):
            fitness += 1e7
        elif (phase_margin < 50.0):      # constraint PM >= 50
            fitness += (1e6 * (50.0 - phase_margin) / 50.0 + 1e6)   # 1e6 ~ 2e6

        gain_margin = scores['Gain_Margin']
        if (gain_margin == float("inf")):
            fitness += 1e9
        elif (gain_margin > -0.1):
            fitness += 1e7
        elif (gain_margin > -10.0):      # constraint GM <= -10
            fitness += (1e6 * (10.0 + gain_margin) / 10.0 + 1e6)    # 1e6 ~ 2e6

        gain_db = scores['Gain_db']
        if (gain_db == -float("inf")):
            fitness += 1e9
        elif (gain_db < 0.1):
            fitness += 1e7
        elif (gain_db < 80.0):           # constraint |Gain| >= 80 db
            fitness += (1e6 * (80 - gain_db) / 80.0 + 1e6)          # 1e6 ~ 2e6

        if (scores['I_OPA'] == float("inf")):
            fitness += 1e9
        elif (scores['I_OPA'] > 0.003):  # constraint I_OPA <= 3 mA
            fitness += 1e6

        if (scores['UGB'] == -float("inf")):
            fitness += 1e9

        if (fitness > 1e8):
            print(f"==== iter {self.iter_count} fitness: {fitness}")
            return fitness

        # Expected UGB to be large
        ugb = scores['UGB']
        if (self.base_ugb < 1.0):
            self.base_ugb = ugb
        fitness -= (ugb / self.base_ugb * 150.0)

        # Expected small area
        area = scores['Total_Area']
        if (self.base_area < 1.0):
            self.base_area = area
        fitness += (area / self.base_area * 250.0)

        print(f"==== iter {self.iter_count} fitness: {fitness}")

        # Track best fitness
        if (fitness < self.best_fitness):
            self.best_fitness = fitness
            self.best_iter = self.iter_count
            self.best_path = f"{self.output_path}/iter_{self.iter_count}"
            print(f"New best score: {fitness}")

            with open(f"{self.output_path}/best_result.txt", 'w') as best_f:
                best_f.write(f"Best iter    : {self.best_iter}\n")
                best_f.write(f"Best path    : {self.best_path}\n")
                best_f.write(f"UGB          : {scores['UGB']} Hz\n")
                best_f.write(f"Phase_Margin : {scores['Phase_Margin']} deg\n")
                best_f.write(f"Gain_db      : {scores['Gain_db']} db\n")
                best_f.write(f"Gain_Margin  : {scores['Gain_Margin']} deg\n")
                best_f.write(f"I_OPA        : {scores['I_OPA'] * 1000.0} mA\n")
                best_f.write(f"Total_Area   : {scores['Total_Area']} um^2\n")
                best_f.write(f"Fitness      : {fitness}\n")

        return fitness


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
    parser.add_argument('--param_file', required=True, help='Parameter file path')
    parser.add_argument('--output_path', required=True, help='Output directory path')
    parser.add_argument('--output_file', required=True, help='Output file name')
    parser.add_argument('--symmetry_devices', default='', 
                        help='Symmetry devices in format "(inst1,inst2,inst3),(inst4,inst5)"')
    parser.add_argument('--dummy_devices', default='', 
                        help='Dummy devices in format "inst1,inst2,inst3"')

    # Optimization parameters
    parser.add_argument('--max_iter', type=int, default=100,
                        help='Maximum number of iterations')
    parser.add_argument('--pop_size', type=int, default=300,
                        help='Population size for differential evolution')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose output for debugging')
    parser.add_argument('--set_params', action='store_true',
                        help='Set parameters using specific param_file')
    parser.add_argument('--evaluate', action='store_true',
                        help='Simulate using specific parameters')
    parser.add_argument('--use_algorithm_de', action='store_true',
                        help='Using the DE algorithm to optimize parameters')

    return parser.parse_args()
