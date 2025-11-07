#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Este é um script Python único que combina os seguintes arquivos:
1. config.py
2. counter.py
3. optimization.py (Placeholder)
4. utils.py (Placeholder)
5. get_graph.py (Como uma função, não executada por padrão)
6. param_reduce.py (Como uma função, não executada por padrão)
7. HEBO_muti_EDA.py (Script principal)

O script principal é HEBO_muti_EDA, que será executado quando este arquivo for chamado.
"""

# --- INÍCIO: Importações Consolidadas (de HEBO_muti_EDA e outros) ---
import os
import sys
import multiprocessing
import numpy as np
import pandas as pd
import logging
import copy
import csv
import time
import shutil
import argparse
import threading
from joblib import Parallel, delayed
from typing import Dict, List, Tuple

# Importações que podem exigir instalação (pip)
try:
    import pyAether as ae
    from pymoo.util.dominator import Dominator
    import torch
    # Do módulo HEBO (que o script espera estar em um subdiretório)
    # Adicionando o caminho HEBO como no script original
    current_dir_for_hebo = os.path.dirname(os.path.abspath(__file__))
    hebo_root = os.path.join(current_dir_for_hebo, 'HEBO')
    sys.path.append(hebo_root)
    from hebo.design_space import DesignSpace
    from hebo.optimizers.bo import BO
    from hebo.optimizers.general import GeneralBO
except ImportError as e:
    print(f"Erro de importação: {e}. Certifique-se de que todas as bibliotecas (pyAether, pymoo, torch, hebo) estão instaladas e acessíveis.")
    sys.exit(1)

logger = logging.getLogger()
# --- FIM: Importações Consolidadas ---


# --- INÍCIO: Conteúdo de config.py ---
# 基础目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 临时参数文件目录
# 输出目录结构
OUTPUT_DIR = {
    "graph": os.path.join(BASE_DIR, "output/graphs"),
    "reduce": os.path.join(BASE_DIR, "output/reduced"),
    "results": os.path.join(BASE_DIR, "output/results"),
    "temp": os.path.join(BASE_DIR, "output/temp"),
    "base": os.path.join(BASE_DIR, "case1_extractcdfVal_0.txt") # eg. ./case1_extractcdfVal_0.txt
}
OUTPUT_MUTI_DIR = {
    "graph": os.path.join(BASE_DIR, "output/graphs"),
    "reduce": os.path.join(BASE_DIR, "output/reduced"),
    "results": os.path.join(BASE_DIR, "output/results_muti"),
    "temp": os.path.join(BASE_DIR, "output/temp_muti"),
    "base": os.path.join(BASE_DIR, "case1_extractcdfVal_0.txt") # eg. ./case1_extractcdfVal_0.txt
}
# 确保输出目录存在
for dir_path in OUTPUT_DIR.values():
    if dir_path != OUTPUT_DIR["base"]:
        os.makedirs(dir_path, exist_ok=True)
for dir_path in OUTPUT_MUTI_DIR.values():
    if dir_path != OUTPUT_MUTI_DIR["base"]:
        os.makedirs(dir_path, exist_ok=True)
# --- FIM: Conteúdo de config.py ---


# --- INÍCIO: Conteúdo de counter.py ---
# 计数器文件路径
COUNTER_FILE = os.path.join(OUTPUT_DIR["temp"], "run_counter.txt")
# 临时参数文件保存目录
TEMP_PARAM_FILE_TEMPLATE = OUTPUT_DIR["temp"]
def get_next_run_number():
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
# --- FIM: Conteúdo de counter.py ---


# --- INÍCIO: Placeholders para 'optimization.py' e 'utils.py' ---

#!! IMPORTANTE: Substitua os placeholders abaixo pelo conteúdo real dos seus arquivos.

class SimulatePlatform:
    """
    !!! PLACEHOLDER para a classe SimulatePlatform (de optimization.py) !!!
    Substitua esta classe pela sua implementação real.
    """
    def __init__(self, ae_lib, ae_cell, ae_view, mde_cell, mde_view, output_path, output_file):
        logger.info(f"[PLACEHOLDER] Inicializando SimulatePlatform para {ae_lib}")
        # Armazene os argumentos conforme necessário
        self.ae_lib = ae_lib
        self.ae_cell = ae_cell
        self.mde_cell = mde_cell
        self.output_path = output_path
        # ...
        self.params = {}

    def only_set_params(self, parameters):
        """
        !!! PLACEHOLDER para only_set_params (de optimization.py) !!!
        """
        logger.info(f"[PLACEHOLDER] Definindo parâmetros... (primeiro parâmetro: {list(parameters.keys())[0] if parameters else 'Nenhum'})")
        # Armazene os parâmetros. A implementação real provavelmente faria
        # algo com os objetos Parameter.
        self.params = parameters

    def evaluate(self):
        """
        !!! PLACEHOLDER para evaluate (de optimization.py) !!!
        Este método DEVE retornar um dicionário com os resultados da simulação.
        """
        logger.warning("[PLACEHOLDER] Executando avaliação (simulada). Retornando resultados falsos.")
        
        # Retorne um dicionário de exemplo com resultados falsos para fins de teste
        # Gere alguns valores aleatórios para simular uma execução real
        example_ugb = np.random.uniform(500e6, 1.5e9)
        example_pm = np.random.uniform(30, 70)
        example_gm = np.random.uniform(-20, -5)
        example_gain_db = np.random.uniform(70, 100)
        example_iopa = np.random.uniform(1.5, 4.0)
        
        return {
            'UGB': example_ugb,
            'Phase_Margin': example_pm,
            'Gain_Margin': example_gm,
            'Gain_db': example_gain_db,
            'I_OPA': example_iopa
        }

def read_parameters(param_file_path, dummy_devices):
    """
    !!! PLACEHOLDER para read_parameters (de optimization.py) !!!
    Este método DEVE retornar um dicionário de objetos Parameter.
    """
    logger.info(f"[PLACEHOLDER] Lendo parâmetros de {param_file_path} (simulado).")
    # A implementação real analisaria o arquivo e criaria objetos Parameter.
    # Para este placeholder, retornamos um dicionário simples
    # que o 'only_set_params' do placeholder pode aceitar.
    # Isso simula a estrutura (embora não o tipo de objeto).
    return {"placeholder_param": "placeholder_value"}

def monitor_processes(processes, status_queue):
    """
    !!! PLACEHOLDER para monitor_processes (de utils.py) !!!
    Este método deve monitorar os processos e retornar um status.
    """
    logger.info(f"[PLACEHOLDER] Monitorando {len(processes)} processos (simulado).")
    # Implementação de simulação simples: apenas espere que todos os processos terminem.
    for p in processes:
        p.join() # Espere o processo terminar
    logger.info("[PLACEHOLDER] Todos os processos (simulados) terminaram.")
    return True # Indique sucesso

# --- FIM: Placeholders ---


# --- INÍCIO: Conteúdo de get_graph.py (envolvido em uma função) ---
def run_get_graph():
    """
    Executa a lógica de 'get_graph.py'.
    Extrai instâncias e topologia do design do Aether.
    """
    print("--- Executando a lógica de get_graph ---")
    targets = []  # save instance identifiers
    try:
        with open(os.path.join(OUTPUT_DIR["base"]), "r") as f:
            for line in f:
                # Read each line and extract the part after the comma
                part = line.strip().split(",")[1].strip('"')
                # Read "NM" prefix and extract "NM10"
                inst_identifier = part.split("_")[0]  # 修复缩进：与上一行保持同一层级（循环内）
                targets.append(inst_identifier)
        
        unique_inst_names = list(set(targets))

        with open(os.path.join(OUTPUT_DIR["graph"], "instances.txt"), "w") as out_f:
            for item in unique_inst_names:
                out_f.write(f"{item}\n")
        print(f"Instâncias únicas salvas em: {OUTPUT_DIR['graph']}/instances.txt")

        # Open design (ensure library, cell, and view are correct)
        cv = ae.dbOpenCV(lib="2025_EDA_case1", cell="OPA", view="schematic")
        if not cv:
            logger.error("Falha ao abrir o design '2025_EDA_case1/OPA/schematic' no pyAether.")
            return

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
        
        print(f"Informações de topologia salvas em: {OUTPUT_DIR['graph']}/graph_eda.txt")

    except FileNotFoundError:
        logger.error(f"Erro em run_get_graph: Arquivo base não encontrado em {OUTPUT_DIR['base']}")
    except Exception as e:
        logger.error(f"Erro ao executar run_get_graph: {e}")
# --- FIM: Conteúdo de get_graph.py ---


# --- INÍCIO: Conteúdo de param_reduce.py (envolvido em funções) ---
def parse_graph_file(file_path):
    """
    (de param_reduce.py)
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
    (de param_reduce.py)
    recognize simple current mirror structures based on device connection information.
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
                ref_tube = None
                mirror_tube = None
                
                if dev1_type == 'PMOS':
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

def run_param_reduce():
    """
    Executa a lógica de 'param_reduce.py'.
    Analisa o gráfico de topologia e identifica pares de espelhos de corrente.
    """
    print("--- Executando a lógica de param_reduce ---")
    # 1. parse the graph_eda.txt file
    graph_file = os.path.join(OUTPUT_DIR["graph"], "graph_eda.txt")
    try:
        device_connections = parse_graph_file(graph_file)
        print(f"Successfully parsed connection information for {len(device_connections)} devices\n")
    except FileNotFoundError:
        print(f"Error: File {graph_file} not found. Execute 'run_get_graph()' primeiro.")
        return
    except Exception as e:
        print(f"Error parsing file: {str(e)}")
        return

    # 2. identify current mirror structures
    current_mirrors_XX, current_mirrors = identify_current_mirrors(device_connections)
    if not current_mirrors_XX:
        print("No simple current mirror structures identified")
        # Mesmo que nenhum espelho seja encontrado, crie os arquivos de redução
        # para consistência downstream.
        
    # 3. output the reduced parameter list
    print("\nReduced parameter list for current mirror structures:")
    try:
        with open(os.path.join(OUTPUT_DIR["graph"], "instances.txt"), "r") as f:
            all_instances = [line.strip() for line in f.readlines() if line.strip()]
    except FileNotFoundError:
        print(f"Error: File {os.path.join(OUTPUT_DIR['graph'], 'instances.txt')} not found. Execute 'run_get_graph()' primeiro.")
        return

    with open(os.path.join(OUTPUT_DIR["reduce"], "reduced_instances.txt"), "w") as out_f:
        for item in all_instances:
            out_f.write(f"{item}\n")
    print("all_instances:", all_instances)
    print(f"Reduced instance list written to: {OUTPUT_DIR['reduce']}/reduced_instances.txt")
    
    print(f"reduce from total {len(all_instances)} to {len(all_instances) - len(current_mirrors)} (Esta lógica parece incorreta, apenas copiando instâncias)")

    with open(os.path.join(OUTPUT_DIR["reduce"], "mirror_pairs.txt"), "w") as f:
        for cm in current_mirrors:
            f.write(f"{cm[0]},{cm[1]}\n")
    print(f"Current mirror pairs written to: {OUTPUT_DIR['reduce']}/mirror_pairs.txt")
# --- FIM: Conteúdo de param_reduce.py ---


# --- INÍCIO: Conteúdo de HEBO_muti_EDA.py (Script Principal) ---
index_csv = 0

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
    parser.add_argument('--init_num', type=int, help='warm up num(never include init solve)',default=80)
    parser.add_argument('--iterations', type=int, default=20, help='Number of optimization iterations')

    parser.add_argument('--output_path', help='Output directory path',default = f"./case1_results")
    parser.add_argument('--best_param_file', help='File to save the best parameters found',default=f"{os.path.join(OUTPUT_MUTI_DIR['results'], 'best_results.csv')}")
    # parser.add_argument('--output_file', required=True, help='Output file name',default = "output.log")

    # Optional parameters
    
    parser.add_argument('--process', type=int, default=1,
                        help='Number of process') 
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose output for debugging')
    parser.add_argument('--copy', action='store_true',
                        help='Only copy lib')
    
    # Argumento adicionado para executar os scripts de pré-processamento
    parser.add_argument('--run_preprocessing', action='store_true',
                        help='Run graph extraction and parameter reduction before optimization.')

    return parser.parse_args()

def write_log_to_csv(log_data:Dict,x_path:str,y_path:str):
    """
    辅助函数，将单个评估日志附加到csv文件中。
    这是进程安全的,因为从主进程调用
    """
    global index_csv # Use the global index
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
        
        current_index = log_data.get('index', index_csv)
        if current_index == -1:
             current_index = index_csv
             
        # Write Y (results)
        file_exists_y = os.path.exists(y_path)
        with open(y_path, "a", newline='') as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists_y:
                writer.writerow(['Index', 'UGB', 'total_area', 'Phase_Margin', 'Gain_Margin', 'Gain_db', 'I_OPA', 'Error'])
            
            error_msg = f"Error: {log_data['error_msg']}" if log_data.get('error') else ""
            row = [
                f"Index_{current_index}",
                log_data['UGB'],
                log_data['total_area'],
                log_data['Phase_Margin'],
                log_data['Gain_Margin'],
                log_data['Gain_db'],
                log_data['I_OPA'],
                error_msg
            ]
            writer.writerow(row)
        
        # Write X (parameters)
        file_exists_x = os.path.exists(x_path)
        with open(x_path,"a", newline='') as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists_x:
                # Write header only if file is new
                header = ['Index'] + list(params.keys()) + ['Error']
                writer.writerow(header)

            error_msg = f"Error: {log_data['error_msg']}" if log_data.get('error') else ""
            row = [f"Index_{current_index}"] + list(params.values()) + [error_msg]
            writer.writerow(row)

        index_csv += 1

    except Exception as e:
        logger.error(f"Error writing log to CSV for Index {log_data.get('index', -1)}: {e}")
        logger.error(f"Data: {log_data}")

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
                num_str = ''.join([c for c in str(value) if c.isdigit() or c == '.'])
                unit = ''.join([c for c in str(value) if c.isalpha()])

                try:
                    # convert to micrometers（u）
                    num = float(num_str)
                    if unit == 'n':
                        converted_num = num * 0.001  # convert nanometers to micrometers
                    else:  # 'u' or no unit
                        converted_num = num
                except ValueError:
                    logger.warning(f"Could not convert number {num_str} for {inst}_{param}. Defaulting to 0.")
                    converted_num = 0.0

                # keep reasonable decimal places (avoid scientific notation)
                converted_params[param] = round(converted_num, 6)

            # process params without unit (m is integer)
            elif param == 'm':
                try:
                    converted_params[param] = int(value)
                except ValueError:
                    logger.warning(f"Could not convert 'm' value {value} for {inst}. Defaulting to 1.")
                    converted_params[param] = 1
        
        converted_dict[inst] = converted_params
    return converted_dict

def extract_parameters() -> dict:
    """
    get parameters from file and return as dictionary.
    """
    # 1. read reduced_instances.txt，get instance names to extract parameters
    reduced_instances = []
    reduced_instances_file = os.path.join(OUTPUT_MUTI_DIR["reduce"], "reduced_instances.txt")
    try:
        with open(reduced_instances_file, "r", encoding="utf-8") as f:
            for line in f:
                inst_name = line.strip()
                if inst_name:  # skip empty lines
                    reduced_instances.append(inst_name)
    except FileNotFoundError:
        logger.error(f"File not found: {reduced_instances_file}.")
        logger.error("Did you run with '--run_preprocessing'?")
        return {}

    # 2. parse case1_extractcdfVal_0.txt and store all parameters in a temporary dictionary
    temp_params = {}
    base_file = os.path.join(OUTPUT_MUTI_DIR["base"])
    try:
        with open(base_file, "r", encoding="utf-8") as f: # eg. ./case1_extractcdfVal_0.txt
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
    except FileNotFoundError:
        logger.error(f"Base parameter file not found: {base_file}")
        return {}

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
    
    if not result_dict:
        logger.warning(f"No parameters extracted. Check if 'reduced_instances.txt' and '{base_file}' are correct.")
        return {}
        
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
                elif param in ('fw', 'w'): # 晶体管 宽度 (incluindo 'w')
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
                elif param == 'Segments': # (Nome 'Segments' do seu código, mas 'm' ou 'seg' no parse_hebo_params?)
                    # 范围: 1 - 100 (整数) 
                    params_list.append({'name': key, 'type': 'int', 'lb': 1, 'ub': 100})
            # C
            elif inst.startswith('C'):
                if param in ('fw', 'w'): # 晶体管 宽度 (usando 'fw' ou 'w')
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
    if not params_list:
        logger.error("Design space list is empty. Cannot parse.")
        return DesignSpace() # Retorna espaço vazio
    return DesignSpace().parse(params_list)

def parse_hebo_params(param_df: pd.DataFrame) -> Dict[str, str]:
    """
    解析HEBO生成的DataFrame参数，转换为赛题要求的“器件_参数=值+单位”格式
    """
    param_dict = {}
    if param_df.empty:
        return param_dict
        
    for col in param_df.columns:
        # 拆分列名：如"M1_W"→器件名"M1"、参数名"W"
        if "_" not in col:
            logging.warning(f"valid param name：{col}，skip")
            continue
        
        # Lidar com nomes de parâmetros com múltiplos underscores (ex: "NM7_m")
        parts = col.split("_")
        inst_name = "_".join(parts[:-1]) # "NM7"
        param_type = parts[-1]          # "m"
        
        param_value = param_df[col].iloc[0]  # 取单一样本值
        
        # 按赛题规则添加单位（第八章器件参数范围）
        if param_type in ["w", "l", "fw", "segW", "segL"]:
            # 晶体管/电阻/电容的尺寸参数，单位为"u"（微米）,保持case1的写法
            param_dict[f"{inst_name}_{param_type}"] = f"{round(param_value, 6)}u"
        elif param_type == "m":
            # 晶体管Multiplier，整数，无单位
            param_dict[f"{inst_name}_{param_type}"] = str(int(round(param_value)))
        elif param_type == "seg": # (O código usa 'seg' aqui)
            # 电阻Segment，整数，无单位
            param_dict[f"{inst_name}_{param_type}"] = str(int(round(param_value)))
        else:
            logging.warning(f"unkonwn param type：{param_type} (from {col})，skip")
    return param_dict

def write_param_file(param_dict: Dict[str, str], output_path: str) -> None:
    """
    基于赛题初始参数模板，写入HEBO优化后的参数，生成临时参数文件
    """
    # 1. Ler o arquivo base
    base_file_path = os.path.join(OUTPUT_MUTI_DIR["base"])
    try:
        with open(base_file_path, "r", encoding="utf-8") as f:
            base_lines = f.readlines()
    except FileNotFoundError:
        logger.error(f"Base parameter file not found at {base_file_path}. Cannot write temp file.")
        return

    seen_params = set()

    # 2. Ler pares de espelhos
    mirror_file_path = os.path.join(OUTPUT_MUTI_DIR["reduce"], "mirror_pairs.txt")
    mirror_params = {}
    try:
        with open(mirror_file_path, "r") as mf:
            mirror_lines = mf.readlines()
        for ml in mirror_lines:
            parts = ml.strip().split(",")
            if len(parts) == 2:
                # Aplicar a todos os tipos de parâmetros relevantes
                for key in ["m", "l", "w", "fw", "segW", "segL"]: 
                    parts_ref = f"{parts[0]}_{key}" # Referência
                    parts_mir = f"{parts[1]}_{key}" # Espelho
                    mirror_params[parts_mir] = parts_ref # Mapeia espelho -> referência
    except FileNotFoundError:
        logger.warning(f"Mirror pairs file not found at {mirror_file_path}. Proceeding without mirroring.")
        
    # 3. Criar cópia do dicionário de parâmetros para atualização
    # param_dict_local = param_dict.copy()
    
    # 4. Atualizar o dicionário com valores espelhados
    # Itere sobre as chaves de espelho -> referência
    for mirror_key, ref_key in mirror_params.items():
        # Se o parâmetro de *referência* estiver no conjunto otimizado...
        if ref_key in param_dict:
            # ...defina o parâmetro *espelho* com o valor da referência.
            param_dict[mirror_key] = param_dict[ref_key]
            # print(f"mir param {mirror_key} use ref param {ref_key}'s value")

    # 5. Escrever o novo arquivo de parâmetros
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            for line in base_lines:
                raw_line = line.rstrip("\n")
                stripped = raw_line.strip()
                
                # Tente analisar a linha
                parts = [p.strip().strip('"') for p in stripped.split(",")]
                
                if len(parts) != 3 or parts[0] != "parameter":
                    f.write(raw_line + "\n") # Escreva linhas não-parâmetro/mal formatadas como estão
                    continue

                param_type = parts[0]
                param_key = parts[1] # "NM17_m"
                
                # Apenas substitua "parameter" que está no *dicionário atualizado*
                if param_key in param_dict:
                    if param_key in seen_params:
                        continue # Pule se já escrito
                    
                    # Construa a nova linha com o valor atualizado
                    new_line = f'"{param_type}","{param_key}","{param_dict[param_key]}"\n'
                    f.write(new_line)
                    seen_params.add(param_key)
                else:
                    # Mantenha a linha original se o parâmetro não for otimizado
                    f.write(raw_line + "\n")
                    
        # logger.info(f"Generated temporary parameter file: {output_path}")
    except Exception as e:
        logger.error(f"Failed to write temporary parameter file {output_path}: {e}")


# --- Objective Function ---
def calculate_area(param_series: pd.Series) -> float:
    """
    Calculates the preliminary area based on the parameters in a Series
    according to the competition formula. 
    """
    total_area = 0.0
    instance_params = param_series.to_dict() # Convert Series to dict for easier lookup
    instances = set(key.split('_')[0] for key in instance_params.keys())
    
    processed_instances = set() # Para evitar processamento duplicado (ex: NM7_l, NM7_fw)
    
    for key, value in instance_params.items():
        if "_" not in key:
            continue
            
        parts = key.split("_")
        inst_name = "_".join(parts[:-1]) # "NM7"
        param_type = parts[-1]          # "l"

        if inst_name in processed_instances:
            continue
            
        try:
            # Fetch parameters safely, defaulting to values that result in 0 area if missing
            l = instance_params.get(f"{inst_name}_l", 0.0)
            # Use 'w' if 'fw' is missing
            fw = instance_params.get(f"{inst_name}_fw", instance_params.get(f"{inst_name}_w", 0.0))
            m = instance_params.get(f"{inst_name}_m", 1) # Default multiplier to 1
            
            # Parameters for R/C area
            segW = instance_params.get(f"{inst_name}_segW", 0.0)
            segL = instance_params.get(f"{inst_name}_segL", 0.0)

            area_part = 0.0
            # Determine device type based on prefix
            if inst_name.startswith('N') or inst_name.startswith('P'): # Transistor 
                 # PDF formula: fw * L * m * 1.5
                area_part = fw * l * int(m) * 1.5
            elif inst_name.startswith('R'): # Resistor 
                # PDF formula: W * L * 2. Assuming W=segW, L=segL here.
                area_part = segW * segL * 2
            elif inst_name.startswith('C'): # Capacitor 
                # PDF formula: W * L * 1. Assuming W=segW, L=segL here.
                # (O código de build_design_space usa 'fw' e 'l' para Cap)
                # Vamos verificar isso:
                if segW == 0.0 and segL == 0.0:
                    # Tente a convenção 'fw'/'l' do build_design_space
                    cap_w = instance_params.get(f"{inst_name}_fw", instance_params.get(f"{inst_name}_w", 0.0))
                    cap_l = instance_params.get(f"{inst_name}_l", 0.0)
                    area_part = cap_w * cap_l * 1 # PDF formula: W * L * 1
                else:
                    area_part = segW * segL * 1

            total_area += area_part
            processed_instances.add(inst_name)

        except Exception as e:
            logger.error(f"Error calculating area for instance {inst_name} with params {instance_params}: {e}")

    # logger.debug(f"Calculated total area: {total_area}")
    return total_area

def evaluate_single_point(task_id, param_dataframe: pd.DataFrame, args: argparse.Namespace, status_queue) -> Tuple[List[float], Dict]:
    """
    Um auxiliar para avaliar um *único* ponto de parâmetro sugerido pelo HEBO.
    (Modificado: retorna (hebo_results, log_dict) para segurança paralela)
    """
    current_pid = os.getpid()
    current_tid = threading.get_ident()
    
    # Valores de penalidade padrão
    PENALTY_UGB = 0.0
    PENALTY_AREA = 1e10
    PENALTY_PM = 0.0
    PENALTY_GM = 0.0
    PENALTY_GAIN = 0.0
    PENALTY_IOPA = 1e6
    
    # Penalidades HEBO (objetivos e restrições)
    # obj1 = -ugb, obj2 = area, c1 = 50-pm, c2 = gm+10, c3 = 80-gain, c4 = iopa-3
    HEBO_PENALTIES = [
        -PENALTY_UGB,     # obj1
        PENALTY_AREA,     # obj2
        50.0 - PENALTY_PM,  # c1
        PENALTY_GM + 10.0,  # c2
        80.0 - PENALTY_GAIN, # c3
        PENALTY_IOPA - 3.0  # c4
    ]

    # --- 1. Verificação de Entrada ---
    if param_dataframe is None or param_dataframe.empty:
        logger.error(f"DataFrame de parâmetro vazio recebido por evaluate_single_point (task_id={task_id}). Retornando penalidades.")
        log_data = {
            "index": -1,
            "UGB": PENALTY_UGB, "total_area": PENALTY_AREA, "Phase_Margin": PENALTY_PM, 
            "Gain_Margin": PENALTY_GM, "Gain_db": PENALTY_GAIN, "I_OPA": PENALTY_IOPA,
            "params": {}, "hebo_results": HEBO_PENALTIES,
            "error": True, "error_msg": "empty_param_dataframe"
        }
        try:
            status_queue.put((task_id, "ERROR", HEBO_PENALTIES, log_data))
        except Exception:
            pass
        return HEBO_PENALTIES, log_data

    index = param_dataframe.index[0]
    # logger.info(f"Iniciando task {task_id} (Índice {index}, PID {current_pid})")

    # --- 2. Arredondamento de Parâmetros ---
    params_dict_raw = param_dataframe.iloc[0].to_dict()
    rounded_values = {}
    for key, value in params_dict_raw.items():
        if isinstance(value, float):
            param_type = key.split('_')[-1]
            if param_type in ['l', 'w', 'fw', 'segW', 'segL']:
                rounded_values[key] = round(value, 3) # Arredondamento para 3 casas decimais (nm)
            elif param_type in ['m', 'seg']:
                rounded_values[key] = round(value) 
            else:
                rounded_values[key] = value 
        else:
            rounded_values[key] = value
    
    param_series_rounded = pd.Series(rounded_values)
    params_for_log = param_series_rounded.to_dict()

    temp_param_file = None 
    local_output_path = os.path.join(OUTPUT_MUTI_DIR["temp"], f"sim_output_pid{current_pid}_tid{current_tid}_idx{index}")
    
    # --- Dados de Log Padrão ---
    log_data = {
        "index": index,
        "UGB": PENALTY_UGB, "total_area": PENALTY_AREA, "Phase_Margin": PENALTY_PM,
        "Gain_Margin": PENALTY_GM, "Gain_db": PENALTY_GAIN, "I_OPA": PENALTY_IOPA,
        "params": params_for_log, "hebo_results": HEBO_PENALTIES,
        "error": True, "error_msg": "Evaluation failed" # Padrão
    }

    try:
        # --- 3. Inicializar Aether (Opcional, se necessário por processo) ---
        # ae.emyInitAether('-adv') # Pode não ser necessário se o Aether for seguro para fork

        local_output_filename = "output.log"
        sim_platform_local = SimulatePlatform(
            ae_lib=args.ae_lib,
            ae_cell=args.ae_cell,
            ae_view=args.ae_view,
            mde_cell=args.mde_cell,
            mde_view=args.mde_view,
            output_path=local_output_path,      # <-- Caminho único
            output_file=local_output_filename)
        
        # --- 4. Calcular Área ---
        area = calculate_area(param_series_rounded)
        if not np.isfinite(area):
            logger.warning(f"Cálculo de área falhou (Índice {index}). Definindo penalidade.")
            area = PENALTY_AREA
        log_data["total_area"] = area # Atualize a área no log

        # --- 5. Preparar Arquivo de Parâmetros ---
        param_dict_for_file = parse_hebo_params(param_series_rounded.to_frame().T)
        temp_param_file = os.path.join(OUTPUT_MUTI_DIR["temp"], f"temp_params_pid{current_pid}_tid{current_tid}_index{index}.txt")
        write_param_file(param_dict_for_file, temp_param_file)

        if not os.path.exists(temp_param_file):
            raise IOError(f"Falha ao criar arquivo temp: {temp_param_file}")

        # --- 6. Carregar Parâmetros e Simular ---
        parameters_for_sim = read_parameters(temp_param_file, dummy_devices=[])
        sim_platform_local.only_set_params(parameters_for_sim)
        
        scores = sim_platform_local.evaluate()

        if scores is None:
            raise ValueError("Simulação retornou None")

        # --- 7. Extrair Resultados ---
        ugb = scores.get('UGB', 0.0)
        pm = scores.get('Phase_Margin', 0.0)
        gm = scores.get('Gain_Margin', 0.0)
        dc_gain = scores.get('Gain_db', 0.0)
        i_opa = scores.get('I_OPA', 0.0)

        log_data.update({
            "UGB": ugb, "Phase_Margin": pm, "Gain_Margin": gm, 
            "Gain_db": dc_gain, "I_OPA": i_opa
        })
        # logger.info(f"Scores (Index {index}): UGB={ugb:.2e}, Area={area:.2f}, PM={pm:.2f}, GM={gm:.2f}, DCGain={dc_gain:.2f}, IOPA={i_opa:.3f}")

        if not all(np.isfinite([ugb, pm, gm, dc_gain, i_opa])):
            logger.warning(f"Pontuação(s) não finita(s) detectada(s) (Índice {index}). Substituindo por penalidades.")
            # Use os valores de penalidade definidos no início
            log_data.update({
                "UGB": PENALTY_UGB, "total_area": PENALTY_AREA, "Phase_Margin": PENALTY_PM,
                "Gain_Margin": PENALTY_GM, "Gain_db": PENALTY_GAIN, "I_OPA": PENALTY_IOPA
            })
            hebo_results = HEBO_PENALTIES
            log_data["error_msg"] = "Non-finite simulation score"
        else:
            # --- 8. Calcular Objetivos e Restrições HEBO ---
            obj1 = -ugb 
            obj2 = area
            c1 = 50.0 - pm
            c2 = gm + 10.0
            c3 = 80.0 - dc_gain
            c4 = i_opa - 3.0
            hebo_results = [obj1, obj2, c1, c2, c3, c4]
            log_data["error"] = False # Sucesso
            log_data["error_msg"] = ""

        log_data["hebo_results"] = hebo_results
        status_queue.put((task_id, "ALIVE", hebo_results, log_data))

        return hebo_results, log_data

    except Exception as e:
        logger.error(f"Falha na avaliação (Task {task_id}, Índice {index}, PID {current_pid}): {e}", exc_info=True)
        # Use os dados de log (que contêm penalidades)
        log_data["error"] = True
        log_data["error_msg"] = str(e)
        
        try:
            status_queue.put((task_id, "ERROR", HEBO_PENALTIES, log_data))
        except Exception as q_e:
            logger.error(f"Falha ao colocar o erro na fila (Task {task_id}): {q_e}")
            
        return HEBO_PENALTIES, log_data

    finally:
        # --- 9. Limpeza ---
        if temp_param_file and os.path.exists(temp_param_file):
            try:
                os.remove(temp_param_file)
            except OSError as e:
                logger.warning(f"Não foi possível remover o arquivo temp {temp_param_file}: {e}")
        if os.path.exists(local_output_path): 
            try:
                shutil.rmtree(local_output_path) 
            except OSError as e:
                logger.warning(f"Não foi possível remover o diretório de simulação temp {local_output_path}: {e}")
        
        # logger.info(f"Task {task_id} (Índice {index}) finalizada.")


def evaluate_multiple_points(param_df: pd.DataFrame, origin_args: argparse.Namespace) -> Tuple[np.ndarray, List[Dict]]:
    """
    Avalia múltiplos pontos de parâmetro em paralelo usando multiprocessing.
    """
    n_suggestions = param_df.shape[0]
    if n_suggestions == 0:
        return np.empty((0, 6)), []

    logger.info(f"Avaliando {n_suggestions} sugestões em paralelo (Processos solicitados: {origin_args.process})...")

    manager = multiprocessing.Manager()
    status_queue = manager.Queue()
    processes = []
    
    # Limite o número de processos ao número de sugestões ou ao argumento --process
    num_workers = min(n_suggestions, origin_args.process)
    
    # Divida o param_df em lotes para os workers
    # Se n_suggestions < num_workers, alguns workers receberão DataFrames vazios
    
    dfs_to_process = []
    for i in range(n_suggestions):
        dfs_to_process.append(param_df.iloc[i:i+1].copy())
        
    # Se mais workers do que sugestões, adicione DFs vazios para que os workers extras falhem graciosamente
    for i in range(num_workers - n_suggestions):
        dfs_to_process.append(pd.DataFrame())


    for i in range(num_workers):
        copy_args = copy.deepcopy(origin_args)
        copy_args.ae_lib = origin_args.ae_lib + f"_task{i}"
        
        # Copiar biblioteca Aether (se a flag --copy estiver ativa)
        if origin_args.copy:
            try:
                logger.info(f"Copiando lib {origin_args.ae_lib} para {copy_args.ae_lib}")
                # ae.aeCopyLib(origin_args.ae_lib, copy_args.ae_lib)
                # O comando acima está comentado como no original, se for necessário, descomente.
                pass 
            except Exception as e:
                logger.error(f"Falha ao copiar a biblioteca Aether para task {i}: {e}")
                # Continue mesmo assim? Ou pare? Vamos parar esta task.
                continue

        param_sub_df = param_df.iloc[i:i+1].copy() # Dê a cada worker um DF (pode estar vazio)
        
        if i >= param_df.shape[0]:
            param_sub_df = pd.DataFrame() # Envie explicitamente um DF vazio
            
        p = multiprocessing.Process(
            target=evaluate_single_point,
            args=(i, param_sub_df, copy_args, status_queue),
            name=f"Worker-{i}"
        )
        processes.append(p)
        p.start()
        logger.info(f"======== Iniciada task {i} (PID {p.pid}) ========")

    # Monitore os processos
    monitor_processes(processes, status_queue)

    # Coletar resultados
    hebo_results_list = []
    log_dicts_list = []
    
    # Mapear task_id -> resultado
    results_map = {}
    
    while not status_queue.empty():
        try:
            item = status_queue.get(timeout=1.0)
            
            if len(item) != 4:
                logger.warning(f"Formato de item da fila inválido (esperado 4, obtido {len(item)}): {item}")
                continue
                
            task_id, status, hebo_results, log_data = item
            
            if log_data.get('index', -1) == -1: # Se for um DF vazio
                logger.info(f"Task {task_id} (Status: {status}) retornou com DF vazio.")
            else:
                 logger.info(f"Processo principal recebeu resultado da Task {task_id} (Índice {log_data['index']}, Status: {status})")
            
            # Armazene pelo task_id para garantir a ordem (embora a ordem não seja estritamente necessária)
            results_map[task_id] = (hebo_results, log_data)

        except Exception as e:
            logger.error(f"Falha ao processar item da fila: {e}")

    # Reconstruir listas na ordem correta (de 0 a num_workers-1)
    # E pule os DFs vazios (cujo log_data["index"] == -1)
    for i in range(num_workers):
        if i in results_map:
            hebo_res, log_data = results_map[i]
            if log_data.get("index", -1) != -1: # Apenas adicione resultados válidos
                hebo_results_list.append(hebo_res)
                log_dicts_list.append(log_data)
        else:
             logger.warning(f"Nenhum resultado encontrado para a Task {i}. O processo pode ter falhado silenciosamente.")

    # Se nenhum resultado foi coletado, retorne arrays vazios
    if not hebo_results_list:
        logger.warning("Nenhum resultado válido coletado da avaliação paralela.")
        return np.empty((0, 6)), []

    return np.array(hebo_results_list), log_dicts_list


def filter_abnormal_values(x_df: pd.DataFrame, y_array: np.ndarray, threshold: float = 1e9) -> Tuple[pd.DataFrame, np.ndarray]:
    """Filtra valores anormais (superiores ao limiar)"""
    if y_array.size == 0:
        return x_df, y_array
        
    # Verifica se *algum* valor na linha (objetivos ou restrições) excede o limiar
    # Usamos valores absolutos para pegar grandes negativos também (embora o limiar seja 1e9)
    abnormal_mask = (np.abs(y_array) > threshold).any(axis=1)
    
    num_abnormal = np.sum(abnormal_mask)
    if num_abnormal > 0:
        logger.warning(f"Filtrando {num_abnormal} ponto(s) com valores > {threshold}")

    # Retorna apenas os dados válidos (NÃO anormais)
    valid_x = x_df[~abnormal_mask].copy()
    valid_y = y_array[~abnormal_mask]
    
    return valid_x, valid_y

def dict_to_panda(param_dicts: List[Dict]) -> pd.DataFrame:
    """
    Convert a list of parameter dictionaries to a pandas DataFrame.
    """
    if not param_dicts:
        return pd.DataFrame()
    param_df = pd.DataFrame(param_dicts) 
    return param_df 

def obj(param_df: pd.DataFrame, args: argparse.Namespace) -> Tuple[np.ndarray, List[Dict]]:
    """
    Função objetivo para a otimização HEBO.
    """
    num_suggestions = param_df.shape[0]
    if num_suggestions == 0:
        logger.warning("Função 'obj' chamada com DataFrame vazio.")
        return np.empty((0, 6)), []

    # Avaliar em paralelo
    results_array, log_dicts = evaluate_multiple_points(param_df, args)

    return results_array, log_dicts

def run_muti_bo(args: argparse.Namespace):
    """
    Executa o loop principal de otimização HEBO multiprocesso.
    """
    result_index = get_next_run_number() 
    all_result_y_path = os.path.join(OUTPUT_MUTI_DIR["results"], f"results_run{result_index}.csv")
    all_result_x_path = os.path.join(OUTPUT_MUTI_DIR["results"], f"params_run{result_index}.csv")
    logger.info(f"Arquivos de log da execução: {all_result_x_path} e {all_result_y_path}")

    try:
        # 1. Extrair parâmetros iniciais para construir o espaço
        initial_params_num = extract_parameters()
        if not initial_params_num:
            logger.error("Falha ao extrair parâmetros iniciais. Verifique 'reduced_instances.txt' e 'case1_extractcdfVal_0.txt'.")
            return
        logger.info(f"Extraídas {len(initial_params_num)} instâncias para otimização.")

        # 2. Construir espaço de design
        design_space = build_design_space(initial_params_num)
        if not design_space.paras:
            logger.error("A construção do espaço de design falhou ou está vazia.")
            return
        logger.info(f"Espaço de design construído com {len(design_space.paras)} variáveis.")

        # 3. Definir dimensões do problema
        num_obj = 2      # Objetivos: [-UGB, Area]
        num_constr = 4   # Restrições: [PM, GM, DCGain, IOPA]

        # 4. Configurar otimizador HEBO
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

        # 5. Fase de Design Inicial (Warm-up)
        n_init = args.init_num
        logger.info(f"--- Iniciando Design Inicial (Amostragem Aleatória) ---")
        
        # 5a. Avaliar o ponto de parâmetro inicial (do arquivo .txt)
        logger.info("Avaliando ponto inicial do arquivo base...")
        flat_params_dict = {}
        for inst, params in initial_params_num.items():
            for param, value in params.items():
                key = f"{inst}_{param}"
                flat_params_dict[key] = value
        
        init_x_df = dict_to_panda([flat_params_dict])
        
        # Verifique se o DF inicial não está vazio e se o espaço de design corresponde
        if init_x_df.empty:
             logger.warning("O DataFrame de parâmetros iniciais está vazio. Pulando a avaliação do ponto inicial.")
        else:
            # Garanta que o DF inicial tenha apenas colunas do espaço de design
            valid_cols = [p['name'] for p in design_space.paras]
            init_x_df_filtered = init_x_df[[col for col in valid_cols if col in init_x_df.columns]]
            
            if init_x_df_filtered.empty:
                 logger.warning("O ponto inicial não continha nenhuma variável do espaço de design. Pulando.")
            else:
                init_y_hebo, init_logs = obj(init_x_df_filtered, args)
                if init_y_hebo.size > 0:
                    opt.observe(init_x_df_filtered, init_y_hebo)
                    for log_data in init_logs:
                        write_log_to_csv(log_data, all_result_x_path, all_result_y_path)
                    logger.info("Ponto de design inicial observado.")

        # 5b. Gerar e avaliar pontos de warm-up (amostragem aleatória)
        if n_init > 0:
            logger.info(f"Amostrando {n_init} pontos de warm-up...")
            init_x_warm = opt.suggest(n_suggestions=n_init)
            
            # Processar pontos iniciais em lotes (se necessário)
            # O código original dividia por 9, mas agora usamos args.process
            batch_size = args.process
            num_batches = int(np.ceil(n_init / batch_size)) # eg. 10 pontos com batch_size=4 → 3 lotes
            
            init_x_warm_batches = np.array_split(init_x_warm, num_batches) # eg. [DF(4), DF(4), DF(2)]
            
            for i, batch_df in enumerate(init_x_warm_batches):
                if batch_df.empty:
                    continue
                logger.info(f"Avaliando lote de warm-up {i+1}/{num_batches} (tamanho {len(batch_df)})...")
                batch_y_hebo, batch_logs = obj(batch_df, args)
                
                if batch_y_hebo.size > 0:
                    # Filtrar valores extremos
                    batch_df_valid, batch_y_valid = filter_abnormal_values(batch_df, batch_y_hebo, threshold=1e9)
                    
                    if batch_y_valid.size > 0:
                        opt.observe(batch_df_valid, batch_y_valid)
                    
                    # Logar *todos* os resultados (mesmo os anormais)
                    for log_data in batch_logs:
                        write_log_to_csv(log_data, all_result_x_path, all_result_y_path)
            
            logger.info(f"Design inicial concluído com {n_init} pontos (antes da filtragem).")
        else:
            logger.info("Pulando warm-up (init_num=0).")


        # 6. Definir parâmetros do loop de otimização
        num_iterations = args.iterations      
        suggestions_per_iter = args.process
        
        logger.info(f"Iterações: {num_iterations}, Sugestões por iteração: {suggestions_per_iter}")
        logger.info(f"Total de simulações (aprox.): {1 + n_init + num_iterations * suggestions_per_iter}")

        start_time = time.time()

        # 7. Executar o loop inteligente de BO
        for i in range(num_iterations):
            logger.info(f"--- Iteração BO {i+1}/{num_iterations} ---")

            # 7a. Obter sugestões
            rec_df = opt.suggest(n_suggestions=suggestions_per_iter)
            if rec_df.empty:
                logger.warning("O otimizador não sugeriu pontos. Pulando a iteração.")
                continue
            
            # 7b. Avaliar sugestões
            eval_results_hebo, eval_logs = obj(rec_df, args)
            
            # 7c. Logar todos os resultados
            for log_data in eval_logs:
                write_log_to_csv(log_data, all_result_x_path, all_result_y_path)

            if eval_results_hebo.size == 0:
                logger.warning("A avaliação não retornou resultados. Pulando observação.")
                continue

            # 7d. Filtrar valores extremos
            rec_df_valid, eval_results_valid = filter_abnormal_values(rec_df, eval_results_hebo, threshold=1e9)
            
            # 7e. "Alimentar" os resultados válidos de volta ao otimizador
            if eval_results_valid.size > 0:
                opt.observe(rec_df_valid, eval_results_valid)
            else:
                logger.warning("Nenhum resultado válido nesta iteração para observar.")

            # 7f. Imprimir o melhor resultado atual
            if (i + 1) % 4 == 0 or (i + 1) == num_iterations:
                if opt.y is not None and len(opt.y) > 0:
                    y_data = opt.y
                    # Verifique as restrições (c1, c2, c3, c4 -> índices 2, 3, 4, 5)
                    # O código original usava [2,3,5], mas [2,3,4,5] são todas as restrições
                    constraint_check = y_data[:, 2:] 
                    feasible_mask = (constraint_check <= 0).all(axis=1)
                    
                    if feasible_mask.any():
                        feasible_points = y_data[feasible_mask][:, :num_obj]
                        dom_matrix = Dominator().calc_domination_matrix(feasible_points, None)
                        is_optimal = (dom_matrix >= 0).all(axis = 1)
                        pareto_front = feasible_points[is_optimal]
                        
                        # Encontre o melhor UGB (obj1 mínimo) na frente de Pareto
                        best_idx_pareto = np.argmin(pareto_front[:, 0])
                        min_obj1 = pareto_front[best_idx_pareto, 0] # Melhor -UGB
                        min_obj2 = pareto_front[best_idx_pareto, 1] # Área correspondente
                        
                        logger.info(f"Iteração {i+1} Melhor Viável (Pareto): UGB = {-min_obj1:.2e}, Área = {min_obj2:.2f}")
                        
                        # Salvar os parâmetros do melhor ponto
                        if args.best_param_file:
                            # Encontre o índice *original* deste melhor ponto
                            # Isso é complexo. Vamos encontrar o índice em y_data
                            
                            # Encontre todos os pontos viáveis
                            feasible_y_data = y_data[feasible_mask]
                            feasible_x_data = opt.X[feasible_mask]
                            
                            # Encontre os pontos de Pareto dentro dos viáveis
                            feasible_pareto_y = feasible_y_data[is_optimal]
                            feasible_pareto_x = feasible_x_data.iloc[is_optimal]

                            # Obtenha o X correspondente ao melhor ponto de Pareto encontrado
                            best_params_series = feasible_pareto_x.iloc[best_idx_pareto]
                            
                            best_params_dict = parse_hebo_params(best_params_series.to_frame().T)
                            write_param_file(best_params_dict, args.best_param_file)
                            logger.info(f"Melhores parâmetros salvos em {args.best_param_file}")
                    else:
                        logger.info(f"Iteração {i+1}: Nenhum ponto viável encontrado ainda.")
                
                logger.info(f"Iteração {i+1} Tempo Decorrido: {time.time() - start_time:.2f} segundos")


        end_time = time.time()
        logger.info(f"--- Otimização Finalizada ---")
        print(f"Tempo total de otimização (apenas loop BO): {end_time - start_time:.2f} segundos")

        # (O salvamento final da frente de Pareto foi comentado no script original, mantendo assim)

    except Exception as e:
        logger.error(f"Erro durante a fase principal de otimização: {e}", exc_info=True)
        return
    

def main_eda():
    """Função principal renomeada de HEBO_muti_EDA.py"""
    args = parse_arguments()
    
    # Configurar logging verboso se solicitado
    if args.verbose:
        # Reconfigure o logger raiz para DEBUG
        logging.getLogger().setLevel(logging.DEBUG)
        logger.info("Logging verboso (DEBUG) ativado.")
        print("\n[VERBOSE] Iniciando otimização com parâmetros:")
        print(f"  Aether Library: {args.ae_lib}")
        print(f"  Aether Cell: {args.ae_cell}, View: {args.ae_view}")
        print(f"  MDE Cell: {args.mde_cell}, View: {args.mde_view}")
        print(f"  Output Path: {args.output_path}")
        # O 'output_file' foi comentado no parser, então não imprima
        # print(f"  Output File: {args.output_file}") 
        print(f"  Parameter File: {args.param_file}")
        print(f"  Processos Paralelos: {args.process}")
        print(f"  Iterações: {args.iterations}, Pontos Iniciais: {args.init_num}")
        print(f"  Copiar Lib: {args.copy}")
        print(f"  Executar Pré-processamento: {args.run_preprocessing}")

    # Executar pré-processamento se solicitado
    if args.run_preprocessing:
        logger.info("Executando scripts de pré-processamento...")
        run_get_graph()
        run_param_reduce()
        logger.info("Pré-processamento concluído.")
    
    # Executar a otimização principal
    run_muti_bo(args)

# --- FIM: Conteúdo de HEBO_muti_EDA.py ---


# --- Bloco de Execução Principal ---
if __name__ == "__main__":
    # Configuração básica de logging
    logging.basicConfig(level=logging.INFO, 
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)])
    
    # Executar a otimização principal
    main_eda()
