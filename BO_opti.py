from hebo.design_space import DesignSpace
import numpy as np
import pandas as pd
from hebo.optimizers.bo import BO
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
            if param in ['l', 'fw', 'segW', 'segL']:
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
    with open("reduced_instances.txt", "r", encoding="utf-8") as f:
        for line in f:
            inst_name = line.strip()
            if inst_name:  # skip empty lines
                reduced_instances.append(inst_name)

    # 2. parse case1_extractcdfVal_0.txt and store all parameters in a temporary dictionary
    # Temporary dictionary format: {"instance_name_parameter_name": "parameter_value"}, e.g. {"NM7_l": "805n"}
    temp_params = {}
    with open("./case1_extractcdfVal_0.txt", "r", encoding="utf-8") as f:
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
        for param in ["m", "l", "fw", "segW", "segL"]:
            param_key = f"{inst}_{param}"  # merge parameter key, e.g. "PM1_m"
            if param_key in temp_params:
                # Add the parameter to the instance's dictionary
                result_dict[inst][param] = temp_params[param_key]
    # 4. convert units to micrometers (u) and remove unit symbols
    result_dict = convert_parameters(result_dict)
    
    return result_dict
def HEBO_BO_optimization():
    """
    Placeholder for HEBO Bayesian Optimization process.
    This function would typically initialize the HEBO optimizer,
    define the search space, and run the optimization loop.
    """
    # Initialize HEBO optimizer
    optimizer = HEBO()

    # Define search space
    search_space = {
        "m": (1, 10),  # Example: m is between 1 and 10
        "l": (100, 1000),  # Example: l is between 100 and 1000
        "fw": (10, 100),  # Example: fw is between 10 and 100
        "segW": (5, 50),  # Example: segW is between 5 and 50
        "segL": (50, 500)  # Example: segL is between 50 and 500
    }
    # Define objective function
    def objective_func(params: pd.DataFrame) -> np.ndarray:
        # Placeholder objective function: sum of all parameters

        return params.sum(axis=1).values
    # Initialize optimizer with design space and objective function
    opt=BO(
        space=DesignSpace().parse(search_space),
        rand_sample=10,
        model_name='gp',
        acq_name='lcb',
        objective_func=objective_func
    )
    # Run optimization loop
    max_iter = 100
    for i in range(max_iter):  # Example: 100 iterations
        # Suggest new parameters
        new_params = opt.suggest(n_suggestions=1)
        # Evaluate objective function
        objective_value = objective_func(new_params)
        # Provide feedback to the optimizer
        opt.observe(new_params, objective_value)
    best_idx = np.argmin(opt.y)
    best_params = opt.X.iloc[best_idx]
    print("Best parameters found:", best_params.to_dict())
    
    pass  # Implementation of HEBO BO optimization goes here
if __name__ == "__main__":
    params_dict = extract_parameters()
    # Print results (optional, for verification)
    print("Extracted parameters dictionary:")
    for inst, params in params_dict.items():
        print(f"{inst}: {params}")
    