import os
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