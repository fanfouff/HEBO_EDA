import os
from config import OUTPUT_DIR # <<< 1. 添加导入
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
