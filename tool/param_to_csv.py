# 将特定数据转化为csv
import csv
import os

# --- 配置 ---

# 输入的 CSV 文件
param_file = '1.csv'

# 输出的参数文件
output_file = 'generated_case.txt'

# 您想要转换 param.csv 中的哪一行？
# 注意：第 1 行是标题行。
# 数据行从第 2 行开始。
# (例如，要转换第 1 组数据，请设置为 2)
line_to_process = 12

# --- 脚本开始 ---

def convert_csv_row_to_params(param_csv, output_txt, target_line_number):
    """
    读取 param.csv 的指定行，并将其转换为 case1_best.txt 格式。
    """
    
    # 检查输入文件是否存在
    if not os.path.exists(param_csv):
        print(f"错误: 输入文件 '{param_csv}' 未找到。")
        return

    try:
        with open(param_csv, mode='r', encoding='utf-8') as f_in:
            reader = csv.reader(f_in)
            
            # 1. 读取标题行（参数名称）
            try:
                headers = next(reader) # 这是第1行 
            except StopIteration:
                print(f"错误: 文件 '{param_csv}' 为空。")
                return

            # 2. 查找指定的数据行
            data_row = None
            current_line_number = 1  # 已经读了第1行
            
            for row in reader:
                current_line_number += 1
                if current_line_number == target_line_number:
                    data_row = row # 
                    break
            
            # 检查是否找到了行
            if data_row is None:
                print(f"错误: 未在 '{param_csv}' 中找到行号 {target_line_number}。")
                print(f"       文件总共只有 {current_line_number} 行。")
                return

            # 3. 检查列数是否匹配
            if len(headers) != len(data_row):
                print(f"错误: 第 1 行的标题数 ({len(headers)}) 与第 {target_line_number} 行的数据数 ({len(data_row)}) 不匹配。")
                return

            # 4. 开始写入输出文件
            with open(output_txt, mode='w', encoding='utf-8') as f_out:
                # 遍历所有参数名和对应的值
                for name, value in zip(headers, data_row):
                    
                    # 应用格式化规则：
                    # 根据 case1_best.txt ，以 _m 结尾的参数 (multiplier) 似乎是整数。
                    # 其他（如 _l, _fw, _segW, C..._l）是物理尺寸，需要加 'u' 后缀。
                    if name.strip().endswith('_m'):
                        # 将 "20.0" 这样的值转换为整数 "20" [cite: 1, 2]
                        try:
                            value_str = str(int(float(value)))
                        except ValueError:
                            value_str = value # 如果转换失败，使用原始值
                    else:
                        # 附加 'u' (micro) 后缀 
                        value_str = f"{value}u"
                    
                    # 写入格式化后的行 
                    f_out.write(f"parameter,{name.strip()},{value_str}\n")

            print("\n--- 转换成功! ---")
            print(f"  输入文件: {param_csv}")
            print(f"  读取行号: {target_line_number}")
            print(f"  输出文件: {output_file}")

    except Exception as e:
        print(f"发生了一个意外错误: {e}")

# --- 运行脚本 ---
if __name__ == "__main__":
    convert_csv_row_to_params(param_file, output_file, line_to_process)
