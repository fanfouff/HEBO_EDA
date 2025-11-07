# 处理脚本（save_requirements.py）
with open("/home/seu/HEBO/HEBO/req_seuserver.txt", "r", encoding="utf-8") as f:
    lines = f.readlines()

# 过滤空行和无效行，提取包名和版本
requirements = []
for line in lines:
    line = line.strip()
    if not line:
        continue
    # 按空格分割（包名和版本之间可能有多个空格）
    parts = line.split()
    if len(parts) == 2:
        pkg, ver = parts
        requirements.append(f"{pkg}=={ver}")

# 写入新的requirements.txt
with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(requirements))