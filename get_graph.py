targets = []  # save instance identifiers
with open("./case1_extractcdfVal_0.txt", "r") as f:
	for line in f:
	    # Read each line and extract the part after the comma
	    part = line.strip().split(",")[1].strip('"')
	    # Read "NM" prefix and extract "NM10"
	    inst_identifier = part.split("_")[0]
	    targets.append(inst_identifier)
         unique_inst_names = list(set(targets))
with open("instances.txt", "w") as out_f:
    for item in unique_inst_names:
        out_f.write(f"{item}\n")

import pyAether as ae

# Open design (ensure library, cell, and view are correct)
cv = ae.dbOpenCV(lib="2025_EDA_case1", cell="OPA", view="schematic")

# Write topology information to file
with open("graph_eda.txt", "w") as graph_f:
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
                    # Get topology information (this is a simple example, actual implementation may vary)
print("topogy info have loaded to graph_eda.txt")
