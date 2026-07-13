import pandas as pd
import os
import re
import json

traces_path = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\R1_traces"

# Discourse markers list
DISCOURSE_MARKERS = [
    "therefore", "thus", "hence", "so", "because", "since", "as",
    "however", "but", "yet", "although", "though", "while",
    "moreover", "furthermore", "additionally", "also", "besides",
    "in conclusion", "finally", "consequently", "as a result",
    "for example", "for instance", "such as", "like",
    "in other words", "that is", "namely", "i.e.", "e.g.",
    "on the other hand", "alternatively", "instead", "rather",
    "first", "second", "third", "next", "then", "after that",
    "suppose", "assume", "let", "consider", "notice", "observe",
    "must be", "cannot be", "must have", "cannot have", "i guess", "i assume", "could", "might"
]

def extract_items_from_answer(answer_text):
    """Extract puzzle items from answer table (separated by |)"""
    items = set()
    # Split by | and extract non-empty values
    rows = answer_text.strip().split("\n")
    for row in rows[1:]:
        cells = [cell.strip() for cell in row.split("|") if cell.strip()][1:]
        items.update(cells)
    print(len(list(items)))
    return list(items)

def extract_discourse_markers(text):
    """Extract discourse markers from text using full-word matching"""
    markers = []
    for marker in DISCOURSE_MARKERS:
        # use lookaround to ensure marker is not part of a larger word
        pattern = r'(?<!\w)' + re.escape(marker) + r'(?!\w)'
        if re.search(pattern, text, flags=re.IGNORECASE):
            markers.append(marker)
    return list(set(markers))

def map_step_type_to_xaif(step_type):
    """Map step types to xAIF node types"""
    type_mapping = {
        "Premise": "P",
        "Derived inference": "I",
        "Hypothesis": "H",
        "Backtrack / Revision": "B",
        "Elimination": "E",
        "Meta-cognition": "M",
        "Irrelevant / Off Topic": "O",
        "Final Answer": "F"
    }
    return type_mapping.get(step_type, "I")

dfs = {}
for file in os.listdir(traces_path):
    if not "_old" in file and file.endswith(".tsv"):
        df = pd.read_csv(traces_path+"\\"+file, sep="\t")
    
        dfs[file.split(".")[0]] = df
        

targets = ['R1-Zebra_orig_NL_zeroShot',
           'R1-Zebra_5domain_replacements_zeroShot',
           'R1-Zebra_3domain_replacements_zeroShot',
           'R1-Zebra_orig_zeroShot',
           'R1-Zebra_4domain_replacements_zeroShot',
           'R1-Einstein_orig_NL_zeroShot',
           'R1-Einstein_5domain_replacements_zeroShot',
           'R1-Einstein_3domain_replacements_zeroShot', 
           'R1-Einstein_4domain_replacements_zeroShot',
           'R1-Einstein_orig_zeroShot']
        
# ['R1-Einstein_1domain_replacements_zeroShot', 
# 'R1-Einstein_2domain_replacements_zeroShot', 
# 'R1-Einstein_3domain_replacements_zeroShot', 
# 'R1-Einstein_4domain_replacements_zeroShot', 
# 'R1-Einstein_5domain_replacements_zeroShot', 
# 'R1-Einstein_lexical_replacements_zeroShot', 
# 'R1-Einstein_orig_NL_zeroShot', 
# 'R1-Einstein_orig_zeroShot', 
# 'R1-Zebra_1domain_replacements_zeroShot', 
# 'R1-Zebra_2domain_replacements_zeroShot', 
# 'R1-Zebra_3domain_replacements_zeroShot', 
# 'R1-Zebra_4domain_replacements_zeroShot', 
# 'R1-Zebra_5domain_replacements_zeroShot', 
# 'R1-Zebra_lexical_replacements_zeroShot', 
# 'R1-Zebra_orig_NL_zeroShot', 
# 'R1-Zebra_orig_zeroShot'] 
i = 0
for name, df in dfs.items():
    if name in targets:
        xaif_nodes = {
            "nodes": {}
        }
        xaif_edges = {
            "edges": []
        }
        
        reasoning_trace = df.output[0].split("#############")[0]
        answer = df.output[0].split("#############")[1]
        
        items = extract_items_from_answer(answer)

        clauses = reasoning_trace.split(".")
        clauses.append(answer)
        
        nodes_filename = os.path.join(traces_path, "json_for_manual", name + "_nodes.json")
        edges_filename = os.path.join(traces_path, "json_for_manual", name + "_edges.json")

        for idx, clause_text in enumerate(clauses):
            clause_text = re.sub(r"\n\n\d+", "", clause_text)
            discourse_markers = []
            items_mentioned = []
            
            if len(clause_text.strip().split(" ")) > 1:
                discourse_markers = extract_discourse_markers(clause_text)
                for item in items:
                    pattern = r'(?<!\w)' + re.escape(item) + r'(?!\w)'
                    if re.search(pattern, clause_text, flags=re.IGNORECASE):
                        items_mentioned.append(item)
            
            node_id = f"node{idx+1}"
            node = {
                "text": clause_text.strip(),
                "type": "",
                "id": node_id,
                "session_id": f"LLM_0{i}",
                "solver_type": "LLM",
                "puzzle_id": name,
                "correctness": "",
                "grounding": False,
                "rule_type": "",
                "logical_fallacy": False,
                "misread": False,
                "omission": False,
                "overgeneralisation": False,
                "hallucination": False,
                "search_strategy_failure": False,
                "discourse_markers": discourse_markers,
                "items_mentioned": items_mentioned,
                "clues_used": []
            }
            xaif_nodes["nodes"][node_id] = node
            
            # Create edges from previous node to current node (linear reasoning chain)
            if idx > 0:
                prev_node_id = f"node{idx}"
                edge = {
                    "fromId": prev_node_id,
                    "toId": node_id,
                    "id": f"edge{idx}"
                }
                xaif_edges["edges"].append(edge)
        
        i += 1
        
        with open(nodes_filename, "w", encoding="utf-8") as f:
            json.dump(xaif_nodes, f, ensure_ascii=False, indent=2)
        
        with open(edges_filename, "w", encoding="utf-8") as f:
            json.dump(xaif_edges, f, ensure_ascii=False, indent=2)