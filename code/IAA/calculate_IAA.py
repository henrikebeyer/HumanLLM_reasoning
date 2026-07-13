import json
import numpy as np
import krippendorff
from thefuzz import fuzz

def parse_aif_graph(graph_data):
    """
    Parses an AIF graph to extract I-nodes and directed relations.
    Returns:
        i_nodes: dict of {nodeID: text}
        relations: dict of {(source_id, target_id): relation_type}
    """
    aif = graph_data.get('AIF', {})
    nodes = {n['nodeID']: n for n in aif.get('nodes', [])}
    edges = aif.get('edges', [])
    
    i_nodes = {k: v['text'] for k, v in nodes.items() if v['type'] == 'I'}
    
    # Track edges going into and out of relation nodes (RA, CA, MA, etc.)
    incoming_to_rel = {} # rel_id -> source_i_node_id
    outgoing_from_rel = {} # rel_id -> target_i_node_id
    
    for edge in edges:
        frm, to = edge['fromID'], edge['toID']
        if to in nodes and nodes[to]['type'] != 'I':
            incoming_to_rel[to] = frm
        if frm in nodes and nodes[frm]['type'] != 'I':
            outgoing_from_rel[frm] = to

    # Build the relation mapping: (source_I, target_I) -> Relation Type
    relations = {}
    for rel_id, rel_node in nodes.items():
        if rel_node['type'] != 'I':
            source_id = incoming_to_rel.get(rel_id)
            target_id = outgoing_from_rel.get(rel_id)
            if source_id and target_id:
                relations[(source_id, target_id)] = rel_node['type']
                
    return i_nodes, relations

def align_graphs_and_calculate_alpha(graph_a, graph_b, fuzzy_threshold=90):
    i_nodes_A, relations_A = parse_aif_graph(graph_a)
    i_nodes_B, relations_B = parse_aif_graph(graph_b)
    
    # 1. Map Graph B I-nodes to Graph A I-nodes via fuzzy matching
    b_to_a_map = {}
    for b_id, b_text in i_nodes_B.items():
        best_match = None
        highest_score = 0
        for a_id, a_text in i_nodes_A.items():
            score = fuzz.ratio(b_text.strip(), a_text.strip())
            if score > highest_score:
                highest_score = score
                best_match = a_id
        
        if highest_score >= fuzzy_threshold:
            b_to_a_map[b_id] = best_match

    # Map B's relations into A's coordinate space based on matched nodes
    aligned_relations_B = {}
    for (src_B, tgt_B), rel_type in relations_B.items():
        src_A = b_to_a_map.get(src_B)
        tgt_A = b_to_a_map.get(tgt_B)
        if src_A and tgt_A:
            aligned_relations_B[(src_A, tgt_A)] = rel_type

    # 2 & 3. Create the aligned arrays covering all pairs identified in A and B
    all_pairs = set(relations_A.keys()).union(set(aligned_relations_B.keys()))
    
    annotator_a_labels = []
    annotator_b_labels = []
    
    # Create a unified categorical encoding mapped to integers
    unique_labels = set(list(relations_A.values()) + list(aligned_relations_B.values()))
    unique_labels.add("None")
    label_to_int = {label: i for i, label in enumerate(sorted(unique_labels))}
    
    for pair in all_pairs:
        rel_a = relations_A.get(pair, "None")
        rel_b = aligned_relations_B.get(pair, "None")
        
        annotator_a_labels.append(label_to_int[rel_a])
        annotator_b_labels.append(label_to_int[rel_b])
        
    reliability_data = np.array([annotator_a_labels, annotator_b_labels])
    
    # Calculate Krippendorff's alpha for nominal categorical data
    alpha = krippendorff.alpha(reliability_data=reliability_data, level_of_measurement='nominal')
    
    return alpha, label_to_int

# Usage (assuming graph_A_json and graph_B_json are your loaded dictionaries):
annotator_b_json = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output\\Human_modif\\P06_puzzle2_Einstein_modif.json"
annotator_a_json = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output\\Human_modif\\Reasoning_annotation_IAA.json"

with open(annotator_a_json, "r") as f:
    graph_A_json = json.load(f)
    

# graph_A_json = {...}
# graph_B_json = {...}
# alpha_score, label_mapping = align_graphs_and_calculate_alpha(graph_A_json, graph_B_json)
# print(f"Krippendorff's Alpha: {alpha_score:.4f}")

# import pandas as pd
# import numpy as np
# import json
# from difflib import SequenceMatcher
# from sklearn.metrics import cohen_kappa_score

# annotator_b_json = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output\\Human_modif\\P06_puzzle2_Einstein_modif.json"
# annotator_a_json = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output\\Human_modif\\Reasoning_annotation_IAA.json"

# import json
# from sklearn.metrics import cohen_kappa_score

# def parse_aif(aif_data):
#     """
#     Extracts I-nodes and builds a dictionary of relation pairs from AIF JSON.
#     Returns:
#         i_nodes: dict of {nodeID: text}
#         relations: dict of {(source_id, target_id): relation_type}
#     """
#     nodes = {str(n['nodeID']): n for n in aif_data['AIF']['nodes']}
#     edges = aif_data['AIF']['edges']

#     # Separate I-nodes and Relation nodes
#     i_nodes = {k: v['text'] for k, v in nodes.items() if v['type'] == 'I'}
#     relation_nodes = {k: v['type'] for k, v in nodes.items() if v['type'] in ['RA', 'MA', 'CA']}

#     # Track which I-nodes go into/out of which Relation nodes
#     rel_sources = {k: [] for k in relation_nodes}
#     rel_targets = {k: [] for k in relation_nodes}

#     for edge in edges:
#         from_id = str(edge['fromID'])
#         to_id = str(edge['toID'])
        
#         # Edge from Premise to Relation
#         if to_id in relation_nodes and from_id in i_nodes:
#             rel_sources[to_id].append(from_id)
#         # Edge from Relation to Conclusion
#         if from_id in relation_nodes and to_id in i_nodes:
#             rel_targets[from_id].append(to_id)

#     # Build pairs: (source, target) -> relation_type
#     relations = {}
#     for rel_id, rel_type in relation_nodes.items():
#         for src in rel_sources.get(rel_id, []):
#             for tgt in rel_targets.get(rel_id, []):
#                 relations[(src, tgt)] = rel_type

#     return i_nodes, relations

# def calculate_jaccard(text1, text2):
#     """Calculates word-level Jaccard overlap between two strings."""
#     set1 = set(text1.lower().split())
#     set2 = set(text2.lower().split())
#     if not set1 and not set2: 
#         return 0.0
#     return len(set1.intersection(set2)) / len(set1.union(set2))

# def align_nodes(nodes_a, nodes_b, threshold=0.5):
#     """
#     Aligns Annotator B's nodes to Annotator A's nodes based on text overlap.
#     Returns a dictionary mapping B's nodeIDs to A's nodeIDs.
#     """
#     mapping_b_to_a = {}
    
#     for b_id, b_text in nodes_b.items():
#         best_match = None
#         best_score = 0.0
        
#         for a_id, a_text in nodes_a.items():
#             score = calculate_jaccard(b_text, a_text)
#             if score > best_score:
#                 best_score = score
#                 best_match = a_id
                
#         if best_score >= threshold:
#             mapping_b_to_a[b_id] = best_match
            
#     return mapping_b_to_a

# import difflib

# def align_nodes_strict(nodes_a, nodes_b, threshold=0.85):
#     """
#     Aligns Annotator B's nodes to Annotator A's nodes using strict character-level 
#     sequence matching to prevent repetitive logic-puzzle phrases from misaligning.
#     """
#     mapping_b_to_a = {}
    
#     for b_id, b_text in nodes_b.items():
#         best_match = None
#         best_score = 0.0
        
#         # Clean the string: lowercase and remove trailing/leading whitespace
#         clean_b = b_text.strip().lower()
        
#         for a_id, a_text in nodes_a.items():
#             clean_a = a_text.strip().lower()
            
#             # Calculate character-by-character sequence similarity
#             score = difflib.SequenceMatcher(None, clean_b, clean_a).ratio()
            
#             if score > best_score:
#                 best_score = score
#                 best_match = a_id
                
#         # 0.85 is the sweet spot. It allows for minor punctuation/highlighting 
#         # differences but prevents "not into #2" from matching "not into #3" (which scores ~0.83)
#         if best_score >= threshold:
#             mapping_b_to_a[b_id] = best_match
            
#     return mapping_b_to_a

# def calculate_agreement(json_file_a, json_file_b, jaccard_threshold=0.5):
#     """Parses files, aligns nodes, translates relations, and computes Kappa."""
    
#     # 1. Load Data
#     with open(json_file_a, 'r') as f:
#         data_a = json.load(f)
#     with open(json_file_b, 'r') as f:
#         data_b = json.load(f)
        
#     nodes_a, relations_a = parse_aif(data_a)
#     nodes_b, relations_b = parse_aif(data_b)
    
#     # 2. Align Annotator B's I-nodes to Annotator A
#     mapping_b_to_a = align_nodes_strict(nodes_a, nodes_b) #, threshold=jaccard_threshold)
    
#     # 3. Translate Annotator B's relations into Annotator A's Node IDs
#     translated_relations_b = {}
#     for (src_b, tgt_b), rel_type in relations_b.items():
#         # Only translate if BOTH nodes successfully aligned to Annotator A
#         # if src_b in mapping_b_to_a and tgt_b in mapping_b_to_a:
#         src_a = mapping_b_to_a[src_b]
#         tgt_a = mapping_b_to_a[tgt_b]
#         translated_relations_b[(src_a, tgt_a)] = rel_type
            
#     # 4. Build the Coding Matrix for Kappa
#     # We only care about pairs where at least one annotator made a link
#     all_active_pairs = set(relations_a.keys()).union(set(translated_relations_b.keys()))
    
#     labels_a = []
#     labels_b = []
    
#     for pair in all_active_pairs:
#         labels_a.append(relations_a.get(pair, 'None'))
#         labels_b.append(translated_relations_b.get(pair, 'None'))
        
#     # Print a quick matrix for transparency
#     print("Coding Matrix (Annotator A vs Annotator B):")
#     for i, pair in enumerate(all_active_pairs):
#         print(f"Pair {pair}: A = {labels_a[i]:<4} | B = {labels_b[i]:<4}")
    
#     # 5. Calculate Cohen's Kappa
#     if not labels_a:
#         print("\nNo relations found to compare.")
#         return
        
#     kappa = cohen_kappa_score(labels_a, labels_b)
#     print(f"\nCohen's Kappa: {kappa:.4f}")
    
#     return kappa

# # --- Execution Example ---
# calculate_agreement(annotator_a_json, annotator_b_json)