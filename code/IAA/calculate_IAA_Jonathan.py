import json
import re
import networkx as nx
import krippendorff
from sklearn.metrics import cohen_kappa_score, f1_score


annotator_1_json = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output\\Human_modif\\P06_puzzle2_Einstein_modif.json"
annotator_2_json = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output\\Human_modif\\Reasoning_annotation_IAA.json"


# --- Data Input ---
# Place your graph data here
with open(annotator_1_json, 'r') as f:
    graph1_data = json.load(f)
with open(annotator_2_json, 'r') as f:
    graph2_data = json.load(f)

#graph1_data = { "AIF": { "nodes": [...], "edges": [...] } } # Insert Graph 1 JSON here
#graph2_data = { "AIF": { "nodes": [...], "edges": [...] } } # Insert Graph 2 JSON here

def parse_aif(aif_data):
    """
    Extracts I-nodes and builds a dictionary of relation pairs from AIF JSON.
    Returns:
        i_nodes: dict of {nodeID: text}
        relations: dict of {(source_id, target_id): relation_type}
    """
    nodes = {str(n['nodeID']): n for n in aif_data['AIF']['nodes']}
    edges = aif_data['AIF']['edges']


    # Separate I-nodes and Relation nodes
    i_nodes = {k: v['text'] for k, v in nodes.items() if v['type'] == 'I'}
    relation_nodes = {k: v['type'] for k, v in nodes.items() if v['type'] in ['RA', 'MA', 'CA']}


    # Track which I-nodes go into/out of which Relation nodes
    rel_sources = {k: [] for k in relation_nodes}
    rel_targets = {k: [] for k in relation_nodes}


    for edge in edges:
        from_id = str(edge['fromID'])
        to_id = str(edge['toID'])
        
        # Edge from Premise to Relation
        if to_id in relation_nodes and from_id in i_nodes:
            rel_sources[to_id].append(from_id)
        # Edge from Relation to Conclusion
        if from_id in relation_nodes and to_id in i_nodes:
            rel_targets[from_id].append(to_id)


    # Build pairs: (source, target) -> relation_type
    relations = {}
    for rel_id, rel_type in relation_nodes.items():
        for src in rel_sources.get(rel_id, []):
            for tgt in rel_targets.get(rel_id, []):
                relations[(src, tgt)] = rel_type

    G = nx.Graph()
    for node_id in i_nodes:
        G.add_node(node_id, text=i_nodes[node_id])
    for edge in relations:
        G.add_edge(edge[0], edge[1], rel_type=relations[edge])
    return G

def get_tokens(text):
    """Normalize and tokenize text for Jaccard calculation."""
    text = re.sub(r'[^\w\s]', '', text.lower())
    return set(text.split())

def jaccard_similarity(text1, text2):
    s1 = get_tokens(text1)
    s2 = get_tokens(text2)
    if not s1 and not s2: return 0
    intersection = len(s1.intersection(s2))
    union = len(s1.union(s2))
    return intersection / union if union != 0 else 0

def longest_common_substring_ratio(text1, text2):
    if not text1 or not text2: return 0
    len1, len2 = len(text1), len(text2)
    # Create a DP table to store lengths of common suffixes
    # table[i][j] stores the length of LCS of text1[0..i-1] and text2[0..j-1] if this LCS ends at position i-1 resp. j-1
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    max_len = 0
    
    for i in range(0, len1):
        for j in range(0, len2):
            if text1[i] == text2[j]:
                dp[i+1][j+1] = dp[i][j] + 1
                if dp[i+1][j+1] > max_len:
                    max_len = dp[i+1][j+1]
            else:
                dp[i+1][j+1] = 0
                
    # Normalize by the length of the longer string
    return 2 * max_len / (len1 + len2)
    

def calculate_agreement(g1_json, g2_json):
    G1 = parse_aif(g1_json)
    G2 = parse_aif(g2_json)

    # 1. Find pairs with Jaccard >= 0.75
    candidates = []
    for n1 in G1.nodes(data=True):
        for n2 in G2.nodes(data=True):
            #score = jaccard_similarity(n1[1]['text'], n2[1]['text'])
            score = longest_common_substring_ratio(n1[1]['text'], n2[1]['text'])
            if score >= 0.39:
                candidates.append((n1[0], n2[0], score))

    # 2. Bijective Mapping (Highest Jaccard first)
    candidates.sort(key=lambda x: x[2], reverse=True)
    
    mapping_G1_G2 = {}
    mapping_G2_G1 = {}
    matched_n1 = set()
    matched_n2 = set()

    print("--- Matched Pairs ---")
    candidates_dict = {}
    for n1, n2, score in candidates:
        candidates_dict[n1, n2]=score
        if n1 in matched_n1: 
            #print(f"Match: {n1} <-> {n2} ({G1.nodes(data=True)[n1]['text']} <-> {G2.nodes(data=True)[n2]['text']}), score {candidates_dict[n1, n2]}")
            #print(f"Match: {n1} <-> {mapping_G1_G2[n1]} ({G1.nodes(data=True)[n1]['text']} <-> {G2.nodes(data=True)[mapping_G1_G2[n1]]['text']}), score {candidates_dict[n1, mapping_G1_G2[n1]]}")
            #print(f"")
            continue
        elif n2 in matched_n2:
            #print(f"Match: {n1} <-> {n2} ({G1.nodes(data=True)[n1]['text']} <-> {G2.nodes(data=True)[n2]['text']}), score {candidates_dict[n1, n2]}")
            #print(f"Match: {mapping_G2_G1[n2]} <-> {n2} ({G1.nodes(data=True)[mapping_G2_G1[n2]]['text']} <-> {G2.nodes(data=True)[n2]['text']}), score {candidates_dict[mapping_G2_G1[n2], n2]}")
            #print(f"")
            continue
        else:
            mapping_G1_G2[n1] = n2
            mapping_G2_G1[n2] = n1
            matched_n1.add(n1)
            matched_n2.add(n2)
    print ("done matching pairs")
    
    # for n1 in mapping_G1_G2:
    #     n2 = mapping_G1_G2[n1]
    #     print(f"{G1.nodes(data=True)[n1]['text']} <-> {G2.nodes(data=True)[n2]['text']}, score {candidates_dict[n1,n2]}")
        
        
    
    print(f"len(G1.nodes) - len(matched_n1) = {len(G1.nodes)} - {len(matched_n1)} = {len(G1.nodes) - len(matched_n1)}")
    print(f"len(G2.nodes) - len(matched_n2) = {len(G2.nodes)} - {len(matched_n2)} = {len(G2.nodes) - len(matched_n2)}")
    dice_coefficient_nodes = 2 * len(matched_n1) / (len(G1.nodes) + len(G2.nodes))                #https://en.wikipedia.org/wiki/Dice-S%C3%B8rensen_coefficient
    print(f"dice_coefficient_nodes = {dice_coefficient_nodes}")
    jaccard_index_nodes = len(matched_n1) / (len(G1.nodes) + len(G2.nodes) - len(matched_n1))     #https://en.wikipedia.org/wiki/Jaccard_index
    print(f"jaccard_index_nodes = {jaccard_index_nodes}")

    # 3. Create Subgraphs
    G1_sub = G1.subgraph(matched_n1).copy()
    G2_sub = G2.subgraph(matched_n2).copy()
    print ("done creating subgraphs")

    # 4. Graph Edit Distance
    # Note: GED is NP-hard, this utilizes the NetworkX approximation/exact solver
    matched_edges = []
    difflabel_edges = []
    G1_only_edges = []
    G2_only_edges = []
    for e1 in G1_sub.edges(data=True):
        a1 = e1[0]             # get nodes of e1
        b1 = e1[1]             # get nodes of e1
        a2 = mapping_G1_G2[a1] # get nodes of e2
        b2 = mapping_G1_G2[b1] # get nodes of e2
        e2 = (a2,b2)           # get e2
        if e2 in G2_sub.edges(data=False):
            if G2_sub.edges[a2,b2] == G1_sub.edges[a1,b1]:
                matched_edges.append((e1, (a2, b2, G2_sub.edges[a2,b2])))
            else :
                #print(f"{G2_sub.edges[a2,b2]} not equal to {G1_sub.edges[a1,b1]}")
                difflabel_edges.append((e1, (a2, b2, G2_sub.edges[a2,b2])))
        else :
            #print(f"{e2} not in {G2_sub.edges(data=False)}")
            G1_only_edges.append(e1)
            
    for e2 in G2_sub.edges(data=True):
        a2 = e2[0]           # get nodes of e1
        b2 = e2[1]           # get nodes of e1
        a1 = mapping_G2_G1[a2] # get nodes of e2
        b1 = mapping_G2_G1[b2] # get nodes of e2
        e1 = (a1,b1)         # get e2
        if e1 in G1_sub.edges(data=False):
            if G2_sub.edges[a2,b2] == G1_sub.edges[a1,b1]:
                #print(f"{G2_sub.edges[a2,b2]} not equal to {G1_sub.edges[a1,b1]}")
                continue # needs not be saved in matched_edges twice
            else :                                                                     
                #print(f"{G2_sub.edges[a2,b2]} not equal to {G1_sub.edges[a1,b1]}")    
                continue # needs not be saved in difflabel twice
        else :                                                                         
            #print(f"{e1} not in {G1_sub.edges(data=False)}")                          
            G2_only_edges.append(e2)                                                   
    
    n = len(G1_sub.nodes)
    theo_max = int((n*(n-1))/2)
    
    annot_dict = {"Graph1":[None for i in range(theo_max-len(G1_sub.edges))],
                  "Graph2":[None for i in range(theo_max-len(G1_sub.edges))],
                  "Label1":["no Relation" for i in range(theo_max-len(G1_sub.edges))],
                  "Label2":["no Relation" for i in range(theo_max-len(G1_sub.edges))]}
    for shared_edges in matched_edges:
        nodes1 = shared_edges[0][:2]
        nodes2 = shared_edges[1][:2]
        label1 = shared_edges[0][2]["rel_type"]
        label2 = shared_edges[1][2]["rel_type"]
        annot_dict['Graph1'].append(nodes1)
        annot_dict["Graph2"].append(nodes2)
        annot_dict["Label1"].append(label1)
        annot_dict["Label2"].append(label2)
        
        
    for shared_edges in difflabel_edges:
        nodes1 = shared_edges[0][:2]
        nodes2 = shared_edges[1][:2]
        label1 = shared_edges[0][2]["rel_type"]
        label2 = shared_edges[1][2]["rel_type"]
        annot_dict['Graph1'].append(nodes1)
        annot_dict["Graph2"].append(nodes2)
        annot_dict["Label1"].append(label1)
        annot_dict["Label2"].append(label2)

    print(len(annot_dict['Graph1']))
    for g1_edge in G1_only_edges:
        nodes1 = g1_edge[:2]
        nodes2 = None
        label1 = g1_edge[2]["rel_type"]
        label2 = "no Relation"
        annot_dict['Graph1'].append(nodes1)
        annot_dict["Graph2"].append(nodes2)
        annot_dict["Label1"].append(label1)
        annot_dict["Label2"].append(label2)
        
    for g2_edge in G2_only_edges:
        nodes1 = None
        nodes2 = g2_edge[:2]
        label1 = "no Relation"
        label2 = g2_edge[2]["rel_type"]
        annot_dict['Graph1'].append(nodes1)
        annot_dict["Graph2"].append(nodes2)
        annot_dict["Label1"].append(label1)
        annot_dict["Label2"].append(label2)
    
    
    print(f"len(matched_edges): {len(matched_edges)}")
    print(f"len(difflabel_edges): {len(difflabel_edges)}")
    print(f"len(G1_only_edges): {len(G1_only_edges)}")
    print(f"len(G2_only_edges): {len(G2_only_edges)}")
    
    # for l1, l2 in zip(annot_dict["Label1"], annot_dict["Label2"]):
    #     print("L1: ", l1, "\tL2: ", l2)
    
    dice_coefficient = 2 * len(matched_edges) / (2 * len(matched_edges) + 2 * len(difflabel_edges) + len(G1_only_edges) + len(G2_only_edges)) #https://en.wikipedia.org/wiki/Dice-S%C3%B8rensen_coefficient
    print(f"dice_coefficient = {dice_coefficient}")
    jaccard_index = len(matched_edges) / (len(matched_edges) + len(difflabel_edges) + len(G1_only_edges) + len(G2_only_edges))            #https://en.wikipedia.org/wiki/Jaccard_index
    print(f"jaccard_index = {jaccard_index}")
    
    dice_coefficient = (2 * len(matched_edges) + 2 * len(difflabel_edges)) / (2 * len(matched_edges) + 2 * len(difflabel_edges) + len(G1_only_edges) + len(G2_only_edges)) #https://en.wikipedia.org/wiki/Dice-S%C3%B8rensen_coefficient
    print(f"dice_coefficient_ignoring_label = {dice_coefficient}")
    jaccard_index = (len(matched_edges) + len(difflabel_edges)) / (len(matched_edges) + len(difflabel_edges) + len(G1_only_edges) + len(G2_only_edges))            #https://en.wikipedia.org/wiki/Jaccard_index
    print(f"jaccard_index_ignoring_label = {jaccard_index}")
    
    alpha = krippendorff.alpha(reliability_data=[annot_dict["Label1"], annot_dict["Label2"]], level_of_measurement='nominal')
    kappa = cohen_kappa_score(y1=annot_dict["Label1"], y2=annot_dict["Label2"])
    f1 = f1_score(y_pred=annot_dict["Label1"], y_true=annot_dict["Label2"], average="macro")
    
    
    print(f"Krippendorff's alpha is: {alpha}")
    print(f"Cohen's Kappa is: {kappa}")
    print(f"F1 score is: ", f1)

if __name__ == "__main__":
    calculate_agreement(graph1_data, graph2_data)