import json
import pandas as pd
import os
import networkx as nx
from collections import Counter, defaultdict


def normalize_to_percentages(df, value_col, min_pct=1.0):
    """
    Convert counts to percentages of the total in the dataframe.
    Keeps only entries at or above the requested percentage threshold.
    """
    total = df[value_col].sum()
    if total > 0:
        df[value_col] = (df[value_col] / total) * 100.0
    return df[df[value_col] >= min_pct].reset_index(drop=True)


def build_relation_graph(data):
    """
    Transforms the Text-Relation bipartite graph into a pure Relation-Relation graph.
    """
    aif = data.get('AIF', data) # Handle if 'AIF' wrapper exists or not
    raw_nodes = {n['nodeID']: n for n in aif['nodes']}
    

    # We need to quickly find children/parents of any node
    children = defaultdict(list)
    parents = defaultdict(list)
    
    for edge in aif['edges']:
        u, v = edge['fromID'], edge['toID']
        children[u].append(v)
        parents[v].append(u)

    # We filter for types typically used for relations (RA=Inference, CA=Conflict, MA=Rephrase)
    relation_types = {'RA', 'CA', 'MA'} 
    relation_nodes = [
        nid for nid, attr in raw_nodes.items() 
        if attr.get('type') in relation_types
    ]

    # We want patterns like: "Preliminary Position Deduction (RA)" -> "Contradiction (CA)"
    rel_graph = nx.DiGraph()

    for r_node in relation_nodes:
        # Get metadata for the label
        rtype = raw_nodes[r_node].get('type')
        rtext = raw_nodes[r_node].get('text', 'Unknown')
        
        # Add the relation node to our new mining graph
        # We use a tuple (Type, Subtype) as the label for pattern mining later
        rel_graph.add_node(r_node, label=(rtype, rtext))
        
        # Logic: Look at the outputs of this relation.
        # If output is TextNode -> Find relations that consume this TextNode.
        # If output is RelationNode -> That is a direct connection.
        
        outputs = children[r_node]
        
        for out_node in outputs:
            target_type = raw_nodes[out_node].get('type')
            
            if target_type == 'I': # It's an Information/Text node
                # Who consumes this text?
                consumers = children[out_node]
                for consumer in consumers:
                    if raw_nodes[consumer].get('type') in relation_types:
                        # FOUND PATTERN: r_node -> text -> consumer
                        rel_graph.add_edge(r_node, consumer)
            
            elif target_type in relation_types:
                # FOUND PATTERN: r_node -> consumer (Direct/Meta-relation)
                rel_graph.add_edge(r_node, out_node)

    return rel_graph, raw_nodes


def mine_patterns(rel_graph, raw_nodes):
    sequences = []
    
    # Simple frequent sequence mining (Length 2: Pairs)
    for u, v in rel_graph.edges():
        source_label = raw_nodes[u].get('type')  # e.g., "Preliminary Position Deduction"
        target_label = raw_nodes[v].get('type')  # e.g., "Contradiction"
        
        sequences.append(f"{source_label} -> {target_label}")
    
    return Counter(sequences)

def mine_variable_length_patterns(rel_graph, raw_nodes, min_len=2, max_len=5):
    """
    Finds relation chains of length min_len to max_len.
    Example: 
      Len 2: A -> B
      Len 3: A -> B -> C
    """
    patterns = defaultdict(int)
    
    # We iterate over every node as a potential start of a chain
    for source in rel_graph.nodes():
        # Optimization: Only start traversing from nodes that actually have outgoing edges
        if rel_graph.out_degree(source) == 0:
            continue
            
        # Use DFS to find all paths up to max_len
        # limit=max_len-1 because networkx counts edges, but we usually think in nodes.
        # If you want a chain of 3 relations (A->B->C), that is 2 edges.
        paths = nx.all_simple_paths(rel_graph, source, target=None, cutoff=max_len-1)
        
        # Generator that yields paths. We must consume it carefully.
        # Note: networkx all_simple_paths usually requires a target. 
        # For 'all targets', we can use a simpler DFS approach manually 
        # to avoid providing every single other node as a target.
        
        # -- Optimized DFS for all paths from 'source' --
        stack = [(source, [source])]
        while stack:
            (curr, path) = stack.pop()
            
            # 1. Process the current path if it meets length requirements
            if len(path) >= min_len:
                # Convert Node IDs to Labels (Type + Text)
                # We use a tuple for the signature so it's hashable
                signature = tuple(
                    f"{raw_nodes[n]['type']}" #({raw_nodes[n]['type']})" 
                    for n in path
                )
                patterns[signature] += 1
            
            # 2. Extend path if under max length
            if len(path) < max_len:
                for neighbor in rel_graph.successors(curr):
                    # Prevent cycles in simple path
                    if neighbor not in path:
                        stack.append((neighbor, path + [neighbor]))

    return patterns

def analyze_conflict_contexts(data):
    """
    Focuses on CA (Contradiction) nodes and extracts the text of their 
    immediate predecessors (sources) and successors (targets).
    """
    aif = data.get('AIF', data)
    
    # 1. Build the Full Graph (All Nodes: Text + Relations)
    G = nx.DiGraph()
    
    # Store attributes for easy lookup later
    node_lookup = {}
    for n in aif['nodes']:
        G.add_node(n['nodeID'], **n)
        node_lookup[n['nodeID']] = n
        
    for e in aif['edges']:
        G.add_edge(e['fromID'], e['toID'])

    # 2. Identify Conflict Nodes
    conflict_nodes = [
        n for n, attr in G.nodes(data=True) 
        if attr.get('type') == 'CA' or attr.get('type') == 'Conflict'
    ]

    # 3. Analyze Surroundings
    # We want to know: "What text frequently CAUSES a conflict?"
    
    antecedent_texts = []  # What leads to the conflict?
    consequent_texts = []  # What results from the conflict?
    
    # Dictionary to map specific text to the CA nodes involving it (for traceability)
    text_to_conflict_map = defaultdict(list)

    for ca_node in conflict_nodes:
        # Get Predecessors (The "Why" / Inputs)
        predecessors = list(G.predecessors(ca_node))
        for p in predecessors:
            # Check if predecessor is a Text Node (Type 'I')
            if G.nodes[p].get('type') == 'I':
                text_content = G.nodes[p].get('text', 'unknown')
                antecedent_texts.append(text_content.replace("So conflict.","").replace(" (clue12)","").strip())
                text_to_conflict_map[text_content].append(ca_node)

        # Get Successors (The "Result" / Outputs)
        successors = list(G.successors(ca_node))
        for s in successors:
            if G.nodes[s].get('type') == 'I':
                text_content = G.nodes[s].get('text', 'unknown')
                consequent_texts.append(text_content.strip())

    return antecedent_texts, consequent_texts, text_to_conflict_map

trace_dir = 'D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output'

trace_files = list(os.listdir(trace_dir+"\\"+"Human_modif"))+list(os.listdir(trace_dir+"\\"+"LLM_modif"))

out_dir = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\graph_analytics"

pattern_dfs = []
var_patterns_dfs = []
inputs_dfs = []
outputs_dfs = []

def first_false_relation_depth(data, rel_graph):
    aif = data.get("AIF", data)
    metadata = aif.get("relation_nodes_metadata", [])
    false_meta = next((m for m in metadata if m.get("truth") is False), None)
    if false_meta is None:
        return None

    node_id = false_meta.get("nodeID")
    if node_id not in rel_graph:
        return None

    roots = [n for n, d in rel_graph.in_degree() if d == 0]
    if not roots:
        return None

    depths = []
    for root in roots:
        try:
            depth = nx.shortest_path_length(rel_graph, source=root, target=node_id)
            depths.append(depth)
        except nx.NetworkXNoPath:
            pass

    return min(depths) if depths else None

def compute_relation_metadata_metrics(data, rel_graph):
    aif = data.get("AIF", data)
    metadata = aif.get("relation_nodes_metadata", [])

    metrics = {
        "first_false_relation_depth": None,
        "false_relation_proportion": None,
        "ungrounded_relation_proportion": None,
    }

    if not metadata:
        return metrics

    total = len(metadata)
    metrics["false_relation_proportion"] = round(
        sum(1 for m in metadata if m.get("truth") is False) / total,
        6
    )
    metrics["ungrounded_relation_proportion"] = round(
        sum(1 for m in metadata if m.get("grounded") is False) / total,
        6
    )

    false_meta = next((m for m in metadata if m.get("truth") is False), None)
    if false_meta is None:
        return metrics

    node_id = false_meta.get("nodeID")
    if node_id not in rel_graph:
        return metrics

    roots = [n for n, d in rel_graph.in_degree() if d == 0]
    if not roots:
        return metrics

    depths = []
    for root in roots:
        try:
            depths.append(nx.shortest_path_length(rel_graph, source=root, target=node_id))
        except nx.NetworkXNoPath:
            pass

    if depths:
        metrics["first_false_relation_depth"] = min(depths)

    return metrics

def count_information_nodes(data):
    """
    Counts all Information/Text nodes (type 'I') in the graph.
    Returns the total count.
    """
    aif = data.get('AIF', data)
    i_node_count = len([n for n in aif['nodes'] if n.get('type') == 'I'])
    return i_node_count

def count_relation_nodes(data):
    """
    Counts all Information/Text nodes (type 'I') in the graph.
    Returns the total count.
    """
    aif = data.get('AIF', data)
    r_node_count = len([n for n in aif['nodes'] if n.get('type') in ['RA','MA','CA']])
    return r_node_count

def count_text_words(data):
    """
    Counts the total number of words across all Information/Text nodes (type 'I').
    Returns total word count and average words per node.
    """
    aif = data.get('AIF', data)
    
    i_nodes = [n for n in aif['nodes'] if n.get('type') == 'I']
    
    total_words = 0
    for node in i_nodes:
        text = node.get('text', '')
        # Split by whitespace and count non-empty strings
        word_count = len([word for word in text.split() if word.strip()])
        total_words += word_count
    
    avg_words_per_node = total_words / len(i_nodes) if i_nodes else 0
    
    return {
        'total_words': total_words,
        'num_i_nodes': len(i_nodes),
        'avg_words_per_node': round(avg_words_per_node, 2)
    }

def longest_path_nodes(G):
    memo = {}
    def dfs(u, visited):
        if u in memo:
            return memo[u]
        maxlen = 1
        for v in G.successors(u):
            if v not in visited:
                length = 1 + dfs(v, visited | {v})
                if length > maxlen:
                    maxlen = length
        memo[u] = maxlen
        return maxlen

    best = 0
    for n in G.nodes():
        best = max(best, dfs(n, {n}))
    return best


def compute_graph_metrics(G, node_lookup, data=None):
    n = G.number_of_nodes()
    m = G.number_of_edges()
    metrics = {}
    metrics["num_nodes"] = n
    metrics["num_edges"] = m

    if n == 0:
        metrics.update({
            "num_weak_components": 0,
            "largest_component_size": 0,
            "largest_component_pct": 0.0,
            "longest_path_nodes": 0,
            "longest_path_edges": 0,
            "depth_first_CA_edges": None,
            "density": 0.0,
            "first_false_relation_depth": None,
            "false_relation_proportion": None,
            "ungrounded_relation_proportion": None,
        })
        return metrics

    wcc = list(nx.weakly_connected_components(G))
    metrics["num_weak_components"] = len(wcc)
    largest = max(len(c) for c in wcc) if wcc else 0
    metrics["largest_component_size"] = largest
    metrics["largest_component_pct"] = round(largest / n * 100.0, 2)

    lp_nodes = longest_path_nodes(G)
    metrics["longest_path_nodes"] = lp_nodes
    metrics["longest_path_edges"] = max(0, lp_nodes - 1)

    metrics["density"] = round(nx.density(G), 6)

    if data is not None:
        metrics.update(compute_relation_metadata_metrics(data, G))

    return metrics

metrics_dfs = []
for trace_f in trace_files:
    if "R1" in trace_f:
        trace_file = trace_dir+"\\LLM_modif\\"+trace_f
    else:
        trace_file = trace_dir+"\\Human_modif\\"+trace_f

    with open(trace_file, 'r') as f:
        data = json.load(f)

    print(trace_f)

    col = trace_f.replace(".json", "")

    rel_G, node_lookup = build_relation_graph(data)
    patterns = mine_patterns(rel_G, node_lookup)

    patterns_df = pd.DataFrame.from_dict(patterns, orient="index", columns=[col]).reset_index()
    patterns_df = normalize_to_percentages(patterns_df, col, min_pct=1.0)
    out_file_patterns = out_dir + "\\" + trace_f.replace(".json", "_HL_relation_patterns.csv")
    patterns_df.to_csv(out_file_patterns, index=False)
    pattern_dfs.append(patterns_df)

    chain_counts = mine_variable_length_patterns(rel_G, node_lookup, min_len=3, max_len=5)

    print(f"Found {len(chain_counts)} unique patterns.\n")

    sorted_patterns = sorted(chain_counts.items(), key=lambda x: x[1], reverse=True)
    sorted_patterns_dict = dict(sorted_patterns)
    keys = []
    values = []
    for key, value in sorted_patterns_dict.items():
        if len(key) > 2:
            key_str = " -> ".join(key)
            keys.append(key_str)
            values.append(value)

    transformed_sorted_patterns = dict(zip(keys, values))
    sorted_patterns_df = pd.DataFrame.from_dict(transformed_sorted_patterns, orient="index", columns=[col]).reset_index()
    sorted_patterns_df = normalize_to_percentages(sorted_patterns_df, col, min_pct=1.0)
    out_file_sorted = out_dir + "\\" + trace_f.replace(".json", "_HL_variable_length_patterns.csv")
    sorted_patterns_df.to_csv(out_file_sorted, index=False)
    var_patterns_dfs.append(sorted_patterns_df)

    inputs, outputs, mapping = analyze_conflict_contexts(data)

    conflict_inputs_df = pd.DataFrame.from_dict(Counter(inputs), orient="index", columns=[col]).reset_index()
    conflict_inputs_df = normalize_to_percentages(conflict_inputs_df, col, min_pct=1.0)
    out_file_inputs = out_dir + "\\" + trace_f.replace(".json", "_conflict_inputs.csv")
    conflict_inputs_df.to_csv(out_file_inputs, index=False)
    inputs_dfs.append(conflict_inputs_df)

    conflict_outputs_df = pd.DataFrame.from_dict(Counter(outputs), orient="index", columns=[col]).reset_index()
    conflict_outputs_df = normalize_to_percentages(conflict_outputs_df, col, min_pct=1.0)
    out_file_outputs = out_dir + "\\" + trace_f.replace(".json", "_conflict_outputs.csv")
    conflict_outputs_df.to_csv(out_file_outputs, index=False)
    outputs_dfs.append(conflict_outputs_df)
    
    i_count = count_information_nodes(data)
    print(f"Total Information nodes: {i_count}")
    
    r_count = count_relation_nodes(data)
    print(f"Total Relation nodes: {r_count}")
    
    word_stats = count_text_words(data)
    print(f"Total words in text annotations: {word_stats['total_words']}")
    print(f"Average words per text node: {word_stats['avg_words_per_node']}")
    
    metrics = compute_graph_metrics(rel_G, node_lookup, data)
    metrics['trace'] = col
    metrics_df = pd.DataFrame([metrics])
    out_file_metrics = os.path.join(out_dir, f"{col}_graph_metrics.csv")
    metrics_df.to_csv(out_file_metrics, index=False)
    metrics_dfs.append(metrics_df)
    
    
if pattern_dfs:
    all_pattern_df = pattern_dfs[0]
    for i in range(1, len(pattern_dfs)):
        all_pattern_df = pd.merge(all_pattern_df, pattern_dfs[i], on="index", how="outer")
    all_pattern_df.fillna(0).to_csv(os.path.join(out_dir, "all_HL_patterns.csv"), index=False)

if var_patterns_dfs:
    all_var_pattern_df = var_patterns_dfs[0]
    for i in range(1, len(var_patterns_dfs)):
        all_var_pattern_df = pd.merge(all_var_pattern_df, var_patterns_dfs[i], on="index", how="outer")
    all_var_pattern_df.fillna(0).to_csv(os.path.join(out_dir, "all_HL_variable_length_patterns.csv"), index=False)

if inputs_dfs:
    all_conflict_inputs_df = inputs_dfs[0]
    for i in range(1, len(inputs_dfs)):
        all_conflict_inputs_df = pd.merge(all_conflict_inputs_df, inputs_dfs[i], on="index", how="outer")
    all_conflict_inputs_df.fillna(0).to_csv(os.path.join(out_dir, "all_conflict_inputs.csv"), index=False)

if outputs_dfs:
    all_conflict_outputs_df = outputs_dfs[0]
    for i in range(1, len(outputs_dfs)):
        all_conflict_outputs_df = pd.merge(all_conflict_outputs_df, outputs_dfs[i], on="index", how="outer")
    all_conflict_outputs_df.fillna(0).to_csv(os.path.join(out_dir, "all_conflict_outputs.csv"), index=False)
    
if metrics_dfs:
    all_metrics_df = pd.concat(metrics_dfs, ignore_index=True)
    all_metrics_df.to_csv(os.path.join(out_dir, "all_graph_metrics.csv"), index=False)
# for trace_f in trace_files:
    # if "R1" in trace_f:
        # trace_file = trace_dir+"\\LLM_modif\\"+trace_f
    # else:
        # trace_file = trace_dir+"\\Human_modif\\"+trace_f
# 
    # with open(trace_file, 'r') as f:
        # data = json.load(f)
        # 
    # print(trace_f)
# 
    # rel_G, node_lookup = build_relation_graph(data)
    # patterns = mine_patterns(rel_G, node_lookup)
# 
    # print("Most Frequent Relation Patterns:")
    # patterns_df = pd.DataFrame.from_dict(patterns, orient="index", columns=[trace_f.replace(".json","")]).reset_index()
    # out_file_patterns = out_dir + "\\" + trace_f.replace(".json", "_HL_relation_patterns.csv")
    # patterns_df.to_csv(out_file_patterns, index=False)
    # patterns_df = patterns_df[patterns_df[trace_f.replace(".json","")]]
    # pattern_dfs.append(patterns_df)
# 
    # for pattern, count in patterns.most_common(5):
        # print(f"{count}x: {pattern}")
        # 
    # Find chains of length 2, 3, and 4
    # chain_counts = mine_variable_length_patterns(rel_G, node_lookup, min_len=3, max_len=5)
# 
    # print(f"Found {len(chain_counts)} unique patterns.\n")
# 
    # Sort by frequency
    # sorted_patterns = sorted(chain_counts.items(), key=lambda x: x[1], reverse=True)
    # sorted_patterns_dict = dict(sorted_patterns)
    # keys = []
    # values = []
    # for key, value in sorted_patterns_dict.items():
        # if len(key) > 2:
            # key_str = " -> ".join(key)
            # keys.append(key_str)
            # values.append(value)
        # 
    # transformed_sorted_patterns = dict(zip(keys, values))
    # sorted_patterns_df = pd.DataFrame.from_dict(transformed_sorted_patterns, orient="index", columns=[trace_f.replace(".json","")]).reset_index()
    # out_file_sorted = out_dir + "\\" + trace_f.replace(".json", "_HL_variable_length_patterns.csv")
    # sorted_patterns_df.to_csv(out_file_sorted, index=False)
    # sorted_patterns_df = sorted_patterns_df[sorted_patterns_df[trace_f.replace(".json","")]>10]
    # var_patterns_dfs.append(sorted_patterns_df)    
# 
    # inputs, outputs, mapping = analyze_conflict_contexts(data)
    # conflict_inputs_df = pd.DataFrame.from_dict(Counter(inputs), orient="index", columns=[trace_f.replace(".json","")]).reset_index()
    # out_file_inputs = out_dir + "\\" + trace_f.replace(".json", "_conflict_inputs.csv")
    # conflict_inputs_df.to_csv(out_file_inputs, index=False)
    # inputs_dfs.append(conflict_inputs_df)
    # print("--- Top Claims Generating Conflict ---")
    # for text, count in Counter(inputs).most_common(5):
        # print(f"[{count}x] {text}")
    
    
    # conflict_outputs_df = pd.DataFrame.from_dict(Counter(outputs), orient="index", columns=[trace_f.replace(".json","")]).reset_index()
    # out_file_outputs = out_dir + "\\" + trace_f.replace(".json", "_conflict_outputs.csv")
    # patterns_df.to_csv(out_file_outputs, index=False)
    # outputs_dfs.append(conflict_outputs_df)   
    # print("\n--- Top Claims Resulting from Conflict ---")
    # for text, count in Counter(outputs).most_common(5):
        # print(f"[{count}x] {text}")
    # 
    #   
# all_pattern_df = pattern_dfs[0]
# for i in range(1, len(pattern_dfs)):
    # print(i)
    # all_pattern_df = pd.merge(all_pattern_df, pattern_dfs[i], on="index", how="outer")
# all_pattern_df.fillna(0).to_csv(out_dir+"//"+"all_HL_patterns.csv", index=False)
# 
# all_var_pattern_df = var_patterns_dfs[0]
# for i in range(1, len(var_patterns_dfs)):
    # print(i)
    # all_var_pattern_df = pd.merge(all_var_pattern_df, var_patterns_dfs[i], on="index", how="outer")
# all_var_pattern_df.fillna(0).to_csv(out_dir+"//"+"all_HL_variable_length_patterns.csv", index=False)
# 
# all_conflict_inputs_df = inputs_dfs[0]
# for i in range(1, len(inputs_dfs)):
    # print(i)
    # all_conflict_inputs_df = pd.merge(all_conflict_inputs_df, inputs_dfs[i], on="index", how="outer")
# all_conflict_inputs_df.fillna(0).to_csv(out_dir+"//"+"all_conflict_inputs.csv", index=False)
# 
# all_conflict_outputs_df = outputs_dfs[0]
# for i in range(1, len(outputs_dfs)):
    # print(i)
    # all_conflict_outputs_df = pd.merge(all_conflict_outputs_df, outputs_dfs[i], on="index", how="outer")
# all_conflict_outputs_df.fillna(0).to_csv(out_dir+"//"+"all_conflict_outputs.csv", index=False)