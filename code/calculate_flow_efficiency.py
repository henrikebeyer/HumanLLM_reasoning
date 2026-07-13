import json
import numpy as np
import networkx as nx
import os
from scipy import stats

def calculate_reasoning_flow_eta(aif_data, c_star_size):
    """
    Calculates the reasoning-flow efficiency (eta) from an AIF JSON graph.
    
    Args:
        aif_data (dict): The parsed JSON dictionary containing the AIF graph.
        c_star_size (int): The size of the minimal claim set (|C*|).
        
    Returns:
        float: The efficiency metric eta.
    """
    # Extract Information Nodes (Claims / V)
    nodes_data = aif_data.get("AIF", {}).get("nodes", [])
    edges_data = aif_data.get("AIF", {}).get("edges", [])
    
    # Keep only 'I' (Information) nodes as our transient states
    claims = {n["nodeID"]: n["text"] for n in nodes_data if n["type"] == "I"}
    v_size = len(claims)
    
    if v_size == 0 or c_star_size <= 0:
        raise ValueError("Graph must contain claims and C* must be greater than 0.")

    # Build the DAG (Bypassing relation nodes)
    # First, load all edges into a temporary graph
    temp_g = nx.DiGraph()
    for edge in edges_data:
        temp_g.add_edge(edge["fromID"], edge["toID"])
        
    # Now, build the mathematical DAG connecting only 'I' nodes
    dag = nx.DiGraph()
    dag.add_nodes_from(claims.keys())
    
    for i_node in claims.keys():
        if i_node in temp_g:
            # Look at immediate successors (usually RA or MA nodes)
            for inference_node in temp_g.successors(i_node):
                # Look at the targets of the inference node
                for target_node in temp_g.successors(inference_node):
                    if target_node in claims:
                        dag.add_edge(i_node, target_node)
                        
    if not nx.is_directed_acyclic_graph(dag):
        print(nx.find_cycle(dag))
    
    # Determine Initial Probability Distribution (pi)
    # We assume reasoning starts evenly at the source nodes (in-degree 0)
    in_degrees = dict(dag.in_degree())
    sources = [n for n, d in in_degrees.items() if d == 0]
    
    # Fallback in case of a completely connected loop (unlikely in valid logic DAGs)
    if not sources:
        raise ValueError("Make sure that the graph has at least one node without incoming edges.")

    node_list = list(dag.nodes())
    node_idx = {node: i for i, node in enumerate(node_list)}
    
    pi = np.zeros(v_size)
    for s in sources:
        pi[node_idx[s]] = 1.0 / len(sources)

    # Build Transition Matrix (Q)
    Q = np.zeros((v_size, v_size))
    for u in dag.nodes():
        out_edges = list(dag.successors(u))
        if out_edges:
            # Equal probability of transitioning to any immediate deductive conclusion
            prob = 1.0 / len(out_edges)
            for v in out_edges:
                Q[node_idx[u], node_idx[v]] = prob

    # Calculate Fundamental Matrix (N)
    # N = (I - Q)^-1
    identity = np.eye(v_size)
    N = np.linalg.inv(identity - Q)

    # Calculate Logical Mass (m)
    # m = pi * N
    m = np.dot(pi, N)

    # Calculate Structural Entropy (H_str)
    m_total = np.sum(m)
    m_norm = m / m_total
    
    # Clip values to prevent log2(0) errors on detached nodes
    if (np.sum(np.where(m_norm<1e-12,1,0)) > 0):
        print(m_norm)
        raise ValueError("An entry in m_norm is 0.")
    m_norm = np.clip(m_norm, 1e-12, 1.0)
    h_str = -np.sum(m_norm * np.log2(m_norm))
    

    # Calculate Efficiency (eta)
    log_v = np.log2(v_size)
    log_c = np.log2(c_star_size)

    # Handle edge case where the model hit the exact minimal theoretical limit
    if log_v == log_c:
        return 1.0 
        
    eta = (log_v - h_str) / (log_v - log_c)
    
    return eta
    
trace_dir = 'D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output'

trace_files = list(os.listdir(trace_dir+"\\"+"Human_modif"))+list(os.listdir(trace_dir+"\\"+"LLM_modif"))

out_dir = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\graph_analytics"

pattern_dfs = []
var_patterns_dfs = []
inputs_dfs = []
outputs_dfs = []

human_etas = []
llm_etas = []

for trace_f in trace_files:
    if "R1" in trace_f:
        trace_file = os.path.join(trace_dir, "LLM_modif", trace_f)
    else:
        trace_file = os.path.join(trace_dir, "Human_modif", trace_f)

    with open(trace_file, "r") as f:
        data = json.load(f)

    eta = calculate_reasoning_flow_eta(data, 25)
    if "R1" in trace_f:
        llm_etas.append(eta)
    else:
        human_etas.append(eta)
        
t_stat, p_value = stats.ttest_ind(human_etas, llm_etas, equal_var=False)
print("t-statistic:", t_stat)
print("p-value:", p_value)


u_stat, p_value = stats.mannwhitneyu(human_etas, llm_etas, alternative="two-sided")
print("Mann-Whitney U:", u_stat)
print("p-value:", p_value)
# with open(trace_dir+"//dummy.json","r") as f:
#     data = json.load(f)
    
#     print(calculate_reasoning_flow_eta(data, 3))