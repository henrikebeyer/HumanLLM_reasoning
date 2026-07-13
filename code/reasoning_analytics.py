import json
import os
import pandas as pd
import matplotlib.pyplot as plt

# print(node_df[~ node_df["type"].isin(["I"])].value_counts("text", normalize=True))

def error_type_count(df, trace_f):
# general error types count
    try:
        df["quartile"] = pd.qcut(df.index, 4, labels=["Q1", "Q2", "Q3", "Q4"])
        overall_counts = df.value_counts("error_type")
        quarterly_counts = pd.crosstab(df["error_type"], df["quartile"])
        

        print("Overall Error Frequency:")
        print(overall_counts)
        out_all = trace_f.replace("_modif", "_error_types_overall").replace(".json", ".csv")
        overall_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_all)

        print("\nError Frequency per Quartile:")
        print(quarterly_counts)
        out_quarter = trace_f.replace("_modif", "_error_types_quarter").replace(".json", ".csv")
        quarterly_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_quarter)

        # Plotting the quarterly trends
        quarterly_counts.plot(kind='bar', figsize=(10, 6))
        plt.title(f'Error Type Frequency by Trace Quarter {trace_f}')
        plt.xlabel('Error Type')
        plt.ylabel('Count')
        plt.legend(title='Quarter')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    except:
        print("no errors found in this reasoning trace")
    
        
def node_type_count(df, trace_f):
    df["quartile"] = pd.qcut(df.index, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    overall_counts = df.value_counts("type_relation")
    quarterly_counts = pd.crosstab(df["type_relation"], df["quartile"])
    
    print("Overall Node Type Frequency:")
    print(overall_counts)
    out_all = trace_f.replace("_modif", "_node_types_overall").replace(".json", ".csv")
    overall_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_all)

    print("\nNode Type Frequency per Quartile:")
    print(quarterly_counts)
    out_quarter = trace_f.replace("_modif", "_node_types_quarter").replace(".json", ".csv")
    quarterly_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_quarter)


    # Plotting the quarterly trends
    quarterly_counts.plot(kind='bar', figsize=(10, 6))
    plt.title(f'Node Type Frequency by Trace Quarter {trace_f}')
    plt.xlabel('Node Type')
    plt.ylabel('Count')
    plt.legend(title='Quarter')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    
def per_node_type_count(df, trace_f):
    df["quartile"] = pd.qcut(df.index, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    for node_type in ["MA", "RA"]:
        type_df = df[df["type_relation"]==node_type]
        overall_counts = type_df.value_counts("text")
        quarterly_counts = pd.crosstab(df["text"], df["quartile"])
        
        print(f"Overall Frequency of Subtypes in {node_type} nodes:")
        print(overall_counts)
        out_all = trace_f.replace("_modif", "_subtypes_overall").replace(".json", ".csv")
        overall_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_all)

        print(f"\nFrequency of Subtypes in {node_type} nodes Quartile:")
        print(quarterly_counts)
        out_quarter = trace_f.replace("_modif", "_subtypes_quarter").replace(".json", ".csv")
        quarterly_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_quarter)


        # Plotting the quarterly trends
        quarterly_counts.plot(kind='bar', figsize=(10, 6))
        plt.title(f'Subtype Frequency by Trace Quarter for {node_type} nodes {trace_f}')
        plt.xlabel('Subtype')
        plt.ylabel('Count')
        plt.legend(title='Quarter')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

def item_counts(df, trace_f):
    try:
        df["quartile"] = pd.qcut(df.rank(method="first").index, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    except:
        df["quartile"] = pd.qcut(df.rank(method="first").index, 4, labels=["Q1", "Q2", "Q3"], duplicates="drop")
    overall_counts = df.value_counts("items mentioned")
    quarterly_counts = pd.crosstab(df["items mentioned"], df["quartile"])
    
    print("Overall Item Frequency:")
    print(overall_counts)
    out_all = trace_f.replace("_modif", "_items_overall").replace(".json", ".csv")
    overall_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_all)

    print(f"\nItem Frequency per Quartile:")
    print(quarterly_counts)
    out_quarter = trace_f.replace("_modif", "_items_quarter").replace(".json", ".csv")
    quarterly_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_quarter)

    # Plotting the quarterly trends
    quarterly_counts.plot(kind='bar', figsize=(10, 6))
    plt.title(f'Item Frequency by Trace Quarter {trace_f}')
    plt.xlabel('Item')
    plt.ylabel('Count')
    plt.legend(title='Quarter')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
        
def clue_count(df, trace_f):
    try:
        df["quartile"] = pd.qcut(df.rank(method="first").index, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    except:
        df["quartile"] = pd.qcut(df.rank(method="first").index, 4, labels=["Q1", "Q2", "Q3"], duplicates="drop")
    overall_counts = df.value_counts("clues used")
    quarterly_counts = pd.crosstab(df["clues used"], df["quartile"])
    
    print("Overall Clue Usage Frequency:")
    print(overall_counts)
    out_all = trace_f.replace("_modif", "_clues_overall").replace(".json", ".csv")
    overall_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_all)

    print(f"\nClue Usage Frequency per Quartile:")
    print(quarterly_counts)
    out_quarter = trace_f.replace("_modif", "_clues_quarter").replace(".json", ".csv")
    quarterly_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_quarter)


    # Plotting the quarterly trends
    quarterly_counts.plot(kind='bar', figsize=(10, 6))
    plt.title(f'Clue Usage Frequency by Trace Quarter {trace_f}')
    plt.xlabel('Clue Usage')
    plt.ylabel('Count')
    plt.legend(title='Quarter')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    
def clues_per_relation(df, trace_f):
    try:
        df["quartile"] = pd.qcut(df.rank(method="first").index, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    except:
        df["quartile"] = pd.qcut(df.rank(method="first").index, 4, labels=["Q1", "Q2", "Q3"], duplicates="drop")
    for relation in df["text"].unique():
        relation_df = df[df["text"] == relation]
        overall_counts = relation_df.value_counts("clues used")
        quarterly_counts = pd.crosstab(relation_df["clues used"], relation_df["quartile"])
        
        print(f"Overall Clue Usage Frequency for {relation}:")
        print(overall_counts)
        out_all = trace_f.replace("_modif", f"_clues_{relation}_overall").replace(".json", ".csv")
        overall_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_all)

        print(f"\nClue Usage Frequency for {relation} per Quartile:")
        print(quarterly_counts)
        out_quarter = trace_f.replace("_modif", f"_clues_{relation}_quarter").replace(".json", ".csv")
        quarterly_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_quarter)

        # Plotting the quarterly trends
        try:
            quarterly_counts.plot(kind='bar', figsize=(10, 6))
            plt.title(f'Clue Usage Frequency for {relation} by Trace Quarter {trace_f}')
            plt.xlabel('Clue Usage')
            plt.ylabel('Count')
            plt.legend(title='Quarter')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        except:
            print("nothing to plot")
    
def dm_counts(df, trace_f):
    try:
        df["quartile"] = pd.qcut(df.rank(method="first").index, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    except:
        df["quartile"] = pd.qcut(df.rank(method="first").index, 4, labels=["Q1", "Q2", "Q3"], duplicates="drop")
    overall_counts = df.value_counts("discourse_markers")
    quarterly_counts = pd.crosstab(df["discourse_markers"], df["quartile"])
    
    print("Overall discourse marker Frequency:")
    print(overall_counts)
    out_all = trace_f.replace("_modif", "_dm_overall").replace(".json", ".csv")
    overall_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_all)

    print(f"\nDiscourse Marker per Quartile:")
    print(quarterly_counts)
    out_quarter = trace_f.replace("_modif", "_dm_quarter").replace(".json", ".csv")
    quarterly_counts.to_csv("D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\analytics_output\\"+out_quarter)
    
    # #Visualisation
    # # Plotting the quarterly trends
    # quarterly_counts.plot(kind='bar', figsize=(10, 6))
    # plt.title('Discourse Marker Frequency by Trace Quarter')
    # plt.xlabel('Discourse marker')
    # plt.ylabel('Count')
    # plt.legend(title='Quarter')
    # plt.xticks(rotation=45)
    # plt.tight_layout()
    # plt.show()

trace_dir = 'D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output'

trace_files = list(os.listdir(trace_dir+"\\"+"Human_modif"))+list(os.listdir(trace_dir+"\\"+"LLM_modif"))
for trace_f in trace_files:
    if "R1" in trace_f:
        trace_file = trace_dir+"\\LLM_modif\\"+trace_f
    else:
        trace_file = trace_dir+"\\Human_modif\\"+trace_f
        
    print(trace_f)

    with open(trace_file, "r") as fin:
        ova_content = json.load(fin)
        
    node_df = pd.DataFrame.from_dict(ova_content["AIF"]["nodes"])
    text_metadata = pd.DataFrame.from_dict(ova_content["AIF"]["text_nodes_metadata"])
    relation_metadata = pd.DataFrame.from_dict(ova_content["AIF"]["relation_nodes_metadata"])

    relation_nodes = node_df[node_df["type"].isin(["RA", "MA", "CA"])]
    relation_nodes_with_metadata = pd.merge(left= relation_nodes, right=relation_metadata, on="nodeID", how="left", suffixes=["_relation", "_metadata"])
    relation_nodes_with_metadata = relation_nodes_with_metadata.explode("error_type")
    relation_nodes_with_metadata["error_type"] = [None if str(error) in ["nan", ""] else str(error).strip() for error in relation_nodes_with_metadata["error_type"]]
    relation_nodes_with_metadata = relation_nodes_with_metadata.explode("clues used")
    relation_nodes_with_metadata["clues used"] = [None if str(clue) in ["nan", "", "big paraphrase", "big rephrase"] else int(clue) for clue in relation_nodes_with_metadata["clues used"]]


    text_nodes_with_metadata = pd.merge(left=node_df[node_df["type"]=="I"], right=text_metadata, on="nodeID", how="left", suffixes=["_text", "_metadata"])
    text_nodes_with_metadata = text_nodes_with_metadata.explode("items mentioned")
    text_nodes_with_metadata = text_nodes_with_metadata.explode("discourse_markers")


    error_type_count(relation_nodes_with_metadata, trace_f)
    node_type_count(relation_nodes_with_metadata, trace_f)
    per_node_type_count(relation_nodes_with_metadata, trace_f)
    item_counts(text_nodes_with_metadata, trace_f)
    clue_count(relation_nodes_with_metadata, trace_f)
    dm_counts(text_nodes_with_metadata, trace_f)

    clues_per_relation(relation_nodes_with_metadata, trace_f)