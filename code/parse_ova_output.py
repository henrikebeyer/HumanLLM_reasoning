import json
import pandas as pd
import os
import re

def transform_ova(ova_file, item_file, dm_file):
    if item_file != "":
        with open(item_file, "r") as fin:
            items = fin.read().split("\n")
    else:
        items = ["Position Deduction", "Contradiction", "Resteated Deduction"]

    if dm_file != "":
        discourse_markers = pd.read_csv(dm_file,sep=";")["Phrase"]


    if "R1" in ova_file:
        solver = "LLM"
    else:
        solver = "human"
    with open(ova_file, "r") as fin:
        ova_content = json.load(fin)


    nodes_df = pd.DataFrame.from_dict(ova_content["AIF"]["nodes"])
    descriptors_df = pd.DataFrame.from_dict(ova_content["AIF"]["descriptorfulfillments"])
    edges_df = pd.DataFrame.from_dict(ova_content["AIF"]["edges"])

    meta_data_relations = []
    meta_data_texts = []
    # print(edges_df)

    nodeIDs = nodes_df["nodeID"]

    type_dict = {'Analogy':'Preliminary Position Deduction',
                'Arbitrary Verbal Classification':'Final Position Deduction',
                'Causal Slippery Slope':'Relation Deduction',
                'Cause To Effect':'Hypothesis',
                'Calling Out':'Contradiction',
                'Paráfrasis':'Restated Deduction',
                'Reframe':'Restated Hypothesis',
                'Refraza':'Restated Rule'}

    # generate the needed metadata for each node Type
    for index, row in nodes_df.iterrows():
        nodeID = row["nodeID"]
        
        # Handle relation nodes first because their info depends on I nodes and I nodes will be cleaned
        if row["type"] in ["RA", "CA", "MA"]:
            # mask for the relation node metadata
            node_metadata = {"nodeID":nodeID,
                        "Solver":solver,
                        "clues used": [],
                        "truth": True,
                        "grounded":True,
                        "type":"",
                        "error_type":[]}
            
            # identify the from node because we store info on clues and errors there
            # identify if there is info on clues or errors stored in the from node
            fromIDs = list(edges_df[edges_df['toID']==nodeID]['fromID'])
            for fromID in fromIDs:
                from_node_text = list(nodes_df[nodes_df["nodeID"]==fromID]["text"])[0].split('$')
                #print(from_node_text)
                if len(from_node_text) ==2:
                    print(fromID)
                if len(from_node_text) > 1:
                    # print(from_node_text)
                    clues = from_node_text[1].split(",")
                    # print(from_node_text[2].split(","))
                    error_type = from_node_text[2].split(",")
                    for clue in clues:
                        if clue !='':
                            node_metadata["clues used"].append(clue)
                    for error_t in error_type:
                        if error_t not in ['','\n']:
                            node_metadata["error_type"].append(error_t.strip())
            node_metadata["clues used"] = list(set(node_metadata["clues used"]))
            node_metadata["error_type"] = list(set(node_metadata["error_type"]))

            # update the type of connection made
            annot_scheme = row["text"]
            node_metadata["type"] = type_dict[annot_scheme]
            row["text"] = type_dict[annot_scheme]
            
            # update groundedness and truth if needed
            try:
                if nodeID in list(descriptors_df["nodeID"]):
                    for descriptorID in list(descriptors_df[descriptors_df["nodeID"] == nodeID]["descriptorID"]):
                        #print(descriptorID)
                        if descriptorID in ['1', '23', '12', '17', '142']:
                            node_metadata["truth"] = False
                        elif descriptorID in ['2', '168', '13', '18', '141']:
                            node_metadata["grounded"] = False
                if node_metadata["truth"] == True:
                    node_metadata["error_type"] = []
            except:
                pass                
            meta_data_relations.append(node_metadata)
            
    
        # I nodes will receive information on mentioned items and discourse markers
        # we also need to extract info on clues and error types from these nodes
        else:
            node_metadata = {
                "nodeID":nodeID,
                        "Solver":solver,
                        "metadiscourse":False,
                        "items mentioned": [],
                        "discourse_markers": []
                        }
            # print(nodeID)
            # print(str(nodeID) in list(edges_df["fromID"]))
            # print(edges_df["fromID"])
            if nodeID not in list(edges_df["fromID"]) and nodeID not in list(edges_df["toID"]):
                node_metadata["metadiscourse"] = True
            items_in = []
            dms = []
            for item in items:
                if re.search(r'\b'+item.lower(), row["text"].lower()):
                    items_in.append(item)
            for dm in discourse_markers:
                if re.search(r'\b'+dm+r'\b', row["text"].lower()):
                    dms.append(dm)
            # print(items)
            # if items_in == []:
            #     print(row["text"].lower())
                
            node_metadata["items mentioned"] = items_in
            node_metadata["discourse_markers"] = dms
            
            #row["text"] = row["text"].split("$")[0]
            
            meta_data_texts.append(node_metadata)
            
    nodes_df["text"] = [text.split("$")[0] for text in nodes_df["text"]]
                    
    relation_meta = pd.DataFrame.from_dict(meta_data_relations)
    text_meta = pd.DataFrame.from_dict(meta_data_texts)

    ova_content["AIF"]["nodes"] = nodes_df.to_dict("records")
    ova_content["AIF"]["relation_nodes_metadata"] = relation_meta.to_dict("records")
    ova_content["AIF"]["text_nodes_metadata"] = text_meta.to_dict("records")

    out_file = ova_file.replace("_final", "_modif")
    print(out_file)

    with open(out_file, "w") as f:
        json.dump(ova_content, f)

human_dir = 'D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output\\Human_final'
llm_dir = 'D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\OVA_output\\LLM_final'
item_dir = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\puzzle_items"
dm_file = 'D:\\OneDrive - University of Dundee\\PhD\\ARG-NLI_project\\feature_analysis\\reference_lists\\lexical_markers_uncleaned.csv'

# traverse human files
item_files = list(os.listdir(item_dir))
# print(item_files)

for filename in os.listdir(human_dir):
    if not "(" in filename and not "old" in filename:
        ova_file = human_dir+"\\"+filename
        #for item_file in item_files:
        splt = "_".join(filename.split("_")[1:-1])
        for file in item_files:
            if splt in file:
                item_file = item_dir+"\\"+file
                
        print(filename)
        transform_ova(ova_file, item_file, dm_file)

for filename in os.listdir(llm_dir):
    if not "(" in filename and not "old" in filename:
        ova_file = llm_dir+"\\"+filename
        #for item_file in item_files:
        splt = "_".join(filename.split("_")[1:-1])
        for file in item_files:
            if splt in file:
                item_file = item_dir+"\\"+file
                
        print(filename)
        # print(item_file)
        transform_ova(ova_file, item_file, dm_file)