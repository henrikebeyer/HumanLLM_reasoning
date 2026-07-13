import pandas as pd
import os
from collections import Counter

dm_file = 'D:\\OneDrive - University of Dundee\\PhD\\ARG-NLI_project\\feature_analysis\\reference_lists\\lexical_markers_uncleaned.csv'
item_dir = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\puzzle_items"

# parse LLM traces
LLM_dir = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\Check_automatic_parse\\LLM"
LLM_files = os.listdir(LLM_dir)
print(LLM_files)

LLM_traces = []
for LLM_file in LLM_files:
    LLM_df = pd.read_csv(LLM_dir+"\\"+LLM_file)
    LLM_traces.append(LLM_df)
    
human_dir = "D:\\OneDrive - University of Dundee\\PhD\\HumanLLM_reasoning\\Check_automatic_parse\\human"
human_files = os.listdir(human_dir)

# List to collect rows for the final unified CSV
csv_rows = []

def get_matched_items(quarter_words, valid_items):
    """
    Scans the words in a quarter and matches them against valid_items.
    Allows partial matching for items with > 2 characters.
    """
    matched_items = []
    
    for word in quarter_words:
        for item in valid_items:
            # Rule 1: For short items (<= 2 chars like 'go'), require an exact match
            if len(item) <= 2:
                if item == word:
                    matched_items.append(item)
            # Rule 2: For longer items, allow partial substring matching
            else:
                if item in word:
                    matched_items.append(item)
                    
    return matched_items


# ==============================================================================
# 1. PROCESS LLM TRACES
# ==============================================================================
print("Processing LLM traces...")

llm_item_vocab = {}
all_llm_setups = set()
for LLM_file in LLM_files:
    df = pd.read_csv(os.path.join(LLM_dir, LLM_file))
    all_llm_setups.update(df["setup"].unique())

for setup in all_llm_setups:
    item_file = os.path.join(item_dir, setup)
    if os.path.exists(item_file):
        with open(item_file, "r") as f:
            llm_item_vocab[setup] = set(f.read().lower().splitlines())

for LLM_file in LLM_files:
    LLM_df = pd.read_csv(os.path.join(LLM_dir, LLM_file))

    print(LLM_file)

    for idx, row in LLM_df.iterrows():
        setup = row["setup"]
        reasoning = row["output"]

        if setup not in llm_item_vocab or pd.isna(reasoning):
            continue

        valid_items = llm_item_vocab[setup]
        words = str(reasoning).lower().split()
        total_words = len(words)

        print(LLM_file, total_words)
        if total_words == 0:
            continue

        q_size = total_words / 4
        quarters = [
            words[0 : int(q_size)],
            words[int(q_size) : int(2 * q_size)],
            words[int(2 * q_size) : int(3 * q_size)],
            words[int(3 * q_size) :],
        ]

        for q_idx, q_words in enumerate(quarters):
            # Using the new partial matching function
            matched_items = get_matched_items(q_words, valid_items)
            counts = Counter(matched_items)
            total_items_in_quarter = sum(counts.values())

            if total_items_in_quarter > 0:
                for item, count in counts.items():
                    csv_rows.append({
                        "trace_type": "LLM",
                        "source_file": LLM_file,
                        "trace_identifier": f"row_{idx}",
                        "setup_or_puzzle": setup,
                        "quarter": q_idx + 1,
                        "item": item,
                        "normalized_frequency": count / total_items_in_quarter
                    })


# ==============================================================================
# 2. PROCESS HUMAN TRACES
# ==============================================================================
print("Processing Human traces...")

for human_file in human_files:
    file_parts = human_file.split("_")
    puzzle_file = f"Human_{file_parts[1]}_{file_parts[2].split('.')[0]}"
    puzzle_path = os.path.join(item_dir, puzzle_file)
    human_path = os.path.join(human_dir, human_file)
    
    if not (os.path.exists(puzzle_path) and os.path.exists(human_path)):
        continue

    with open(puzzle_path, "r") as f:
        valid_items = set(f.read().lower().splitlines())

    with open(human_path, "r") as f:
        reasoning = f.read()

    words = reasoning.lower().split()
    total_words = len(words)
    
    print(human_file, total_words)

    if total_words == 0:
        continue

    q_size = total_words / 4
    quarters = [
        words[0 : int(q_size)],
        words[int(q_size) : int(2 * q_size)],
        words[int(2 * q_size) : int(3 * q_size)],
        words[int(3 * q_size) :],
    ]

    for q_idx, q_words in enumerate(quarters):
        # Using the new partial matching function
        matched_items = get_matched_items(q_words, valid_items)
        counts = Counter(matched_items)
        total_items_in_quarter = sum(counts.values())

        if total_items_in_quarter > 0:
            for item, count in counts.items():
                csv_rows.append({
                    "trace_type": "Human",
                    "source_file": human_file,
                    "trace_identifier": human_file,
                    "setup_or_puzzle": puzzle_file,
                    "quarter": q_idx + 1,
                    "item": item,
                    "normalized_frequency": count / total_items_in_quarter
                })


# ==============================================================================
# 3. EXPORT UNIFIED DATAFRAME TO CSV
# ==============================================================================
output_df = pd.DataFrame(csv_rows)
output_df.to_csv("combined_trace_item_frequencies.csv", index=False)

print("All traces successfully processed and saved to 'combined_trace_item_frequencies.csv'")

# 1. Read the discourse markers file as specified
discourse_markers_series = pd.read_csv(dm_file, sep=";")["Phrase"]
# Clean up any empty rows and convert to a lowercase list for matching
discourse_markers = discourse_markers_series.dropna().astype(str).str.lower().tolist()

# List to collect rows for the discourse marker CSV
dm_rows = []


# ==============================================================================
# 1. PROCESS LLM TRACES FOR DISCOURSE MARKERS
# ==============================================================================
print("Counting discourse markers in LLM traces...")

for LLM_file in LLM_files:
    LLM_df = pd.read_csv(os.path.join(LLM_dir, LLM_file))

    for idx, row in LLM_df.iterrows():
        setup = row["setup"]
        reasoning = str(row["output"]).lower()

        # Initialize the base row data
        row_data = {
            "trace_type": "LLM",
            "source_file": LLM_file,
            "trace_identifier": f"row_{idx}",
            "setup_or_puzzle": setup,
        }

        # Count occurrences of each discourse marker phrase
        total_count = 0
        for marker in discourse_markers:
            # .count() works perfectly for multi-word phrases (e.g., "on the other hand")
            cnt = reasoning.count(marker)
            row_data[marker] = cnt
            total_count += cnt

        # Add the overall sum for this trace
        row_data["total_discourse_markers"] = total_count
        dm_rows.append(row_data)


# ==============================================================================
# 2. PROCESS HUMAN TRACES FOR DISCOURSE MARKERS
# ==============================================================================
print("Counting discourse markers in Human traces...")

for human_file in human_files:
    file_parts = human_file.split("_")
    puzzle_file = f"Human_{file_parts[1]}_{file_parts[2].split('.')[0]}"
    human_path = os.path.join(human_dir, human_file)
    
    if not os.path.exists(human_path):
        continue

    with open(human_path, "r") as f:
        reasoning = f.read().lower()

    # Initialize the base row data
    row_data = {
        "trace_type": "Human",
        "source_file": human_file,
        "trace_identifier": human_file,
        "setup_or_puzzle": puzzle_file,
    }

    # Count occurrences of each discourse marker phrase
    total_count = 0
    for marker in discourse_markers:
        cnt = reasoning.count(marker)
        row_data[marker] = cnt
        total_count += cnt

    # Add the overall sum for this trace
    row_data["total_discourse_markers"] = total_count
    dm_rows.append(row_data)


# ==============================================================================
# 3. EXPORT DISCOURSE MARKER DATAFRAME TO CSV
# ==============================================================================
dm_df = pd.DataFrame(dm_rows)

# Reorder columns neatly so the metadata and totals appear first
metadata_cols = ["trace_type", "source_file", "trace_identifier", "setup_or_puzzle", "total_discourse_markers"]
marker_cols = [col for col in dm_df.columns if col not in metadata_cols]

dm_df = dm_df[metadata_cols + marker_cols]
dm_df.to_csv("trace_discourse_markers.csv", index=False)

print("Discourse marker analysis successfully saved to 'trace_discourse_markers.csv'")