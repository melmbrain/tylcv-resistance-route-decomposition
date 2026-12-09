import json
import shutil
from pathlib import Path
import pandas as pd
from Bio import SeqIO
import sys

sys.path.append(r"scripts")
sys.path.append(r"scripts\legacy_archive")

from predict_route_specific_escape_from_fasta import build_query_rows, load_selected_feature_columns, parse_query_records
import train_escape_subtype_models as mech

PROJECT = Path(r"01_RdRp_TYLCV_Project_Korea")
MECH_DIR = PROJECT / "results" / "kg_mechanism_model_v2"
UPDATE_DIR = PROJECT / "results" / "kg_211_update_2026-06-02"

old_mech_tsv = MECH_DIR / "mechanism_dataset.tsv"
old_mech_json = MECH_DIR / "feature_metadata.json"

# Load existing metadata
metadata = json.loads(old_mech_json.read_text(encoding="utf-8"))
selected_features = load_selected_feature_columns()

# Load 18 not-exact accessions using parse_query_records
not_exact_fasta = UPDATE_DIR / "kg_211_update_not_exact_current_panel.fasta"
query_records = parse_query_records(not_exact_fasta, "unknown")

# Build features for 18 new
new_df, _, _ = build_query_rows(query_records, metadata, selected_features)
new_df["record_id"] = new_df["record_id"].apply(lambda x: x.split("__")[-1])
new_df["group"] = ""
new_df["label_escape"] = 0
new_df["label_symptomatic"] = 0

# Fix group and labels using the harmonized manifest
manifest = pd.read_csv(UPDATE_DIR / "kg_211_update_publication_harmonized_manifest.tsv", sep="\t")
manifest_lookup = manifest.set_index("accession").to_dict("index")

for idx, row in new_df.iterrows():
    acc = row["record_id"]
    if acc in manifest_lookup:
        new_df.at[idx, "group"] = manifest_lookup[acc]["strain_publication"]
        new_df.at[idx, "label_escape"] = 1 if manifest_lookup[acc]["predicted_label"] == "Severe" else 0
        new_df.at[idx, "label_symptomatic"] = 1 if manifest_lookup[acc]["predicted_label"] == "Severe" else 0

# Load old dataset
old_df = pd.read_csv(old_mech_tsv, sep="\t")

# Update groups in old_df based on the new manifest
exact_manifest = manifest[manifest["match_state"] == "exact_sequence_match_current_panel"]
record_to_new_group = {row.matched_current_record_id: row.strain_publication for row in exact_manifest.itertuples()}

for idx, row in old_df.iterrows():
    rec_id = row["record_id"]
    if rec_id in record_to_new_group:
        old_df.at[idx, "group"] = record_to_new_group[rec_id]
        
# Remove dropped sequences
valid_old_ids = set(exact_manifest["matched_current_record_id"].tolist())
old_df = old_df[old_df["record_id"].isin(valid_old_ids)].copy()

# Concatenate
combined_df = pd.concat([old_df, new_df], ignore_index=True)
combined_df = combined_df.fillna(0.0)

# Update metadata
metadata["n_rows"] = len(combined_df)
metadata["group_counts"] = combined_df.groupby("group").size().to_dict()

# Save
combined_df.to_csv(old_mech_tsv, sep="\t", index=False)
old_mech_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

print(f"Dataset successfully rebuilt. Total rows: {len(combined_df)}")
