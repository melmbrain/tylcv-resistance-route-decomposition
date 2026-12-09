import json
import io
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np
from Bio import SeqIO, pairwise2
from Bio.Seq import Seq

PROJECT_ROOT = Path(r"01_RdRp_TYLCV_Project_Korea")
RESULTS_DIR = PROJECT_ROOT / "results" / "biological_reinterpretation_2026"
REF_GENBANK_PATH = PROJECT_ROOT / "data" / "TYLCV" / "NC_004005.1.txt"
FASTA_211 = PROJECT_ROOT / "results" / "kg_211_update_2026-06-02" / "kg_211_update_accessions.fasta"
MANIFEST_211 = PROJECT_ROOT / "results" / "kg_211_update_2026-06-02" / "kg_211_update_publication_harmonized_manifest.tsv"

def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def load_reference_record():
    record = SeqIO.read(io.StringIO(REF_GENBANK_PATH.read_text(encoding="utf-8")), "genbank")
    ref_seq = str(record.seq).upper()
    cds_features = {}
    for feat in record.features:
        if feat.type == "CDS" and "gene" in feat.qualifiers:
            cds_features[feat.qualifiers["gene"][0]] = feat
    return ref_seq, cds_features

def count_syn_nonsyn(ref_seq: str, query_seq: str):
    if len(ref_seq) != len(query_seq) or len(ref_seq) % 3 != 0:
        return 0, 0
    syn, nonsyn = 0, 0
    for i in range(0, len(ref_seq), 3):
        r_codon = ref_seq[i:i+3]
        q_codon = query_seq[i:i+3]
        if r_codon != q_codon:
            if "-" in r_codon or "-" in q_codon or "N" in r_codon or "N" in q_codon:
                continue
            r_aa = str(Seq(r_codon).translate())
            q_aa = str(Seq(q_codon).translate())
            if r_aa == q_aa:
                syn += 1
            else:
                nonsyn += 1
    return syn, nonsyn

def extract_orf_nt(query_seq: str, ref_seq: str, feature):
    aln = pairwise2.align.globalms(ref_seq, query_seq, 2, -1, -8, -0.5, one_alignment_only=True)[0]
    ref_a, q_a = aln.seqA, aln.seqB
    
    mapping = {}
    r_pos = 0
    q_pos = 0
    for a, b in zip(ref_a, q_a):
        if a != "-": r_pos += 1
        if b != "-": q_pos += 1
        if a != "-" and b != "-": mapping[r_pos] = q_pos

    start_ref = int(feature.location.start) + 1
    end_ref = int(feature.location.end)
    
    start_q = start_ref
    while start_q > 0 and start_q not in mapping: start_q -= 1
    start_q = mapping.get(start_q, 1)
    
    end_q = end_ref
    while end_q > 0 and end_q not in mapping: end_q -= 1
    end_q = mapping.get(end_q, len(query_seq))
    
    subseq = query_seq[start_q - 1:end_q]
    if feature.strand == -1:
        subseq = str(Seq(subseq).reverse_complement())
    if len(subseq) % 3 != 0:
        subseq = subseq[:-(len(subseq) % 3)]
    return subseq

def extract_orf_nt_ref(ref_seq: str, feature):
    subseq = str(feature.extract(Seq(ref_seq)))
    if len(subseq) % 3 != 0:
        subseq = subseq[:-(len(subseq) % 3)]
    return subseq

def calc_dnds_proxy(syn, nonsyn):
    if syn == 0:
        return nonsyn  # infinite proxy
    return nonsyn / syn

def main():
    ensure_dirs()
    ref_seq, cds_features = load_reference_record()
    
    # Load metadata
    manifest = pd.read_csv(MANIFEST_211, sep="\t")
    
    # Pre-extract reference ORFs
    r_orfs = {gene: extract_orf_nt_ref(ref_seq, feat) for gene, feat in cds_features.items()}
    
    records = list(SeqIO.parse(FASTA_211, "fasta"))
    
    results = []
    
    print(f"Analyzing {len(records)} sequences...")
    for idx, rec in enumerate(records):
        if idx % 20 == 0:
            print(f"Processed {idx}/{len(records)}")
            
        accession = rec.id.split("__")[0]
        # Some fasta headers might just be the accession
        if "_" in accession and len(accession.split("_")) > 1:
             # Try to match the exact accession or id in manifest
             acc_matches = manifest[manifest['Genbank accession'].str.contains(accession) | manifest['accession'].str.contains(accession)]
             if acc_matches.empty:
                 acc_matches = manifest[manifest['accession'] == rec.id]
        else:
             acc_matches = manifest[manifest['Genbank accession'] == accession]
             if acc_matches.empty:
                 acc_matches = manifest[manifest['accession'] == accession]
                 
        if acc_matches.empty:
            # Fallback search
            acc_matches = manifest[manifest['accession'].apply(lambda x: x in rec.id)]
            
        if not acc_matches.empty:
            meta = acc_matches.iloc[0]
            year = meta['Year']
            region = meta['Origin of location']
            strain = meta['strain_publication']
        else:
            year = "Unknown"
            region = "Unknown"
            strain = "Unknown"
            
        q_seq = str(rec.seq).upper()
        
        row_data = {
            "Accession": accession,
            "ID": rec.id,
            "Year": year,
            "Region": region,
            "Strain": strain,
        }
        
        # Calculate C4 and Rep dN/dS
        for gene in ["c4", "rep"]:
            if gene in cds_features:
                q_orf = extract_orf_nt(q_seq, ref_seq, cds_features[gene])
                r_orf = r_orfs[gene]
                aln = pairwise2.align.globalms(r_orf, q_orf, 2, -1, -8, -0.5, one_alignment_only=True)[0]
                r_aln, q_aln = aln.seqA, aln.seqB
                
                clean_r, clean_q = [], []
                for a, b in zip(r_aln, q_aln):
                    if a != "-" and b != "-":
                        clean_r.append(a)
                        clean_q.append(b)
                clean_r = "".join(clean_r)
                clean_q = "".join(clean_q)
                
                if len(clean_r) % 3 != 0:
                    clean_r = clean_r[:-(len(clean_r)%3)]
                    clean_q = clean_q[:-(len(clean_q)%3)]
                    
                syn, nonsyn = count_syn_nonsyn(clean_r, clean_q)
                row_data[f"{gene}_Syn"] = syn
                row_data[f"{gene}_Nonsyn"] = nonsyn
                row_data[f"{gene}_dNdS"] = calc_dnds_proxy(syn, nonsyn)
                
        results.append(row_data)

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / "211_mutation_metadata_merged.tsv", sep="\t", index=False)
    
    # Generate summary report
    report_lines = [
        "# Spatio-Temporal and Biological Analysis of the 211-Isolate TYLCV Cohort",
        "",
        "This report integrates spatio-temporal metadata (Year, Region) with deep biological metrics (dN/dS selection pressure) across all 211 isolates.",
        "",
        "## 1. Temporal Dynamics of Positive Selection (dN/dS)",
        "Tracking the average dN/dS ratio of the C4 protein over time.",
        ""
    ]
    
    # Temporal summary
    df_known_year = df[df['Year'] != 'Unknown'].copy()
    if not df_known_year.empty:
        df_known_year['Year'] = pd.to_numeric(df_known_year['Year'], errors='coerce')
        yearly = df_known_year.groupby('Year').agg(
            Count=('Accession', 'count'),
            Avg_C4_dNdS=('c4_dNdS', 'mean'),
            Avg_Rep_dNdS=('rep_dNdS', 'mean')
        ).reset_index().sort_values('Year')
        
        report_lines.append("| Year | Sample Count | Avg C4 dN/dS | Avg Rep dN/dS |")
        report_lines.append("|---|---|---|---|")
        for _, row in yearly.iterrows():
            report_lines.append(f"| {int(row['Year']) if pd.notnull(row['Year']) else 'NaN'} | {row['Count']} | {row['Avg_C4_dNdS']:.2f} | {row['Avg_Rep_dNdS']:.2f} |")
    
    report_lines.extend(["", "## 2. Spatial Distribution of Intense Selection", "Looking at regional hotspots for high C4 dN/dS ratios.", ""])
    
    df_known_reg = df[df['Region'] != 'Unknown'].copy()
    if not df_known_reg.empty:
        regional = df_known_reg.groupby('Region').agg(
            Count=('Accession', 'count'),
            Avg_C4_dNdS=('c4_dNdS', 'mean'),
            Max_C4_dNdS=('c4_dNdS', 'max')
        ).reset_index().sort_values('Avg_C4_dNdS', ascending=False)
        
        report_lines.append("| Region | Sample Count | Avg C4 dN/dS | Max C4 dN/dS |")
        report_lines.append("|---|---|---|---|")
        for _, row in regional.iterrows():
            report_lines.append(f"| {row['Region']} | {row['Count']} | {row['Avg_C4_dNdS']:.2f} | {row['Max_C4_dNdS']:.2f} |")
            
    report_lines.extend(["", "## 3. High Selection Strain Breakdown (dNdS > 10)", "Identifying the strains driving the extreme selection signals.", ""])
    
    high_sel = df[df['c4_dNdS'] > 10].sort_values('c4_dNdS', ascending=False)
    if not high_sel.empty:
        strain_sel = high_sel.groupby('Strain').agg(Count=('Accession', 'count')).reset_index()
        for _, row in strain_sel.iterrows():
            report_lines.append(f"- **{row['Strain']}**: {row['Count']} isolates with extreme C4 selection.")
    else:
        report_lines.append("- No isolates found with dN/dS > 10.")
        
    (RESULTS_DIR / "211_spatiotemporal_evolution_summary.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Analysis complete. Results written to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
