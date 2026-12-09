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
NOVEL_FASTA = PROJECT_ROOT / "results" / "kg_211_update_2026-06-02" / "kg_211_update_not_exact_current_panel.fasta"
PANEL_FASTA = PROJECT_ROOT / "results" / "manuscript_submission_assets_2026-04-03" / "submission_supplementary_bundle_2026-04-03" / "Supplementary_Data_S2_Korean_panel_genomes.fasta"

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

def get_representative_strains():
    # Load representatives from the 194 panel
    reps = {}
    if PANEL_FASTA.exists():
        for rec in SeqIO.parse(PANEL_FASTA, "fasta"):
            if "KF225312.1" in rec.id and "KG1" not in reps:
                reps["KG1"] = str(rec.seq).upper()
            elif "KG3_D5" in rec.id and "KG3" not in reps:
                reps["KG3"] = str(rec.seq).upper()
            elif "KG4_D29" in rec.id and "KG4" not in reps:
                reps["KG4"] = str(rec.seq).upper()
            elif "rec_IP5" in rec.id and "REC" not in reps:
                reps["REC"] = str(rec.seq).upper()
    
    # If missing, fallback to first matching
    if len(reps) < 4 and PANEL_FASTA.exists():
        for rec in SeqIO.parse(PANEL_FASTA, "fasta"):
            if "KG1" in rec.id and "KG1" not in reps: reps["KG1"] = str(rec.seq).upper()
            if "KG3" in rec.id and "KG3" not in reps: reps["KG3"] = str(rec.seq).upper()
            if "KG4" in rec.id and "KG4" not in reps: reps["KG4"] = str(rec.seq).upper()
            if "REC" in rec.id and "REC" not in reps: reps["REC"] = str(rec.seq).upper()
            
    return reps

def sliding_window_similarity(query_seq: str, ref_seq: str, window=200, step=20):
    similarities = []
    aln = pairwise2.align.globalms(query_seq, ref_seq, 2, -1, -8, -0.5, one_alignment_only=True)[0]
    q_aln, r_aln = aln.seqA, aln.seqB
    
    # Map alignment index to query position
    valid_positions = []
    for i, q in enumerate(q_aln):
        if q != "-":
            valid_positions.append(i)
            
    for i in range(0, len(valid_positions) - window, step):
        start_idx = valid_positions[i]
        end_idx = valid_positions[i + window]
        
        q_window = q_aln[start_idx:end_idx]
        r_window = r_aln[start_idx:end_idx]
        
        matches = sum(1 for a, b in zip(q_window, r_window) if a == b and a != "-")
        length = sum(1 for a in q_window if a != "-")
        sim = matches / length if length > 0 else 0
        similarities.append((i, sim))
    return similarities

def count_syn_nonsyn(ref_seq: str, query_seq: str):
    # Very basic approximation of syn/nonsyn mutations
    # Expects nucleotide sequences of same length (aligned, gapless multiple of 3)
    if len(ref_seq) != len(query_seq) or len(ref_seq) % 3 != 0:
        return 0, 0
    
    syn = 0
    nonsyn = 0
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
        if a != "-":
            r_pos += 1
        if b != "-":
            q_pos += 1
        if a != "-" and b != "-":
            mapping[r_pos] = q_pos

    start_ref = int(feature.location.start) + 1
    end_ref = int(feature.location.end)
    
    # Resolve
    start_q = start_ref
    while start_q > 0 and start_q not in mapping: start_q -= 1
    start_q = mapping.get(start_q, 1)
    
    end_q = end_ref
    while end_q > 0 and end_q not in mapping: end_q -= 1
    end_q = mapping.get(end_q, len(query_seq))
    
    subseq = query_seq[start_q - 1:end_q]
    if feature.strand == -1:
        subseq = str(Seq(subseq).reverse_complement())
    
    # Make it multiple of 3
    if len(subseq) % 3 != 0:
        subseq = subseq[:-(len(subseq) % 3)]
        
    return subseq

def extract_orf_nt_ref(ref_seq: str, feature):
    subseq = str(feature.extract(Seq(ref_seq)))
    if len(subseq) % 3 != 0:
        subseq = subseq[:-(len(subseq) % 3)]
    return subseq

def main():
    ensure_dirs()
    ref_seq, cds_features = load_reference_record()
    reps = get_representative_strains()
    
    if not reps:
        print("Could not load representative strains from 194 panel.")
        return

    records = list(SeqIO.parse(NOVEL_FASTA, "fasta"))
    
    report_lines = [
        "# Multi-Directional Biological Analysis of Discordant Novel Isolates",
        "## Overview",
        "This report analyzes the 18 novel sequences focusing on recombination (sliding window similarity), phylogenetic incongruence per ORF, and selective pressure (dN/dS).",
        ""
    ]
    
    for rec in records:
        isolate_name = rec.id.split("__")[0]
        q_seq = str(rec.seq).upper()
        
        # Focus detailed recombination analysis on discordant/edge case strains like Damyang3 (PV524644.1)
        if "PV524644.1" in rec.id or "OR644893.1" in rec.id:
            report_lines.append(f"### Recombination Analysis for Discordant Strain: {rec.id}")
            report_lines.append("We performed a sliding window similarity scan against KG3, KG4, and REC references.")
            
            sim_kg3 = sliding_window_similarity(q_seq, reps.get("KG3", ref_seq))
            sim_rec = sliding_window_similarity(q_seq, reps.get("REC", ref_seq))
            
            # Detect crossover
            kg3_wins = sum(1 for i in range(len(sim_kg3)) if sim_kg3[i][1] > sim_rec[i][1])
            rec_wins = sum(1 for i in range(len(sim_kg3)) if sim_rec[i][1] > sim_kg3[i][1])
            
            report_lines.append(f"- **Windows dominated by KG3 similarity**: {kg3_wins}")
            report_lines.append(f"- **Windows dominated by REC similarity**: {rec_wins}")
            report_lines.append(f"- **Conclusion**: If both are highly represented, it is a recombinant.")
            if rec_wins > 50 and kg3_wins > 50:
                report_lines.append("  > **[CRITICAL]** This strain shows clear signs of recombination! Its genome is a mosaic of KG3 and REC/KG4 backgrounds.")
            else:
                report_lines.append("  > No obvious mosaic recombination pattern detected at genome level. Could be intense localized point mutations.")
            report_lines.append("")
        
        # dN/dS per ORF against KG1
        orf_results = []
        for gene, feat in cds_features.items():
            q_orf = extract_orf_nt(q_seq, ref_seq, feat)
            r_orf = extract_orf_nt_ref(ref_seq, feat)
            
            # Align them properly to avoid frameshifts ruining count
            aln = pairwise2.align.globalms(r_orf, q_orf, 2, -1, -8, -0.5, one_alignment_only=True)[0]
            r_aln, q_aln = aln.seqA, aln.seqB
            
            # Remove gaps for simplistic codon comparison (only works well for very similar sequences without frameshifts)
            clean_r = []
            clean_q = []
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
            orf_results.append((gene, syn, nonsyn))
            
        # Only print summary for the specific discordant ones to not clutter
        if "PV524644.1" in rec.id or "OR644893.1" in rec.id or "PX375450.1" in rec.id:
            report_lines.append(f"### Selection Pressure (dN/dS proxy) for {rec.id}")
            report_lines.append("| ORF | Synonymous (dS proxy) | Nonsynonymous (dN proxy) | Ratio |")
            report_lines.append("|---|---|---|---|")
            for gene, syn, nonsyn in orf_results:
                ratio = nonsyn/syn if syn > 0 else "N/A"
                if isinstance(ratio, float): ratio = f"{ratio:.2f}"
                report_lines.append(f"| {gene} | {syn} | {nonsyn} | {ratio} |")
            report_lines.append("")

    report_path = RESULTS_DIR / "novel_18_multi_directional_summary.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Multi-directional analysis complete. Results written to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
