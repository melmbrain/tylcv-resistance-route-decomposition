import json
import io
from pathlib import Path
from collections import defaultdict
import pandas as pd
from Bio import SeqIO, pairwise2
from Bio.Seq import Seq

PROJECT_ROOT = Path(r"01_RdRp_TYLCV_Project_Korea")
RESULTS_DIR = PROJECT_ROOT / "results" / "biological_reinterpretation_2026"
REF_GENBANK_PATH = PROJECT_ROOT / "data" / "TYLCV" / "NC_004005.1.txt"
NOVEL_FASTA = PROJECT_ROOT / "results" / "kg_211_update_2026-06-02" / "kg_211_update_not_exact_current_panel.fasta"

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

def align_ref_to_query(ref_seq: str, query_seq: str) -> tuple[str, str]:
    aln = pairwise2.align.globalms(ref_seq, query_seq, 2, -1, -8, -0.5, one_alignment_only=True)
    return aln[0].seqA, aln[0].seqB

def build_ref_to_query_map(ref_aln: str, query_aln: str) -> dict[int, int]:
    mapping = {}
    ref_pos = 0
    query_pos = 0
    for a, b in zip(ref_aln, query_aln):
        if a != "-":
            ref_pos += 1
        if b != "-":
            query_pos += 1
        if a != "-" and b != "-":
            mapping[ref_pos] = query_pos
    return mapping

def resolve_query_pos(mapping: dict[int, int], ref_pos: int) -> int:
    # Nearest neighbor resolution if gap
    pos = ref_pos
    while pos > 0 and pos not in mapping:
        pos -= 1
    return mapping.get(pos, 1)

def extract_orf(query_seq: str, mapping: dict[int, int], feature) -> str:
    start_ref = int(feature.location.start) + 1
    end_ref = int(feature.location.end)
    start_q = resolve_query_pos(mapping, start_ref)
    end_q = resolve_query_pos(mapping, end_ref)
    subseq = query_seq[start_q - 1:end_q]
    if feature.strand == -1:
        subseq = str(Seq(subseq).reverse_complement())
    return subseq

def extract_ir(query_seq: str, mapping: dict[int, int]) -> str:
    # Intergenic region is roughly between V2 end and C1 start, or end of genome to V2 start
    # Let's use genome start (1) to V2 start (~133) and C1 end (~2600) to genome end
    # For TYLCV, IR is usually around 1-133 and 2600-2774.
    ir_seq = query_seq[resolve_query_pos(mapping, 2600)-1 : ] + query_seq[0 : resolve_query_pos(mapping, 133)]
    return ir_seq

def extract_mutations(ref_aa: str, query_aa: str) -> list[str]:
    aln = align_ref_to_query(ref_aa, query_aa)
    mutations = []
    ref_pos = 0
    for a, b in zip(aln[0], aln[1]):
        if a != "-":
            ref_pos += 1
        if a != "-" and b != "-" and a != b:
            mutations.append(f"{a}{ref_pos}{b}")
    return mutations

def main():
    ensure_dirs()
    ref_seq, cds_features = load_reference_record()
    
    # Pre-translate reference ORFs
    ref_proteins = {}
    for gene, feat in cds_features.items():
        subseq = str(feat.extract(Seq(ref_seq)))
        ref_proteins[gene] = str(Seq(subseq).translate())

    records = list(SeqIO.parse(NOVEL_FASTA, "fasta"))
    
    report_lines = [
        "# Biological Re-interpretation of 18 Novel Isolates",
        "## Overview",
        "This report provides a granular biological breakdown (genetic, translated protein, ORF, and CIS-element analysis) for the 18 isolates that did not perfectly match the existing 194-panel.",
        ""
    ]
    
    summary_data = []
    
    for rec in records:
        q_seq = str(rec.seq).upper()
        ref_a, q_a = align_ref_to_query(ref_seq, q_seq)
        mapping = build_ref_to_query_map(ref_a, q_a)
        
        # 1. Genetic Distance
        matches = sum(1 for a, b in zip(ref_a, q_a) if a == b and a != "-")
        length = len(ref_seq)
        identity = matches / length
        
        # 2. ORF Analysis
        orf_mutations = {}
        for gene, feat in cds_features.items():
            q_orf_nt = extract_orf(q_seq, mapping, feat)
            # Handle lengths that are not multiples of 3
            if len(q_orf_nt) % 3 != 0:
                q_orf_nt = q_orf_nt[:-(len(q_orf_nt) % 3)]
            q_aa = str(Seq(q_orf_nt).translate(to_stop=False))
            # Stop at first stop codon if any
            if "*" in q_aa:
                q_aa = q_aa.split("*")[0]
            
            r_aa = ref_proteins[gene]
            muts = extract_mutations(r_aa, q_aa)
            orf_mutations[gene] = muts
            
        # 3. IR (CIS-element) analysis
        ir_seq = extract_ir(q_seq, mapping)
        # Check Iterons (Iteron sequences for TYLCV usually contain TGGGG / CCCCA)
        iteron_count = ir_seq.count("TGGGG") + ir_seq.count("CCCCA")
        
        # Compile report
        isolate_name = rec.id.split("__")[0]
        report_lines.extend([
            f"### {isolate_name} ({rec.id})",
            f"- **Whole Genome Identity (vs KG1 ref)**: {identity:.2%}",
            f"- **IR Iteron Core count (TGGGG/CCCCA)**: {iteron_count}"
        ])
        
        for gene, muts in orf_mutations.items():
            report_lines.append(f"- **{gene} mutations**: {', '.join(muts) if muts else 'None'}")
            
        report_lines.append("")
        
        summary_data.append({
            "Isolate": isolate_name,
            "ID": rec.id,
            "Identity": identity,
            "C4_mutations": len(orf_mutations.get("C4", [])),
            "V2_mutations": len(orf_mutations.get("V2", [])),
            "CP_mutations": len(orf_mutations.get("CP", [])),
            "REP_mutations": len(orf_mutations.get("Rep", [])),
            "Iteron_Count": iteron_count
        })
        
    report_path = RESULTS_DIR / "novel_18_biological_summary.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    
    df = pd.DataFrame(summary_data)
    df.to_csv(RESULTS_DIR / "novel_18_mutation_summary.tsv", sep="\t", index=False)
    print(f"Analysis complete. Results written to {RESULTS_DIR}")

if __name__ == "__main__":
    main()
