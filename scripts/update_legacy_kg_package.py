import os
import shutil
from pathlib import Path

def main():
    # Source paths
    project_dir = Path(r"01_RdRp_TYLCV_Project_Korea")
    biological_results_dir = project_dir / "results" / "biological_reinterpretation_2026"
    brain_dir = Path(r".\.gemini\antigravity\brain\f0c583b6-b427-4df5-bb8b-60b17e01cc4c")
    
    # Destination paths
    legacy_dir = Path(r"EXTERNAL_WORKSPACE\KG")
    new_pkg_dir = legacy_dir / "KG_genetic_protein_differences_2026-06_Final"
    
    # Create new package directory structure
    dirs_to_create = [
        new_pkg_dir,
        new_pkg_dir / "01_summary",
        new_pkg_dir / "02_analysis_ready_tables"
    ]
    
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)
        
    # Copy new walkthroughs and summaries
    if (brain_dir / "walkthrough.md").exists():
        shutil.copy(brain_dir / "walkthrough.md", new_pkg_dir / "01_summary" / "FINAL_THESIS_WALKTHROUGH_KO.md")
        
    for summary_file in biological_results_dir.glob("*summary*.md"):
        shutil.copy(summary_file, new_pkg_dir / "01_summary" / summary_file.name)
        
    # Copy new 211 master TSV
    tsv_file = biological_results_dir / "211_mutation_metadata_merged.tsv"
    if tsv_file.exists():
        shutil.copy(tsv_file, new_pkg_dir / "02_analysis_ready_tables" / "211_mutation_metadata_merged.tsv")
        
    # Write a new README
    readme_content = """# KG genetic/protein difference package (FINAL 2026-06)

## 목적
- 211개 전수 코호트 검증 및 18개 신규 분리주 분석을 바탕으로, 한국 TYLCV가 **두 가지 독립적인 저항성 회피 경로(KG3 vs KG4,5/REC)**로 분할 진화함을 규명한 최종 패키지입니다.
- 기존의 KG4-6 명칭은 최신 데이터 기준에 따라 **KG4,5**로 통합 및 명칭 변경되었습니다.

## 주요 내용
- `01_summary/FINAL_THESIS_WALKTHROUGH_KO.md`: 두 가지 독립적 경로를 기계학습 모델로 분할/예측한 핵심 방어 논리.
- `02_analysis_ready_tables/211_mutation_metadata_merged.tsv`: 211개 전체 서열의 C4/Rep dN/dS(선택압) 및 지역/연도 메타데이터 통합 테이블.
"""
    with open(new_pkg_dir / "00_README_KO.md", "w", encoding="utf-8") as f:
        f.write(readme_content)
        
    print(f"Successfully created updated KG package at: {new_pkg_dir}")

if __name__ == "__main__":
    main()
