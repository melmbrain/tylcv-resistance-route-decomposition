import re

path = r'scripts\build_submission_asset_pack_2026_06_05.py'
text = open(path, 'r', encoding='utf-8').read()

text = text.replace(
    'OUT = RESULTS / "manuscript_submission_assets_2026-04-03"',
    'OUT = Path(r"03_260619_Thesis_Defense\\Figure_Table_Assets")'
)
text = text.replace(
    'SUPP = OUT / "submission_supplementary_bundle_2026-04-03"',
    'SUPP = OUT / "submission_supplementary_bundle_2026-06-05"'
)

text = text.replace('kg_mechanism_model_v2', 'kg_mechanism_model_v2')
text = text.replace('"kg_strain_analysis" / "strain_manifest.tsv"', '"kg_211_update_2026-06-02" / "kg_211_update_publication_harmonized_manifest.tsv"')
text = text.replace('model_selection_and_linear_attribution_2026-04-02', 'model_selection_and_linear_attribution_2026-06-04')
text = text.replace('selected_model_validation_battery_2026-03-29', 'selected_model_validation_battery_2026-06-04')
text = text.replace('direct_korean_3class_benchmark_2026-03-30', 'direct_korean_3class_benchmark_2026-06-04')
text = text.replace('abstention_benchmark_2026-03-30', 'abstention_benchmark_2026-06-04')
text = text.replace('cv_scheme_and_stage2_native_contrib_2026-04-02', 'cv_scheme_and_stage2_native_contrib_2026-06-04')

text = text.replace('strain_manifest["record_id"]', 'strain_manifest["strain_publication"]')
text = text.replace('["group", "accession_status"]', '["strain_publication", "accession_status"]')
text = text.replace('mechanism.groupby("group")', 'mechanism.groupby("strain_publication")')
text = text.replace('["group", "route_call"]', '["strain_publication", "route_call"]')
text = text.replace('table1["group"]', 'table1["strain_publication"]')
text = text.replace('on="group"', 'on="strain_publication"')
text = text.replace('table1[["group", "n_isolates"', 'table1[["strain_publication", "n_isolates"')
text = text.replace('sort_values("group")', 'sort_values("strain_publication")')
text = text.replace('phenotype_label(group: str)', 'phenotype_label(strain_publication: str)')
text = text.replace('group in {"KG1", "KG2"}', 'strain_publication in {"KG1", "KG2"}')

text = text.replace('n / 26', 'n / 33')
text = text.replace('28)', '36)')
text = text.replace('26)', '33)')
text = text.replace('val}/26', 'val}/33')
text = text.replace('n=194', 'n=211')
text = text.replace('194-isolate', '211-isolate')

open(path, 'w', encoding='utf-8').write(text)
print('Script modified.')
