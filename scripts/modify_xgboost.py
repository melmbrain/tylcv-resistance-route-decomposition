path = r'scripts\build_submission_asset_pack_2026_04_03.py'
text = open(path, 'r', encoding='utf-8').read()

text = text.replace('stage2_summary["model"] == "XGBoost"', 'stage2_summary["model"] == "xgboost"')

open(path, 'w', encoding='utf-8').write(text)
print('Fixed XGBoost query 2.')
