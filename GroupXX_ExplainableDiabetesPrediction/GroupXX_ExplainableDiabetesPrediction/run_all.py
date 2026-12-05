"""
run_all.py - run the whole pipeline in order: EDA -> six experiments -> threshold + final model -> SHAP.

Run:  python run_all.py                    (group-aware split, as in the report)
      python run_all.py --split stratified (plain stratified split, written to Results/alt_split_stratified/)
Takes about 1-2 minutes. Afterwards start the dashboard with:  streamlit run app.py
"""
import subprocess
import sys

from src.cli import parse_args

args = parse_args("Run the whole pipeline")
steps = [["01_eda.py"], ["02_compare_models.py", "--split", args.split],
         ["03_threshold_and_final_model.py", "--split", args.split]]
if args.split == "group":                       # SHAP uses the model saved for the dashboard
    steps.append(["04_shap_explanations.py"])

for step in steps:
    print(f"\n=== python {' '.join(step)} ===", flush=True)
    code = subprocess.call([sys.executable, *step])
    if code != 0:
        sys.exit(f"{step[0]} failed (exit code {code})")
print("\nAll done. Results are in the Results/ folder; start the dashboard with:  streamlit run app.py")
