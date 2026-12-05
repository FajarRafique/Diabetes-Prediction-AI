# Team, GitHub and submission checklist

Course rules to satisfy (from the AI Semester Project Guidelines): groups of 3-4, unique topic, cited dataset, train/test split with
metrics, Limitations and Responsible AI, working demo, GitHub repo with README and **commits from every member**, 6-10 page PDF
report, at most 8 slides, viva with live parameter changes, files named `Group<No>_<Topic>`, deadline **7 December 2026**
(10 % penalty per late day).

## Section 6 - No-AI policy (important)

* The report text must be written by the members. The code may use AI help only if it is **disclosed in the README** (done) and
  every member understands it.
* A report confirmed as AI-written loses the Report Quality and Limitations marks and the group is reported. Do not paste AI text
  into the report; use `docs/REPORT_VS_CODE_CHECK.md` only to find and fix mistakes in your own words.

## Suggested commit split (each member commits their own part, with their own account)

| Member | Commit these | Be able to explain |
|---|---|---|
| 1 | `src/config.py`, `src/data.py`, `01_eda.py`, `tests/test_data.py` | cleaning counts, duplicates, conflicting labels, group-aware split |
| 2 | `src/modeling.py`, `02_compare_models.py`, `tests/test_modeling.py` | the three algorithms, ROS inside the pipeline, metrics, Table 2 |
| 3 | `src/final_model.py`, `03_threshold_and_final_model.py`, `src/explain.py`, `04_shap_explanations.py` | threshold search, final model, SHAP |
| 4 (or share) | `app.py`, `src/inference.py`, `.streamlit/`, `README.md`, `docs/`, `tests/test_app_and_inference.py` | dashboard, demo, limitations |

```powershell
git init
git add <your files>
git commit -m "Add data preparation and group-aware split"
git remote add origin https://github.com/<user>/Group<No>_ExplainableDiabetesPrediction.git
git push -u origin main
```
(Commit in several small steps, not one big commit, so the history shows each member's work.)

## Checklist

- [ ] Replace `<No>` in the repo name, README title and file names (`Group<No>_<Topic>`); fill in the team table in the README.
- [ ] Every member has at least one commit on GitHub.
- [ ] `python run_all.py` and `pytest` run on a clean machine.
- [ ] Report numbers/figures taken from `Results/` of this code; 6-10 pages; PDF.
- [ ] Slides: at most 8; practise the live change from `docs/CODE_WALKTHROUGH.md`.
- [ ] Everyone has read `docs/CODE_WALKTHROUGH.md` and `docs/VIVA_QA.md`.
- [ ] Submit before 7 December 2026.
