# Explainable & Fair Student Dropout Prediction (EdNet KT2)

Big Data Analytics course project. A PySpark pipeline processes **56,360,602 interactions from 297,444 students**
(EdNet KT2), predicts early dropout from the first 7 days, explains the model with SHAP and audits it for fairness
across platform groups (mobile only / web only / both).

## Dataset
EdNet KT2 (Choi et al., 2020), licence CC BY-NC 4.0. Not included in this repo (about 2.5 GB download, 3.1 GB unzipped).
Download: https://github.com/riiid/ednet  (KT2 link). Unzip to `C:\ednet\EdNet-KT2\KT2`.

## Dropout definition
Each student gets their own clock (day 0 = first action). Features use only days 0-6. Cohort = students active on at least
2 days in week 1 (44,943 students) whose follow-up window is fully observable. `dropout = 1` if there is no activity in days 7-36.
Dropout rate in the cohort: 45.9%. The step-3 log contains a sensitivity table for other definitions.

## How to run (one notebook)
Everything is in **`EdNet_Dropout_Full_Project.ipynb`**: consolidation, profiling, features, models, SHAP, fairness, scalability and the dashboard.

1. Create the environment (Anaconda): Python 3.11, Java 17, then `pip install -r requirements.txt`.
2. Download EdNet KT2 and unzip it to `C:\ednet\EdNet-KT2\KT2` (or change `BASE` in the first code cell).
3. Open the notebook with `jupyter notebook` and edit the `RUN_...` flags in the setup cell. Set `RUN_CONSOLIDATE`, `RUN_PROFILE` and `RUN_FEATURES` to `True` the first time; they take a while (consolidation about 70 min). Later runs can leave them `False`.
4. Run all cells. Figures and tables are written under `BASE`. The last cell starts the Streamlit dashboard at http://localhost:8501.

On Windows, Spark needs `winutils.exe` and `hadoop.dll` in `C:\hadoop\bin` (set `HADOOP_HOME=C:\hadoop`).
The notebook writes `scal_worker.py` and `dashboard_app.py` itself when it runs (copies are included here for reading). The Spark-heavy steps are switched off by default (`RUN_...` flags) because their results were already computed; set them to `True` to repeat them.

## Results (held-out test set: 8,989 students, split by student)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.7288 | 0.7087 | 0.6949 | 0.7017 | 0.7997 |
| Gradient boosting (proposed) | 0.7350 | 0.7001 | 0.7398 | 0.7194 | 0.8095 |

Top SHAP features: `obs_span_hours`, `active_days`, `n_sessions`, `median_gap_ms`. Students who return on more days and in more sessions are less likely to drop out.

**Fairness (platform group).** Before mitigation the model catches many more dropouts among mobile-only students
(TPR 0.782) than web-only (0.497) or both (0.472), and wrongly flags them more often (FPR 0.321 vs 0.131 / 0.107).
After per-group thresholds (Fairlearn ThresholdOptimizer, equalized odds): equalized-odds difference 0.310 -> 0.064,
demographic-parity difference 0.342 -> 0.138, accuracy 0.7350 -> 0.7288. Parity does not reach zero because the true dropout rates differ by group (27% vs 49%).

**Scalability (one laptop, Spark local mode).** One aggregation job on all 56.4M rows (the same four per-student results in Spark and pandas; every setting is the median of 3 runs). Spark: 28.0 s on 1 core, 29.2 s on 2, 24.5 s on 4, 29.5 s on 8, so extra cores gave no useful speedup (best 1.14x; run-to-run spread is several seconds). By data size, pandas takes 4.8 / 11.4 / 30.0 s on 25 / 50 / 100 % of the rows and Spark (8 cores) 19.4 / 23.7 / 29.5 s: pandas is faster on smaller portions and level with Spark on all the data, but its time grows faster. The cause of the missing core scaling was not identified, and Spark on data larger than memory or on a cluster was not tested.

## Dashboard
The last notebook cell launches it (six pages: overview, model performance, SHAP, fairness audit, scalability, and a risk explorer with a table of the 50 highest-risk students and per-student explanations).

## Limitations
* EdNet has no demographics; `platform_group` is a usage attribute, not a protected characteristic.
* The label is behavioural (inactivity), not an official withdrawal record.
* EdNet timestamps are shifted for privacy, so each student uses a relative clock.
* `share_mobile`, `n_mobile` and `n_web` are model features, so the model is not "unaware" of platform.
* Scalability was measured on a single laptop only.

## Reproducibility checklist
- [x] Fixed random seeds (`random_state=42`)
- [x] Main packages listed in `requirements.txt` (run `pip freeze > requirements-lock.txt` in your environment to pin exact versions)
- [x] Student-level train/test split (one row per student)
- [x] Data source and licence documented
- [x] All steps runnable from the single notebook
- [ ] Spark UI screenshots: add them to `results/spark_ui/` (not yet uploaded)
