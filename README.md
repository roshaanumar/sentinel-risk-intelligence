# Sentinel: Risk Intelligence Suite

**Course:** Artificial Intelligence, The University of Lahore  |  **Group:** TODO  |  **Members:** TODO (names and roll numbers)

One program, one dataset (NIJ Recidivism Challenge), two tools:

1. **ML risk-level classifier** - predicts Low / Medium / High supervision risk (grouped from the 1-10 `Supervision_Risk_Score_First`) for a record of the NIJ Recidivism dataset. Compares 6 models (baseline, Naive Bayes, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) with 5-fold CV, test-set metrics, and a fairness check by race and gender.
2. **Research agent (full risk report by ID)** - you give it an NIJ record ID. It looks the record up, runs the trained ML model (risk level and probabilities), compares the person with the rest of the dataset (percentiles and a peer group of the same age and offense), applies simple hand-written rules (risk and protective factors), and asks an LLM (local **Llama through Ollama** by default, or Gemini) for a structured assessment. The result is a full Markdown + JSON report saved in `outputs/`. Race, gender and the recorded score are never sent to the LLM.

> Research/education project only. Not a validated risk tool. Do not use for hiring, parole, sanctions or other real decisions.

## Project structure

```
main.py              menu app (run this)
ml_model.py          ML: cleaning, features, training, evaluation, prediction
researcher.py        research agent: dataset comparison, rule-based risk/protective factors
pipeline.py          whole research workflow for one ID in one function
report_writer.py     builds and saves the Markdown/JSON report
llm.py               LLM analysis (Ollama/Llama or Gemini)
config.py            paths and settings
notebooks/           ML classifier + research agent full risk report, one notebook
data/                NIJ_DataSet.csv (the only dataset)
outputs/             plots, result tables and reports (created by running the code)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**LLM for the research part (default: local Llama):** install [Ollama](https://ollama.com), then run `ollama pull llama3.2` and keep the Ollama app open. No API key is needed. Optionally copy `.env.example` to `.env` to pick a model, or to switch to Gemini (`LLM_PROVIDER=gemini` plus `GEMINI_API_KEY`). The ML part needs neither.

## Run

```bash
python main.py
```

Menu: `1` full AI risk report for an NIJ record ID (prints the report and saves it to `outputs/report_id<ID>_<time>.md` and `.json`), `2` quick risk level for an ID (ML model only), `3` retrain the model.
The first time you choose `1` or `2`, the models are trained (about a minute) and saved to `outputs/risk_model.joblib`.

For a fair demo, use an ID from the test split (the model never saw it), for example `5`, `19` or `29`. The report warns you if the ID was in the training data.

Notebook: open `notebooks/sentinel_ml_risk_classifier.ipynb` and run all cells. Part 1 is the ML classifier. Part 2 builds a full risk report step by step (record and ML prediction, dataset comparison and rules, AI analysis, saved report) and then checks how well the rules alone do on the test set.

Why there is no web search: the NIJ records are anonymised, so there is nothing about a record ID to find online, and trying to identify real people from a parole dataset would be a privacy problem.

## Data

- **NIJ_DataSet.csv** (real data) - training set of the National Institute of Justice (NIJ) Recidivism Forecasting Challenge: about 18,000 people released from prison to parole in Georgia (Georgia Department of Community Supervision and Georgia Crime Information Center). Source: NIJ, "NIJ's Recidivism Challenge Full Dataset", https://catalog.data.gov/dataset/nijs-recidivism-challenge-full-dataset ; challenge page: https://nij.ojp.gov/funding/recidivism-forecasting-challenge . Accessed: TODO (date you downloaded it).

This is the only dataset in the project. Both the ML model and the research agent read it.

## Results

### ML risk-level classifier (test set: 30% stratified hold-out, 5,310 people)

| Model | Accuracy | Macro F1 | ROC-AUC (macro OvR) | CV macro F1 (train) |
|---|---|---|---|---|
| Baseline (majority class) | 0.431 | 0.201 | 0.500 | - |
| Naive Bayes | 0.502 | 0.504 | 0.687 | - |
| Logistic Regression | 0.623 | 0.628 | 0.803 | 0.622 |
| Decision Tree | 0.599 | 0.606 | 0.773 | 0.596 |
| Random Forest | 0.613 | 0.619 | 0.800 | 0.622 |
| **Gradient Boosting** (best by CV) | **0.635** | **0.637** | **0.812** | **0.636** |

Source: `outputs/risk_results_table.csv`. Plots (confusion matrices, ROC/PR curves, feature importance) are in `outputs/`.

Fairness check for Gradient Boosting (`outputs/risk_fairness_by_group.csv`): accuracy is similar across groups (Black 0.632, White 0.639, female 0.619, male 0.637), but the model under-predicts High risk for every group, most for women (predicted High 24.2% vs true High 30.5%).

### Research agent: rules alone vs ML (same test set)

| Method | Accuracy | Macro F1 |
|---|---|---|
| Hand-written rules (risk factors minus protective factors) | 0.418 | 0.411 |
| Gradient Boosting | 0.635 | 0.637 |

The rules do worse than the model, and their accuracy is below the majority-class baseline (0.431). They mostly over-predict risk for people with a Low recorded score. In the report they are used to explain a prediction in plain words and to flag disagreement with the model, not to replace it. Computed in notebook Part 2, Step 6.

## Limitations and responsible use (short version; full discussion in the report)

- The ML model predicts an existing risk score, so it copies whatever bias that score already has. It is not a recidivism predictor and must not be used for parole or any real decision.
- Race and gender are inputs; the fairness table shows unequal under-prediction of High risk.
- The research agent's rules are hand-picked thresholds, not validated; the LLM can still state things that are not in the report. Every report carries a disclaimer.
- Race and gender are kept out of the rules and the LLM prompt, but the ML model still uses them, so the report is not free of them.
- The peer-group comparison uses other people's recorded outcomes, which reflect past policing and supervision practice.
- The data is anonymised; no attempt is made to identify anyone, and there is no web search for that reason.

## References

Data
- National Institute of Justice (2021). *NIJ's Recidivism Challenge Full Dataset*. U.S. Department of Justice. https://catalog.data.gov/dataset/nijs-recidivism-challenge-full-dataset
- National Institute of Justice. *Recidivism Forecasting Challenge*. https://nij.ojp.gov/funding/recidivism-forecasting-challenge

Libraries and tools
- pandas - https://pandas.pydata.org
- NumPy - https://numpy.org
- scikit-learn (Pedregosa et al., 2011, *JMLR* 12) - https://scikit-learn.org
- Matplotlib - https://matplotlib.org
- seaborn (Waskom, 2021, *JOSS* 6(60)) - https://seaborn.pydata.org
- joblib - https://joblib.readthedocs.io
- python-dotenv - https://pypi.org/project/python-dotenv/
- Ollama - https://ollama.com ; Meta Llama 3.2 - https://www.llama.com
- Google Gen AI SDK (Gemini, optional) - https://pypi.org/project/google-genai/
- Jupyter - https://jupyter.org

Tutorials
- TODO: add any tutorials or lab material you used.

## AI-assistance disclosure

TODO (group to write, must be truthful): state which parts of the CODE were written or restructured with AI help and confirm the group understands all of it. This must include that Claude (Anthropic) wrote the research agent (`researcher.py`, `pipeline.py`, `report_writer.py`, the prompt in `llm.py`), Part 2 of the notebook, and the README results, data and references sections. The course policy requires this disclosure for code. The report itself must be written by the group without AI.
