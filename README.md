# Sentinel: Risk Intelligence Suite

**Course:** Artificial Intelligence, The University of Lahore  |  **Group:** TODO  |  **Members:** TODO (names and roll numbers)

One program with two tools:

1. **ML risk-level classifier** - predicts Low / Medium / High supervision risk (grouped from the 1-10 `Supervision_Risk_Score_First`) for a record of the NIJ Recidivism dataset. Compares 6 models (baseline, Naive Bayes, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) with 5-fold CV, test-set metrics, and a fairness check by race and gender.
2. **Entity research assistant** - looks a person/company up in a local CSV, checks whether each record is really the same identity (name/alias + country + date of birth), searches the web (DuckDuckGo), builds a rule-based report, then asks an LLM (local **Llama through Ollama** by default, or Gemini) to compare both sources and return structured JSON. The result is a full Markdown report saved in `outputs/`.

> Research/education project only. Not a validated risk tool. Do not use for hiring, parole, sanctions or other real decisions.

## Project structure

```
main.py              menu app (run this)
ml_model.py          ML: cleaning, features, training, evaluation, prediction
entity_search.py     database search + identity check in the entity CSV
evaluate_matcher.py  evaluation of the identity check on the labelled test set
researcher.py        rule-based report from the matches
web_search.py        web search
pipeline.py          whole research workflow in one function
report_writer.py     builds and saves the Markdown/JSON report
llm.py               LLM analysis (Ollama/Llama or Gemini)
config.py            paths and settings
scripts/             make_entity_test_data.py (builds the synthetic entity test set)
notebooks/           ML classifier + research agent full risk report, one notebook
data/                NIJ_DataSet.csv, entity_matching_test_cases.csv
outputs/             plots and result tables (created by running the code)
docs/                notes about the entity dataset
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

Menu: `1` entity research (asks for a name, and optionally country and date of birth; prints the full report and saves it to `outputs/report_<name>_<time>.md` and `.json`), `2` risk level by NIJ record ID, `3` retrain the model.
The first time you choose `2`, the models are trained (about a minute) and saved to `outputs/risk_model.joblib`.

Try option 1 with `Elsbeth Okonkwe`, country `United Arab Emirates`, date of birth `1991-02-20`: the database has two people with that name, and the report keeps only the right one.

Notebook: open `notebooks/sentinel_ml_risk_classifier.ipynb` and run all cells. Part 1 is the ML classifier, Part 2 builds a full risk report step by step (database, web, rule-based report, AI analysis, saved report).

Evaluate the research assistant's identity matching (a standalone script, not part of the notebook):

```bash
python evaluate_matcher.py
```

Rebuild the synthetic entity test set (same file every time, fixed seed): `python scripts/make_entity_test_data.py`.

## Data

- **NIJ_DataSet.csv** (real data) - training set of the National Institute of Justice (NIJ) Recidivism Forecasting Challenge: about 18,000 people released from prison to parole in Georgia (Georgia Department of Community Supervision and Georgia Crime Information Center). Source: NIJ, "NIJ's Recidivism Challenge Full Dataset", https://catalog.data.gov/dataset/nijs-recidivism-challenge-full-dataset ; challenge page: https://nij.ojp.gov/funding/recidivism-forecasting-challenge . Accessed: TODO (date you downloaded it).
- **entity_matching_test_cases.csv** (synthetic) - 145 labelled test pairs for the research assistant, all invented by `scripts/make_entity_test_data.py` and marked `SYNTHETIC_TEST_DATA`. Details in `docs/entity_dataset_notes.md`.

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

### Research assistant: identity matching (145 synthetic test pairs)

| Matcher | Accuracy | Macro F1 | Wrong MATCH (stranger reported as the person) |
|---|---|---|---|
| Name only (baseline) | 0.469 | 0.316 | 55 |
| Identity matcher (name/alias + country + date of birth) | 0.862 | 0.823 | 5 |

Source: `outputs/entity_matcher_results.csv`. The identity matcher still misses names written differently (`Surname, First`, one-letter typos, `Ltd`/`Limited`), and reports MATCH when the date of birth is unknown. The test set and the rules were written by the same team, so this score is optimistic.

## Limitations and responsible use (short version; full discussion in the report)

- The ML model predicts an existing risk score, so it copies whatever bias that score already has. It is not a recidivism predictor and must not be used for parole or any real decision.
- Race and gender are inputs; the fairness table shows unequal under-prediction of High risk.
- The research assistant can confuse namesakes, the LLM can still state things that are not in its sources, and web results can be about someone else. Every report carries a disclaimer.
- Researching named people raises privacy and misuse risks (profiling, harassment). The test data is fully synthetic for this reason.

## AI-assistance disclosure

TODO (group to write, must be truthful): state which parts of the CODE were written or restructured with AI help and confirm the group understands all of it. This must include that Claude (Anthropic) wrote `evaluate_matcher.py`, `scripts/make_entity_test_data.py`, the synthetic entity test set, the identity check in `entity_search.py`, Part 2 of the notebook, and the README results/data/references sections. The course policy requires this disclosure for code. The report itself must be written by the group without AI.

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
- ddgs (DuckDuckGo search) - https://pypi.org/project/ddgs/
- python-dotenv - https://pypi.org/project/python-dotenv/
- Ollama - https://ollama.com ; Meta Llama 3.2 - https://www.llama.com
- Google Gen AI SDK (Gemini, optional) - https://pypi.org/project/google-genai/
- Jupyter - https://jupyter.org

Tutorials
- TODO: add any tutorials or lab material you used.
