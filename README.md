# Sentinel: Risk Intelligence Suite

**Course:** Artificial Intelligence, The University of Lahore  |  **Group:** <No.>  |  **Members:** <Name 1>, <Name 2>, <Name 3>

One program with two tools:

1. **ML risk-level classifier** - predicts Low / Medium / High supervision risk (grouped from the 1-10 `Supervision_Risk_Score_First`) for a record of the NIJ Recidivism dataset. Compares 6 models (baseline, Naive Bayes, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) with 5-fold CV, test-set metrics, and a fairness check by race and gender.
2. **Entity research assistant** - looks a person/company up in a local CSV, searches the web (DuckDuckGo), builds a rule-based report, then asks an LLM (local **Llama through Ollama** by default, or Gemini) to compare both sources and return structured JSON. The result is a full Markdown report saved in `outputs/`.

> Research/education project only. Not a validated risk tool. Do not use for hiring, parole, sanctions or other real decisions.

## Project structure

```
main.py              menu app (run this)
ml_model.py          ML: cleaning, features, training, evaluation, prediction
entity_search.py     database search in the entity CSV
researcher.py        rule-based report from the matches
web_search.py        web search
pipeline.py          whole research workflow in one function
report_writer.py     builds and saves the Markdown/JSON report
llm.py               LLM analysis (Ollama/Llama or Gemini)
config.py            paths and settings
notebooks/           ML notebook with saved outputs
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

Menu: `1` entity research (prints the full report and saves it to `outputs/report_<name>_<time>.md` and `.json`), `2` risk level by NIJ record ID, `3` retrain the model.
The first time you choose `2`, the models are trained (a few minutes) and saved to `outputs/risk_model.joblib`.

Notebook (full ML workflow with plots): open `notebooks/sentinel_ml_risk_classifier.ipynb` and run all cells.

## Data

- **NIJ_DataSet.csv** - NIJ Recidivism Forecasting Challenge training data (Georgia Department of Community Supervision). Source: <ADD EXACT URL AND ACCESS DATE>.
- **entity_matching_test_cases.csv** - <DESCRIBE HOW THIS WAS BUILT; mark clearly which rows are synthetic>.

## Results

<FILL IN from outputs/risk_results_table.csv after your final run>

## AI-assistance disclosure

<EDIT TO BE TRUTHFUL: state which parts of the CODE were written or restructured with AI help (for example, "merging the notebook and scripts into one project, the menu, and the fairness table were done with Claude; we reviewed and can explain all of it"). The course policy requires this for code. The report itself must be written by the group without AI.>

## References

<List every library, dataset and tutorial used.>
