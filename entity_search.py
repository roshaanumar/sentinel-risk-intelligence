"""Database search: look up a person/company name in the entity CSV."""
import pandas as pd

import config

COLUMNS = ["entity_name", "entity_type", "country", "risk_category", "event_type",
           "evidence_text", "confidence", "data_status", "source_title",
           "source_organization", "source_url"]

_data = None  # loaded once, on first use (not at import time, so a missing file cannot crash the app)


def _load():
    global _data
    if _data is None:
        if not config.ENTITY_CSV.exists():
            raise FileNotFoundError(
                f"Entity CSV not found: {config.ENTITY_CSV}\n"
                f"Put entity_matching_test_cases.csv in the data/ folder.")
        _data = pd.read_csv(config.ENTITY_CSV)
    return _data


def search(query):
    """Return a list of matching records (dicts). Empty list if nothing matches."""
    if not query:
        return []

    query = " ".join(query.split())  # normalise whitespace
    data = _load()

    # regex=False: the text is searched literally, so names like "AT&T (Ltd.)" cannot crash it
    mask = data["entity_name"].str.contains(query, case=False, na=False, regex=False)
    results = data.loc[mask, COLUMNS]
    if results.empty:
        return []

    # NaN -> None so the records print and convert to JSON cleanly
    results = results.astype(object).where(results.notna(), None)
    return results.to_dict(orient="records")
