"""Database search: look up a person/company name in the entity CSV."""
import pandas as pd

import config

COLUMNS = ["entity_name", "aliases", "entity_type", "country", "date_of_birth", "risk_category", "event_type",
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
    if "aliases" in data.columns:  # also find people searched by a known alias, e.g. "J. Smith"
        mask |= data["aliases"].str.contains(query, case=False, na=False, regex=False)
    results = data.loc[mask, [c for c in COLUMNS if c in data.columns]]
    if results.empty:
        return []

    # Many records can share a name, so the same row may appear for different test queries: keep one
    results = results.drop_duplicates()

    # NaN -> None so the records print and convert to JSON cleanly
    results = results.astype(object).where(results.notna(), None)
    return results.to_dict(orient="records")


def _same(a, b):
    """Case- and space-insensitive comparison of two text values."""
    return " ".join(str(a).split()).lower() == " ".join(str(b).split()).lower()


def identity_label(record, query, country="", dob=""):
    """
    Decide whether one database record is the entity the user is looking for.

    A name match alone is not enough (two people can share a name), so we also compare the
    country and the date of birth when the user knows them:
      NO_MATCH        the name/alias differs, or the country or date of birth disagrees
      POSSIBLE_MATCH  the name agrees but the record is missing a detail we need to confirm it
      MATCH           the full name or an alias agrees and every detail we know also agrees
    (a query that is only part of the record's name gives at most POSSIBLE_MATCH)
    """
    def blank(v):
        return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == ""

    aliases = [] if blank(record.get("aliases")) else str(record["aliases"]).split(";")
    full_name = _same(record.get("entity_name", ""), query) or any(_same(a, query) for a in aliases)
    # A partial name (e.g. "Fenwick Orla" for "Fenwick Orla Group") can never be confirmed
    part_name = " ".join(query.split()).lower() in str(record.get("entity_name", "")).lower()
    if not (full_name or part_name):
        return "NO_MATCH"

    for known, field in ((country, "country"), (dob, "date_of_birth")):
        if blank(known):
            continue                      # the user does not know this detail, so it cannot be checked
        if blank(record.get(field)):
            return "POSSIBLE_MATCH"       # cannot confirm without it
        if not _same(known, record[field]):
            return "NO_MATCH"             # same name, different identity
    return "MATCH" if full_name else "POSSIBLE_MATCH"
