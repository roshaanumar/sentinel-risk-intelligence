"""
Build data/entity_matching_test_cases.csv: a SYNTHETIC test set for the entity research assistant.

Every name, company, date and event in this file is invented. Every row has
data_status = SYNTHETIC_TEST_DATA, so it can never be mistaken for a real record.

Each row is one (query, record) pair:
  test_query, query_country, query_dob   - what the user searched for, and what they know about the target
  entity_name ... source_url             - the database record
  entity_match_label                     - ground truth: is this record the person/company searched for?
      MATCH          same identity (name or alias, and country/date of birth agree)
      POSSIBLE_MATCH same name, but the record is missing the details needed to confirm it
      NO_MATCH       same or similar name, but a different identity (different country or date of birth)

The scenarios are designed to break a matcher that only looks at names:
same-name-different-person pairs, company name collisions, aliases and incomplete records.

Run:  python scripts/make_entity_test_data.py
"""
import random
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

random.seed(config.RANDOM_STATE)

FIRST = ["Arlo", "Bram", "Corvin", "Dalia", "Elsbeth", "Faron", "Gwyn", "Halden", "Isolde", "Jarek",
         "Kestrel", "Lumi", "Marek", "Nerys", "Orrin", "Peregrine", "Quilla", "Rowan", "Sabela", "Tamsin"]
LAST = ["Vantrell", "Okonkwe", "Brightwater", "Castellane", "Duvalle", "Eskridge", "Farrowby",
        "Grislow", "Hartvale", "Ilvermoor", "Jessamin", "Korvath", "Lindqvar", "Mordaine"]
CO_STEM = ["Bluefen", "Corriwell", "Draymoor", "Eastlake Varn", "Fenwick Orla", "Greyholt",
           "Halvard Nexa", "Ironmere", "Juniper Coil", "Kelderwick", "Lowmarsh", "Merrowgate"]
CO_SUFFIX = ["Trading Ltd", "Holdings", "Logistics LLC", "Capital Partners", "Shipping Co", "Group"]
COUNTRIES = ["Pakistan", "United States", "Germany", "Spain", "United Arab Emirates", "Nigeria",
             "Brazil", "Canada", "Turkey", "Australia", "India", "Mexico"]
RISKS = [("sanctions", "designation"), ("money_laundering", "indictment"), ("fraud", "civil_complaint"),
         ("corruption", "investigation"), ("regulatory_action", "fine"), ("financial_crime", "conviction"),
         ("no_known_relevant_risk", "none")]
ORGS = ["Synthetic Regulator A", "Synthetic Court Registry B", "Synthetic Sanctions List C",
        "Synthetic News Outlet D"]


def dob():
    return f"{random.randint(1950, 1999)}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}"


def record(name, etype, country, birth, aliases=""):
    risk, event = random.choice(RISKS)
    org = random.choice(ORGS)
    if risk == "no_known_relevant_risk":
        evidence = f"SYNTHETIC: no adverse information recorded for {name}."
    else:
        evidence = f"SYNTHETIC: {name} is named in a fictional {event.replace('_', ' ')} related to {risk.replace('_', ' ')}."
    return {"entity_name": name, "aliases": aliases, "entity_type": etype, "country": country,
            "date_of_birth": birth, "risk_category": risk, "event_type": event, "evidence_text": evidence,
            "confidence": round(random.uniform(0.5, 0.95), 2), "data_status": "SYNTHETIC_TEST_DATA",
            "source_title": f"Synthetic record for {name}", "source_organization": org,
            "source_url": "N/A (synthetic)"}


def row(query, q_country, q_dob, rec, label, reason):
    return {"test_query": query, "query_country": q_country, "query_dob": q_dob, **rec,
            "entity_match_label": label, "match_reason": reason}


rows = []
people = random.sample([f"{f} {l}" for f in FIRST for l in LAST], 40)
companies = random.sample([f"{s} {x}" for s in CO_STEM for x in CO_SUFFIX], 20)

# 1) Same-name-different-person pairs (20 names): the target, plus a namesake from elsewhere
for name in people[:20]:
    c1, c2 = random.sample(COUNTRIES, 2)
    b1, b2 = dob(), dob()
    rows.append(row(name, c1, b1, record(name, "PERSON", c1, b1), "MATCH", "name, country and date of birth agree"))
    rows.append(row(name, c1, b1, record(name, "PERSON", c2, b2), "NO_MATCH", "same name, different country and date of birth"))

# 2) Searched by alias (10 people)
for name in people[20:30]:
    first, last = name.split()
    alias = f"{first[0]}. {last}"
    c, b = random.choice(COUNTRIES), dob()
    rows.append(row(alias, c, b, record(name, "PERSON", c, b, aliases=alias), "MATCH", "query is a known alias; country and date of birth agree"))

# 3) Incomplete records: name agrees but the record has no date of birth (10 people)
for name in people[30:40]:
    c, b = random.choice(COUNTRIES), dob()
    rows.append(row(name, c, b, record(name, "PERSON", c, ""), "POSSIBLE_MATCH", "name and country agree; record has no date of birth"))

# 4) Company name collisions (20 companies): target, same name in another country, similar name
for name in companies:
    c1, c2 = random.sample(COUNTRIES, 2)
    stem = name.rsplit(" ", 1)[0] if name.endswith(("Ltd", "Holdings", "LLC", "Group")) else name
    rows.append(row(name, c1, "", record(name, "COMPANY", c1, ""), "MATCH", "company name and country agree"))
    rows.append(row(name, c1, "", record(name, "COMPANY", c2, ""), "NO_MATCH", "same company name, registered in a different country"))
    other = f"{stem.split()[0]} {random.choice([s for s in CO_SUFFIX if s not in name])}"
    rows.append(row(name, c1, "", record(other, "COMPANY", c1, ""), "NO_MATCH", "shares a word with the query but is a different company"))

# 5) Hard cases (25 rows). The record is written differently from the query, or the user knows
#    less about the target. These are realistic and are expected to fool simple rules.
extra = random.sample([f"{f} {l}" for f in FIRST for l in LAST if f"{f} {l}" not in people], 15)
for name in extra[:5]:   # "Surname, First" order in the record
    first, last = name.split()
    c, b = random.choice(COUNTRIES), dob()
    rows.append(row(name, c, b, record(f"{last}, {first}", "PERSON", c, b), "MATCH", "same person; record stores the name as 'Surname, First'"))
for name in extra[5:10]:  # one-letter spelling / transliteration difference
    c, b = random.choice(COUNTRIES), dob()
    i = random.randrange(1, len(name.split()[1]) - 1) + len(name.split()[0]) + 1
    typo = name[:i] + ("e" if name[i] != "e" else "a") + name[i + 1:]
    rows.append(row(name, c, b, record(typo, "PERSON", c, b), "MATCH", "same person; spelling differs by one letter, country and date of birth agree"))
for name in extra[10:15]:  # user does not know the date of birth; a namesake in the same country exists
    c = random.choice(COUNTRIES)
    rows.append(row(name, c, "", record(name, "PERSON", c, dob()), "POSSIBLE_MATCH", "name and country agree but the date of birth is unknown, so a namesake cannot be ruled out"))
for name in random.sample(companies, 10):  # "Ltd" vs "Limited", "Co" vs "Company"
    c = rows[[r["entity_name"] for r in rows].index(name)]["country"]
    variant = re.sub(r"\bLtd\b", "Limited", re.sub(r"\bCo\b", "Company", name)).replace("LLC", "L.L.C.")
    if variant == name:
        variant = name.upper()
    rows.append(row(name, c, "", record(variant, "COMPANY", c, ""), "MATCH", "same company; legal suffix or letter case written differently"))

cols = ["test_query", "query_country", "query_dob", "entity_name", "aliases", "entity_type", "country",
        "date_of_birth", "risk_category", "event_type", "evidence_text", "confidence", "data_status",
        "source_title", "source_organization", "source_url", "entity_match_label", "match_reason"]
df = pd.DataFrame(rows)[cols]
df.insert(0, "record_id", [f"SYN-{i:04d}" for i in range(1, len(df) + 1)])
out = config.DATA_DIR / "entity_matching_test_cases.csv"
df.to_csv(out, index=False)
print(f"Wrote {len(df)} synthetic rows to {out}")
print(df["entity_match_label"].value_counts().to_string())
