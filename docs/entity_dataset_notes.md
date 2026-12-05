# Entity test set: `data/entity_matching_test_cases.csv`

## What it is

A labelled test set for the research assistant's matching step. **All 145 rows are synthetic.**
Every name, company, date of birth and event was invented by `scripts/make_entity_test_data.py`
(fixed random seed, so the file can be rebuilt exactly). Every row has
`data_status = SYNTHETIC_TEST_DATA`, every `evidence_text` starts with `SYNTHETIC:`, and
`source_url` is `N/A (synthetic)`. No real person or company is named.

We used synthetic data here on purpose: a test of "is this record the same person?" needs
namesakes and look-alike companies with known answers, and attaching invented allegations to
real people would be harmful. The real-data part of the project is the NIJ dataset (ML part).

## Columns

| Column | Meaning |
|---|---|
| `record_id` | `SYN-0001` ... `SYN-0145` |
| `test_query`, `query_country`, `query_dob` | what the user searches for and what they already know (blank = unknown) |
| `entity_name` ... `source_url` | the database record the search returns |
| `entity_match_label` | ground truth: `MATCH`, `POSSIBLE_MATCH` or `NO_MATCH` |
| `match_reason` | why that label was given |

## Scenarios

| Scenario | Rows | Label |
|---|---|---|
| Same name, same country and date of birth | 20 | MATCH |
| Same name, different person (other country and date of birth) | 20 | NO_MATCH |
| Searched by a known alias (`E. Surname`) | 10 | MATCH |
| Record has no date of birth | 10 | POSSIBLE_MATCH |
| Company: same name and country | 20 | MATCH |
| Company: same name, other country | 20 | NO_MATCH |
| Company: shares one word with the query | 20 | NO_MATCH |
| Hard: `Surname, First` order in the record | 5 | MATCH |
| Hard: one-letter spelling difference | 5 | MATCH |
| Hard: date of birth unknown to the user | 5 | POSSIBLE_MATCH |
| Hard: `Ltd`/`Limited`, `Co`/`Company`, upper case | 10 | MATCH |

Totals: 70 MATCH, 60 NO_MATCH, 15 POSSIBLE_MATCH; 75 people, 70 companies.

## How it is used

- `python evaluate_matcher.py` (or Part 3 of the notebook) compares a name-only search with the
  identity matcher in `entity_search.identity_label()` and saves
  `outputs/entity_matcher_results.csv` and `outputs/entity_01_matcher_confusion.png`.
- `python main.py`, option 1, searches this file as its database.

## Limitations

- The labels and the matching rules were written by the same people, so scores on this set are
  optimistic. The "hard" rows exist to show where the rules break.
- Real watch-list data has transliterations, partial dates, missing fields and errors that this
  set only imitates.
- Risk categories and confidence values are random, so they say nothing about real risk.
