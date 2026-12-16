# Findings

Results that may go into the thesis, newest last. Copy to `docs/findings.md`.

`docs/decision_log.md` records what was changed and why. This file records
what the results show. Write each claim as a thesis sentence, so that it can
be moved into the text with light editing.

Rules:

- Name the run. A finding without a `run_id` from a clean working tree is a
  preview and does not go into the thesis.
- Match the wording to the evidence: "the data show" for a measurement, "the
  results indicate" for an association, "may be explained by" for an
  explanation that has not been tested.
- Point to the figure or table that shows it. Every number in the thesis comes
  from a saved result, not from memory.
- Note the target section, so that the findings can be sorted by chapter
  later.

Entry format:

```
## <date>, <phase/task>: <one-line title>

**Finding:** one to three thesis-ready sentences.
**Evidence:** run_id, commit, figure or table path.
**Strength:** measurement | association | interpretation.
**Thesis section:** e.g. Results: baseline; Discussion: drift.
**Open questions:** what would confirm or change it.
```

---

## Limitations to report

Collect them here as they come up, so that the Discussion chapter does not
depend on memory.

- Heat capacity is used as a proxy for electrical capacity (D1).
- Coverage of Fingrid dataset 371 is not documented. Fingrid was asked on
  <date> (D1).
- Fingrid does not document the publication delay of dataset 371, and later
  corrections cannot be seen in a historical download (B1).
- Before 1 October 2025 the four quarters of an hour share one price.
- The MLP is not tuned (A7).
- LASSO uses a single `LassoLarsIC` fit instead of the two-step procedure of
  Lago et al. (2021) (A6).
- Phases B, C and D choose on the same validation months, so the development
  results are optimistic (E1).

---

## Entries
