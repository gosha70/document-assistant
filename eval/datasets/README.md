# Feedback datasets

`python -m eval.curate export --collection <name>` writes `feedback-<name>.json` here: the
reviewed eval cases of one collection, in the schema of `../baseline_dataset.json`.

Everything in this directory except this README is gitignored. The files hold real user
questions and excerpts of your documents, so they are written owner-only (`0600`), stay on
the machine that captured them, and CI never gates on them.

Curated cases are kept in the feedback store's `eval_cases` table and are **not** subject to
`feedback.retention_days`: promoting a query is an explicit decision to keep that frozen
snapshot. Remove one with `python -m eval.curate retire <case_id>`.
