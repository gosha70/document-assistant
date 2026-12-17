# Evaluation Directory

This directory contains evaluation datasets, harnesses, and baseline results for the Document Assistant RAG pipeline.

## Structure

- `baseline_dataset.json` — labeled question/answer/context triples for regression testing
- `baseline_results.json` — baseline retrieval and generation quality metrics (Phase 1)
- `thresholds.yaml` — threshold gate for the baseline dataset (`run_eval --check-thresholds`)
- `curate.py` — turns captured queries and user ratings into eval cases (see below)
- `feedback_thresholds.yaml` — threshold gate template for exported feedback datasets
- `datasets/` — exported feedback datasets (gitignored; see `datasets/README.md`)

## Threshold gate

`python -m eval.run_eval --check-thresholds [--thresholds-file FILE]` applies these rules in
order; the first that applies decides:

| Result | When | Exit |
|---|---|---|
| `NO_THRESHOLDS` | the file is empty or has no `retrieval` thresholds | 1 |
| `INVALID` | a threshold is not a number | 1 |
| `UNAVAILABLE` | a configured metric is not reported for this dataset, whatever its threshold (even `0.0`) | 1 |
| `INACTIVE` | every threshold is `0.0` | 0 |
| `PASS` / `FAIL` | each metric compared with its threshold | 0 / 1 |

The results file records the outcome as `gate` (`pass`, `fail` or `inactive`). Both shipped
threshold files are all `0.0`, so they report `INACTIVE` until you raise them.

`negative_rejection_rate` measures **distractor avoidance**: a negative sample counts as
rejected when none of its distractor passages is in the top k. It does not measure whether
the system recognises that a question cannot be answered. A negative sample without
distractors is refused when the dataset is loaded.

## Feedback loop

With `feedback.enabled: true` (`config/defaults.yaml`), the engine records each `/chat` and
`/chat/stream` query and its outcome, and the chat UI lets users rate answers. To turn that
into regression cases, use the steps below, or the **Curation** tab of the admin console
(`/static/admin.html`), which runs the same rules through `/admin/curation/*` and needs auth
with an admin token. Permanent `delete`, `purge` and `checkpoint` are CLI only.

1. **Look at the signal**: `python -m eval.curate stats` (outcomes, thumbs-up rate,
   no-source, corrective-retrieval and verification-failure rates), then
   `python -m eval.curate list --rating down` and `python -m eval.curate show <query_id>`.
2. **Promote** what is worth keeping:
   - 👍 answer: `curate promote <query_id> [--sources 1,3]` keeps the cited passages as the
     expected contexts (optionally only some of them).
   - 👎 answer: either `--context-file correct.txt` (the passage that should have been
     cited) or `--distractors` (the cited passages do not answer it; a negative case).
   - Asked with chat history: add `--question "..."` with a self-contained rewrite.
   - Not useful: `curate reject <query_id>`.
3. **Re-review** when a user changes a rating on a promoted query: the case moves to
   `needs_review` and is left out of exports. `curate cases --status needs_review`, then
   `curate review <case_id> --accept | --retire | --sources ... | --context-file ... | --distractors`.
   `--accept` keeps the content, so it is refused when the new rating contradicts the case
   (a 👎 on a positive case, a 👍 on a negative one): relabel or retire instead.
   Review works from the frozen snapshot, so it still works after retention has purged the
   original query. `retire` keeps the case in the store; `curate delete <case_id>` (or
   `delete --all-retired --yes`) removes the case's copy (exit 3 if the engine was reading the
   store: stop it and run `curate checkpoint`). Its source query keeps the same text until
   retention removes it, or until `curate purge <query_id>` does; see `datasets/README.md`.
4. **Export** one collection: `curate export --collection <name>`. Export refuses cases with
   unknown or mixed collection-embedding provenance unless you pass
   `--allow-unknown-provenance` / `--allow-mixed-provenance`.
5. **Gate** on it:
   `python -m eval.run_eval --dataset eval/datasets/feedback-<name>.json --collection <name> --thresholds-file eval/feedback_thresholds.yaml --check-thresholds`.
   `run_eval` refuses a dataset exported for a different collection. Without `--collection`
   it builds an ephemeral collection from the dataset's own contexts, in a temporary
   directory that is removed after the run.

Re-review the cases of a collection after re-ingesting it: passages that changed no longer
match their frozen contexts, and live-collection recall drops.
