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
   - Asked with chat history, or limited to one document (`document_id`): add
     `--question "..."` with a self-contained rewrite. Eval replays the question without either.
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

### Answer quality (LLM judge)

Grading runs only when you ask for it, never on live requests, and uses the LLM configured
under `llm` (with a paid API, every grade is a billed call). `judge.max_per_run`
(`config/defaults.yaml`, default 50) caps the answers one run grades.

- `python -m eval.curate judge [--limit N] [--collection C] [--since DAYS] [--rejudge]` reports
  how many captured answers it would grade and with which model, and exits 1. Add `--yes` to
  grade them: the newest answered queries first, each scored 1-5 for **faithfulness** (claims
  supported by the stored source excerpts) and **answer relevancy** with the rubric
  `prompts/judge.yaml`, reported in [0, 1]. A reply that is not a valid score is counted as
  unparsed, never guessed. Queries without a stored answer (`feedback.store_answer: false`) are
  skipped. Scores are kept with their query (purge and retention remove them) and appear in
  `curate stats` and the admin console's Curation tab.
- `python -m eval.run_eval --include-generation` generates an answer for each non-negative
  sample (at most `judge.max_per_run`, two LLM calls each) and grades it against the retrieved
  passages; the results file carries `generation.faithfulness`, `generation.answer_relevancy`
  and the counts.
- The judge sees excerpts (`feedback.excerpt_chars`), not whole chunks, and its quality depends
  on the model: a small local model such as `llama3.2` is lenient on unsupported claims, while
  `gpt-oss:20b` scored a contradicting answer 0 in the same check.

Re-review the cases of a collection after re-ingesting it: passages that changed no longer
match their frozen contexts, and live-collection recall drops.
