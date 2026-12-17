# Feedback datasets

`python -m eval.curate export --collection <name>` writes `feedback-<name>.json` here: the
reviewed eval cases of one collection, in the schema of `../baseline_dataset.json`.

Everything in this directory except this README is gitignored. The files hold real user
questions and excerpts of your documents, so they are written owner-only (`0600`), stay on
the machine that captured them, and CI never gates on them.

Curated cases are kept in the feedback store's `eval_cases` table and are **not** subject to
`feedback.retention_days`: promoting a query is an explicit decision to keep that frozen
snapshot.

- `python -m eval.curate retire <case_id>` only drops a case from future exports; its question
  and excerpts stay in the store.
- `python -m eval.curate delete <case_id>` (or `delete --all-retired --yes`) removes the case's
  own copy from the store, overwriting the deleted content. It then needs a checkpoint, which
  copies the write-ahead log into the database file and empties it. Another connection that is
  reading the store at that moment (the engine, with capture on) blocks the checkpoint: `delete`
  then exits 3 and says so. Stop the engine and run `python -m eval.curate checkpoint` to
  finish it.
- The case's **source query** keeps the same question and excerpts until retention
  (`feedback.retention_days`) deletes that row; `delete` prints the command that removes it
  now: `python -m eval.curate purge <query_id>` (the query and its feedback, overwritten the
  same way, with the same exit 3). Retention deletes the same way too; when a reader blocks its
  checkpoint, the engine logs a warning and the next retention pass finishes it.
- With `feedback.retention_days: 0` the engine never runs this full checkpoint, so after an
  exit 3 `python -m eval.curate checkpoint` is the only way to finish a `delete` or `purge`.
- The store overwrites every piece of space it frees, including the earlier copy of a row that
  an update moved (an answer being filled in, a rating comment changed). This costs extra
  writes. A store created before this was in place is rebuilt once (`VACUUM`) the first time
  it is opened afterwards, which removes copies left from that time; if another process holds
  the write lock then, the engine logs a warning and the next open retries.
- Neither touches files already exported here: re-export the collection, or delete its
  `feedback-<collection>.json`, to drop a case from an existing export.
