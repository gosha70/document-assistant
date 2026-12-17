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
- Overwriting deleted content costs extra writes, so only these deletes do it. An updated
  rating comment is not overwritten: the old comment can stay in unused space in the file
  until SQLite reuses it.
- Neither touches files already exported here: re-export the collection, or delete its
  `feedback-<collection>.json`, to drop a case from an existing export.
