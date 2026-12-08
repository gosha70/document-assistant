# Ingest jobs

An upload to the service returns 202 with a job id. The job moves from queued to running and
then to succeeded, failed or cancelled. A client polls GET /ingest/{job_id} until the job is
finished. A queued job can be cancelled with DELETE; a running job cannot.
