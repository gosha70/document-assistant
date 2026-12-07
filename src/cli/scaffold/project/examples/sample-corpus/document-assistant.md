# Document Assistant scaffold

The `document-assistant scaffold` command generates a runnable FastAPI service around the
document-assistant RAG engine. The generated service exposes an OpenAPI schema, ships a
Python client generated from that schema, a smoke test, a Dockerfile and a docker compose
setup.

Every answer the service returns cites its sources. Each source carries a document id, a
chunk id, a relevance score from the reranker and a short snippet of the cited text.

Documents are ingested asynchronously: an upload returns a job id at once, and the client
polls the job until it succeeds or fails. Queries are stateless: the client sends the
conversation history it wants the answer to consider.
