"""Read Linear teams' issues and comments as Honcho ingest records.

`mapping` turns Linear's GraphQL objects into ingest records, `client` reads
Linear's GraphQL API, and `export` walks each team's issues and their comments
and hands its records, oldest first, to a sink: JSONL files, or the ingest API.
"""
