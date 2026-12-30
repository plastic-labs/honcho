"""Read Granola meeting notes as Honcho ingest records.

`mapping` turns Granola's notes into ingest records, `client` reads Granola's
public API, and `export` reads the notes a key can see and hands their
records, a meeting series at a time, to a sink: JSONL files, or the ingest
API. `follow` polls for notes that changed.
"""
