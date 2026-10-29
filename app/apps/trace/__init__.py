"""
Per-request event log: one line per real step, kept 14 days.

Small pieces that compose:
  * ``emit`` / ``POST /trace/events`` write events (never block a request).
  * ``resolve`` turns any handle (trace id, 8-char ref, task uid, message
    URI, purchase uid, case number) into trace ids.
  * ``render`` turns events into plain text, one event per line.
  * ``GET /trace/{id}`` and ``GET /trace/resolve`` expose the above.

Events carry references (``kind:value``), never user content.
"""
