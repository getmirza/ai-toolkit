# Keyboard route selection (design, 24 Dec 2026)

Status: design only. No dictation code, deployment or release changed. Owner request, 24 Dec 2026:
the keyboard itself must find and choose the best path, for any number of final servers and inner
nodes, decide quickly, and possibly start on several paths and continue on the good one.

## 1. What the data says

Owner phone, one sample each (ms from start). Facts first, then hypotheses.

| Case | Main server 65.108.76.79 | Inner node 87.236.212.205 |
|---|---|---|
| VPN on | total 497 (tls 334) | total 326 |
| VPN off | total 1496 (tcp 1013) | total 273 (tcp 59) |

- Fact: without VPN the main server took 5.5x longer to open than the inner node, in this sample.
- Hypothesis: the 1013 ms tcp step is a lost first SYN. Android's first retransmit timer is 1 s, which matches. One sample; needs the repeated measurement below.
- Fact: with VPN the tcp number is the hop to the VPN, not to the server, so it carries no route information.
- Fact: dictation of 14:42, 30 s of audio, server had confirmed 15 s at stop, the audio was then sent in one piece. This is a mid-session stall, not a connect problem. Race-at-start cannot fix it; resume (slice 1 sequenced frames, then session resume) can.
- Gap: the inner node has no audio relay yet, so it is not a candidate until it has one.

Two failure classes need two mechanisms: (a) slow or lost connect, fixed at selection time; (b) stall during a session, fixed by failover with resume.

## 2. Selection design (in the keyboard)

Route table, not a pair. A signed config from the core (cached on the phone, with a built-in list for when the core is unreachable) lists routes: id, kind (core or edge), url, region, capabilities (realtime relay yes or no), prior weight. Adding a final server or an inner node is a config change, no app release. A route without the realtime capability is never a candidate.

Score per route, per context. Context = network type (wifi, cellular), a hash of the network id that is never sent, and VPN on or off. VPN is context only, never a rule. Keep a short window of connect results per (route, context): time to ready (dns, tcp, tls, first ack), failures, and age. Score = median of recent time-to-ready plus a penalty per recent failure, decayed by age. No data: use the prior.

Decision is instant at press: pick from cached scores, never wait for a probe. Recording starts at once; audio sits in the bounded buffer the session already has until a link is ready.

Re-evaluate on: Android network or VPN transport change, a failed connect, a route score older than 10 minutes. Refresh by the race below, plus at most one handshake-only probe per route per keyboard open, and none on cellular if the route was good in the last 10 minutes. Hysteresis: change the default route only when another is better for 3 results in a row and by more than 30 percent.

## 3. Options compared

| | A. Best by cached score | B. Handshake race | C. Audio on several paths | D. Probe ahead only |
|---|---|---|---|---|
| What | one route, fall back after 1.5 s timeout | open top 2 sockets (second after 300 ms), first ready wins, loser closed before any audio or config | same audio sent on 2 sessions until the first answer, then loser closed | handshake probes on keyboard open |
| Fixes lost SYN | after 1.5 s | in about 300 ms | in about 300 ms | only if probe saw it |
| Fixes stall mid-session | no | no | partly, only in the first seconds | no |
| Mobile data | none extra | about 5 to 8 KB per extra handshake | up to 2 s x 32 KB/s = 64 KB extra per dictation (PCM 16 kHz) | about 5 to 8 KB per probe |
| Battery | none | one extra radio wake only when the first is slow | extra upload, two sockets | extra wakes on every keyboard open |
| Server load | none | extra auth check per race, no session | two full sessions, two provider streams | extra auth check |
| Credit recount | none | none: no config message on the loser, so no session, no lease | server must not bill or persist the loser; the attempt ledger charges max of parts but the provider is paid twice for the window | none |
| VPN | works, tcp ignored | works | works | works |
| Complexity | low | medium, client only (plus relay accepting handshakes) | high, needs server race-loser mode | low |

Reading: B takes most of C's benefit for class (a) at none of its cost, because the loser never carries audio. C only adds value when handshakes succeed but the first audio then stalls on one path. That needs data first, so C is not built now.

## 4. Recommendation

1. Now: A plus B (K = 2, cap 2 for any N), and the score table from section 2. Client only, behind a developer switch, then a small share of users.
2. Next: session resume on the server (follows slice 1), so a stall like 14:42 moves to the other route and sends only the unheard audio.
3. Only if the data shows handshake-ok-then-stall on one route: C, limited to the first 2 s and with a server race-loser mode.
4. Before building: use the developer report to collect 3 days of connect records on both routes, with VPN on and off, to confirm or reject the lost-SYN hypothesis.
5. Before the inner node is a candidate: it needs the audio relay. Deploying it on Mobin shares a host with the payment gateways and needs the owner's approval.

Checked in `realtime.py` (`handle_realtime_session`): before the config message the server does auth, accept and one read-only quota check (`finance.check_quota`). The session, billing lease and recording start only after the config. So a loser closed before its config costs one auth and one quota read, nothing else. Measure that load before raising K above 2.

## 5. One record format

The developer report record of branch `feature/kb-stall-watch` (`link_*` keys) and the production event are the same record. The schema is `app/apps/dictation/stream_quality_events.py`; no second one. Mapping:

| Developer report key | Schema field |
|---|---|
| link_path (live, phone, file) | path (new; the transport mode, not the route) |
| link_open_ms | connect_ms |
| link_recorded_s | audio_s (new) |
| link_unsent_s | unsent_s (new) |
| link_heard_s | heard_s (new) |
| link_wait_ms | finalize_ms |
| link_file_why | failure_reason |
| link_outcome | status |
| (missing) route id | route, edge |
| (missing) dns, tcp, tls steps | dns_ms, tcp_ms, tls_ms (new) |

The developer report keeps the local text line, but builds it from the schema names (no `link_` prefix). Server IP stays in the local report only; telemetry carries the route id, never an address. Change belongs to the keyboard session's branch; this document does not touch it.
