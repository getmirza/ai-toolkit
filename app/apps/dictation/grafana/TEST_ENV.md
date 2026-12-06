# Keyboard quality: TEST environment (uln)

Test only. Production is not touched and telemetry is not enabled there.

## Status

| Step | State |
|---|---|
| 1. Rybbit test site and ingest key | BLOCKED. Needs an org admin login for "Appear At". Site id: none yet. |
| 2. Test container, scrape job, Grafana datasource and dashboard | Done (see below). Rybbit forwarding skipped: no RYBBIT_* config. |
| 3a. Replay of Android fixtures | Done: 17 delivered posts, all 204. |
| 3b. Rybbit event counts | Not verified (step 1 blocked). |
| 3c. Rybbit funnel | Not created (step 1 blocked). |
| 3d. Dashboard panels return numbers | Done (Prometheus queries). |
| 3e. Negative tests | Done: 422, 401, 422. |
| 3f. Logs free of payload values | Done. |

## Container

- Name: `ai-toolkit-quality-test`, image `ai-toolkit-qt-test:feature-keyboard-quality-telemetry`.
- Built from commit 5074286 of this branch. One line of the copy used for the build was changed (uv installed with pip, because ghcr.io denied the uv base image). Nothing else in the code was changed.
- Serves only the dictation router under `/api/ai/v1` plus `/metrics`. No Mongo, Redis or workers.
- Networks: `monitoring` (Prometheus scrape) and `rybbit_rybbit-net`. No published ports. Not on traefik-net.
- Auth: a test-only override (`/opt/projects/lab/keyboard-quality-test/wrapper/serve.py`). A Bearer token equal to `secrets/test-token.txt` is accepted as a test user; anything else gets 401. Real USSO is not exercised.
- Files on uln (mode 600 for secrets): `/opt/projects/lab/keyboard-quality-test/qt-test.env`, `secrets/test-token.txt`.

Start:
```
docker run -d --name ai-toolkit-quality-test --network monitoring --env-file /opt/projects/lab/keyboard-quality-test/qt-test.env \
  -v /opt/projects/lab/keyboard-quality-test/wrapper:/qt-test:ro \
  -v /opt/projects/lab/keyboard-quality-test/secrets/test-token.txt:/run/secrets/test-token:ro \
  ai-toolkit-qt-test:feature-keyboard-quality-telemetry python -m uvicorn serve:app --host 0.0.0.0 --port 8000 --app-dir /qt-test
docker network connect rybbit_rybbit-net ai-toolkit-quality-test
```

Stop: `docker stop ai-toolkit-quality-test` (no restart policy is set).

## Turning telemetry off

- Container: `docker stop ai-toolkit-quality-test`, or set `QUALITY_TELEMETRY_ENABLED=false` in `qt-test.env` and recreate.
- Backend flag: `QUALITY_TELEMETRY_ENABLED` (off by default in code).
- Consent is a client setting in the keyboard app; the backend answers `disabled` when the flag is off.

## Funnel definition (Rybbit, intended, not created)

Stages are custom events `voice_start`, `voice_result`, `voice_insert`, ... with `anonymous_id` = the dictation turn id. Whether Rybbit chains them as one visitor is not verified. If it cannot, compute the funnel from the Prometheus counters `mirza_toolkit_keyboard_voice_stage_total` by stage.

## Rollback

- Prometheus: restore `/opt/projects/monitoring/grafana/prometheus.yml.bak-20261206-keyboard-qt`, then `docker kill -s HUP prometheus`. The job is `keyboard-quality-test`.
- Grafana datasource: delete `/opt/projects/monitoring/grafana/provisioning/datasources/prometheus.yml`.
- Grafana dashboard: delete `/opt/projects/monitoring/grafana/provisioning/dashboards/keyboard-quality.yml` and `/opt/projects/monitoring/grafana/dashboards/keyboard-quality/`.
- Then `docker restart grafana`. Full backup of the Grafana config before the change: `/opt/projects/monitoring/grafana/backup-20261206-keyboard-qt-grafana.tgz`.

## Open items

- Owner must create the Rybbit site and an ingest-scoped key in the Rybbit UI (org "Appear At", site type mobile, session replay and autocapture off, ingest:write scope). Put the key in a mode-600 env file on uln and set `RYBBIT_URL`, `RYBBIT_API_KEY`, `RYBBIT_QUALITY_SITE_ID`, then recreate the container.
- Dashboard queries do not filter by job. Production does not expose these counters today, but filter by `job="keyboard-quality-test"` before enabling production.
