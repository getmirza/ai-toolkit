"""Writes keyboard-quality.json (Grafana dashboard for /dictation/quality metrics). Run: python3 build_dashboard.py"""
import json

P = "mirza_toolkit_keyboard_"
W = "[$__range]"
DS = {"type": "prometheus", "uid": "prometheus"}


def inc(metric, sel=""):
    return f"sum by (app_version) (increase({P}{metric}{{keyboard=~\"$keyboard\"{sel}}}{W}))"


def panel(pid, title, exprs, x, y, unit="short", kind="barchart", desc=""):
    return {
        "id": pid, "title": title, "type": kind, "description": desc, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": 12, "h": 8},
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "options": {"xField": "app_version"} if kind == "barchart" else {},
        "targets": [
            {"refId": chr(65 + i), "expr": e, "legendFormat": legend, "instant": True, "format": "table"}
            for i, (legend, e) in enumerate(exprs)
        ],
        "transformations": [{"id": "merge"}] if len(exprs) > 1 else [],
    }


speed = f"{inc('typed_chars_total')} / ({inc('active_ms_total')} / 60000)"
delete_ratio = f"{inc('deleted_chars_total')} / {inc('typed_chars_total')}"
acc = f'{inc("swipe_total", ",event=\"accepted\"")}'
den = " + ".join(inc("swipe_total", f',event="{e}"') for e in ("accepted", "corrected", "deleted"))
swipe_rate = f"({acc}) / ({den})"
swipe_cov = f"({den}) / {inc('swipe_total', ',event=\"inserted\"')}"
v = lambda s: inc("voice_stage_total", f',stage="{s}"')
voice_insert = f'({v("insert")} + {v("insert_edited")}) / {v("start")}'
voice_edit = f'{v("insert_edited")} / ({v("insert")} + {v("insert_edited")})'
voice_unknown = f'{v("end_unknown")} / {v("start")}'
# Corrections per 100 words (owner's goal: zero corrections). A correction is one delete run (any cause) or a swipe
# word swapped for another suggestion; swipe_deleted is not added again (it is also a del_after_swipe run).
# The device sends no word count yet: words are estimated as inserted clusters / 5 (gap, see ../CORRECTIONS.md).
WORD_CLUSTERS = 5
# "a + (b or a * 0)": a version with no swipe (voice keyboard) or no inserts still gets a value.
plus = lambda a, b: f"({a} + ({b} or {a} * 0))"
corrections = plus(inc("delete_cause_total"), inc("swipe_total", ',event="corrected"'))
words = f'({plus(inc("typed_chars_total"), inc("inserted_chars_total", ",source=~\"swipe|voice\""))} / {WORD_CLUSTERS})'
per_100 = lambda e: f"100 * {e} / {words}"
causes = ("letter", "space", "swipe", "suggest", "voice", "paste", "other")
buckets = inc("change_bucket_total").replace("sum by (app_version)", "sum by (bucket)")

dash = {
    "uid": "keyboard-quality", "title": "Keyboard quality (typing, swipe, dictation) - test",
    "schemaVersion": 39, "version": 1, "time": {"from": "now-7d", "to": "now"}, "refresh": "5m",
    "tags": ["keyboard", "telemetry"],
    "templating": {"list": [{
        "name": "keyboard", "type": "custom", "label": "Keyboard", "multi": True, "includeAll": True,
        "query": "full,voice", "current": {"text": "All", "value": "$__all"},
        "allValue": "full|voice",
    }]},
    "panels": [
        panel(1, "Typing speed (chars/min, active time) by version", [("cpm", speed)], 0, 0, "short",
              desc="typed_chars / active minutes. Swipe, paste, voice and long pauses are excluded. Needs enough data per version."),
        panel(2, "Delete ratio by version (deleted / typed)", [("ratio", delete_ratio)], 12, 0, "percentunit"),
        panel(3, "Swipe acceptance rate by version", [("accepted / (accepted+corrected+deleted)", swipe_rate)], 0, 8, "percentunit",
              desc="Only outcomes the keyboard could observe. Read with the coverage panel."),
        panel(4, "Swipe measurement coverage by version", [("observed outcomes / inserted swipes", swipe_cov)], 12, 8, "percentunit"),
        panel(5, "Dictation: inserted / started by version", [("insert rate", voice_insert)], 0, 16, "percentunit"),
        panel(6, "Dictation: inserted after edit share by version", [("edited share", voice_edit)], 12, 16, "percentunit"),
        panel(7, "Dictation: ended without insert or cancel (unknown) / started", [("unknown", voice_unknown)], 0, 24, "percentunit"),
        {**panel(8, "Dictation edit change (percent buckets)", [("count", buckets)], 12, 24, "short"),
         "options": {"xField": "bucket"}},
        panel(10, "Corrections per 100 words by version (estimate)", [("corrections / 100 words", per_100(corrections))], 0, 40, "short",
              desc="Delete runs (any cause) + swipe words swapped for another suggestion, per 100 words. Words = (typed + swipe + voice clusters) / 5 until the keyboard sends a word count. Goal: 0."),
        panel(11, "Corrections per 100 words by cause and version", [(c, per_100(inc("delete_cause_total", f',cause="{c}"'))) for c in causes] + [("swipe_swapped", per_100(inc("swipe_total", ',event="corrected"')))], 12, 40, "short", kind="table",
              desc="Which action came just before the correction. other = no Mirza action within the window (caret moved, old text)."),
        panel(9, "Dictation funnel counts by stage", [(s, v(s)) for s in ("start", "result", "edit_enter", "back_to_typing", "insert", "insert_edited", "cancel", "end_unknown")], 0, 32, "short", kind="table"),
    ],
}
with open("keyboard-quality.json", "w") as f:
    json.dump(dash, f, ensure_ascii=False, indent=1)
print("ok")
