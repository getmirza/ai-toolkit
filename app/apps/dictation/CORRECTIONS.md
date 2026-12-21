# Keyboard corrections: signals, index, gaps

Goal (owner, 21 Azar 1405): every delete, every correction and every switch of input method is a wrong step.
Logging exists so that the person needs zero corrections. Second goal: fewest taps and very accurate suggestions.
Counts and categories only; never text (see `mirza-flow/keyboard/QUALITY_TELEMETRY.md`).

## Correction signals the keyboards send today (mirza-flow `main`, schema 1)

| Signal | Field | Prometheus | Meaning |
|---|---|---|---|
| Delete after swipe | `swipe_deleted`, `del_after_swipe` | `swipe_total{event="deleted"}`, `delete_cause_total{cause="swipe"}` | first backspace removed the swiped word (5 s / 3 keys) |
| Other suggestion picked after swipe | `swipe_corrected` | `swipe_total{event="corrected"}` | swiped word swapped |
| Delete after dictation | `del_after_voice` | `delete_cause_total{cause="voice"}` | delete run right after a dictation insert |
| Dictation edited before insert | voice `insert_edited`, `change_pct_bucket` | `voice_stage_total`, `change_bucket_total` | Mirza editor only |
| Delete after suggestion | `del_after_suggest` | `delete_cause_total{cause="suggest"}` | delete run right after a suggestion pick |
| Delete after letter / space / paste / other | `del_after_letter`, `_space`, `_paste`, `_other` | `delete_cause_total{cause=...}` | one count per delete run |
| Quick one-letter fix | `quick_fixes` | `typing_event_total{event="quick_fix"}` (new) | delete then one letter at once |
| Suggestion picks | `suggest_picked` | `typing_event_total{event="suggest_picked"}` (new) | context for `del_after_suggest` |
| Rewrite | `rewrites` | none | delete run then retype within 3 s |

## Index: corrections per 100 words, by app version

`corrections = sum(delete_cause_total) + swipe_total{event="corrected"}`
(`swipe_deleted` is not added: the same delete is already a `del_after_swipe` run.)

`words ≈ (typed_chars + inserted_chars{source=~"swipe|voice"}) / 5` (estimate, see gap 1).

`index = 100 * corrections / words`. Grafana panel 10 (total) and 11 (by cause), dashboard `keyboard-quality`.
Goal: 0. Compare versions only with enough words per version.

## Gaps (defects to fix)

1. No word count. The device sends clusters, not words; the index uses clusters / 5. Fix: a `words` counter on the
   device (word committed by space, punctuation, swipe, suggestion or dictation).
2. No input-method switch event. The globe key, `switchToPreviousInputMethod` and the system picker
   (`showInputMethodPicker`) are not counted, so "switched away from Mirza" is invisible.
3. Autocorrect and suggestion bar: `suggest_shown`, `suggest_missing`, `auto_applied`, `auto_reversed` exist only on
   the unmerged branch `feature/product-intelligence-android` (schema 3). On `main` there is no "suggestion shown but
   not used" and no "autocorrect undone".
4. A fix far from the caret (tap into an old word, then delete) is only `del_after_other`; its cause is unknown.
5. Dictation fixed in a host app after the insert window is not linked to the dictation turn.
6. Data needs the user's consent switch and sign-in (the device build flag is on by default on `main`). The server
   drops everything unless `QUALITY_TELEMETRY_ENABLED=true` (default false); whether it is on in production was not
   checked here. With intake off the index has no data. Turning it on is the owner's decision.
