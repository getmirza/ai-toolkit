"""Aggregate field sessions. All rates are percentages, missing evidence is null."""

# ruff: file-ignore[ambiguous-unicode-character-string]
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from math import sqrt

DIMENSIONS = (
    "app_version",
    "language",
    "device",
    "os_major",
    "context",
    "model",
    "network_type",
)
# feature, individual severity, confidence in the signal, testable lead, next check
RULES = {
    "auto_reversed": (
        "auto",
        "high",
        "high",
        "ممکن است اصلاح ناخواسته باشد",
        "آستانه‌ی اصلاح را در ورودی ساختاریافته بررسی کنید",
    ),
    "swipe_failed": (
        "swipe",
        "high",
        "medium",
        "ممکن است مسیر به نتیجه نرسیده باشد",
        "نرخ درج را بین زبان‌ها مقایسه کنید",
    ),
    "swipe_corrected": (
        "swipe",
        "medium",
        "medium",
        "احتمال ضعف در رتبه‌بندی",
        "انتخاب گزینه‌ی دوم را در آزمون کنترل‌شده بسنجید",
    ),
    "swipe_deleted": (
        "swipe",
        "medium",
        "medium",
        "احتمال درج واژه‌ی نامناسب",
        "حذف فوری را به تفکیک زبان بررسی کنید",
    ),
    "swipe_retry": (
        "swipe",
        "medium",
        "low",
        "احتمال تلاش مجدد",
        "تکرار پس از عدم درج را بازتولید کنید",
    ),
    "swipe_manual": (
        "swipe",
        "medium",
        "medium",
        "احتمال جبران با تایپ",
        "نرخ بازگشت را بین نسخه‌ها بسنجید",
    ),
    "voice_failed": (
        "voice",
        "high",
        "high",
        "احتمال اختلال در تشخیص",
        "مسیر دیکته را با قطع ارتباط آزمایش کنید",
    ),
    "voice_cancel": (
        "voice",
        "low",
        "low",
        "انصراف می‌تواند عمدی باشد",
        "زمان انتظار را با نسخه‌ی قبل مقایسه کنید",
    ),
    "voice_manual": (
        "voice",
        "medium",
        "medium",
        "احتمال جبران دیکته با تایپ",
        "بازگشت به تایپ را بعد از شکست بازتولید کنید",
    ),
    "voice_retry": (
        "voice",
        "medium",
        "low",
        "احتمال تکرار ناخواسته",
        "پایان ضبط و شروع مجدد را آزمایش کنید",
    ),
    "del_after_voice": (
        "voice",
        "medium",
        "medium",
        "احتمال نیاز به اصلاح دیکته",
        "کیفیت تشخیص را با نمونه‌ی آزمایشگاهی بسنجید",
    ),
    "del_after_suggest": (
        "suggest",
        "medium",
        "medium",
        "احتمال پیشنهاد نامناسب",
        "دقت گزینه‌ی اول را ارزیابی کنید",
    ),
    "suggest_missing": (
        "suggest",
        "low",
        "low",
        "احتمال کمبود پوشش واژگان",
        "پوشش پیشنهاد را بین زبان‌ها بسنجید",
    ),
    "delete_bursts": (
        "typing",
        "medium",
        "low",
        "احتمال اصلاح پی‌درپی",
        "حذف متوالی را بین دستگاه‌ها مقایسه کنید",
    ),
    "rewrites": (
        "typing",
        "medium",
        "medium",
        "احتمال بازنویسی جبرانی",
        "تفاوت چیدمان‌ها را آزمایش کنید",
    ),
    "quick_fixes": (
        "typing",
        "low",
        "medium",
        "احتمال لمس اشتباه",
        "اندازه‌ی کلیدها را در گوشی کوچک بسنجید",
    ),
    "long_pauses": (
        "typing",
        "low",
        "low",
        "مکث می‌تواند طبیعی باشد",
        "مکث را در کنار زمان پردازش بررسی کنید",
    ),
    "voice_slow": (
        "voice",
        "medium",
        "low",
        "زمان ضبط ممکن است طولانی باشد",
        "زمان ضبط را از زمان پاسخ جدا اندازه بگیرید",
    ),
}


def pct(n: float, d: int) -> float | None:
    """Undefined and inconsistent denominators have no rate."""
    return round(100 * n / d, 2) if d and n <= d else None


def action_points(action: dict) -> int:
    """Provisional compensation evidence, independent of severity and raw effort."""
    kind = action["kind"]
    if kind == "auto_undo":
        return 3
    if kind in {"rewrite", "swipe_fix"}:
        return 2
    if kind in {"delete", "delete_word"}:
        return 2 if action["source"] in {"auto", "swipe", "voice", "suggest"} else 1
    return 0


class ActionEvidence:
    """Bounded de-identified sample plus complete groups for the selected period."""

    def __init__(self) -> None:
        """One instance per admin query."""
        self.groups = Counter()
        self.sessions = defaultdict(set)
        self.sample = []
        self.number = 0

    def add(self, r: dict) -> None:
        """Read most recently received summaries first."""
        if not r.get("actions"):
            return
        self.number += 1
        for ordinal, action in reversed(list(enumerate(r["actions"], 1))):
            key = (
                action["kind"],
                action["source"],
                action["target"],
                action_points(action),
            )
            self.groups[key] += 1
            self.sessions[key].add(r["session_id"])
            if len(self.sample) < 50:
                self.sample.append({
                    **{
                        k: r.get(k, "unknown")
                        for k in DIMENSIONS
                        if k not in {"model", "network_type"}
                    },
                    **action,
                    "score": key[-1],
                    "window": self.number,
                    "ordinal": ordinal,
                    "date": r["created_at"].date().isoformat(),
                })

    def ranked(self) -> list[dict]:
        """Sort by evidence strength then affected sessions and frequency."""
        groups = [
            {
                "kind": key[0],
                "source": key[1],
                "target": key[2],
                "score": key[3],
                "count": count,
                "points": key[3] * count,
                "sessions": len(self.sessions[key]),
            }
            for key, count in self.groups.items()
        ]
        return sorted(
            groups, key=lambda g: (g["score"], g["sessions"], g["count"]), reverse=True
        )


class Window:
    """Incremental counts and distinct random sessions, without retaining events."""

    def __init__(self) -> None:
        """Start an empty observation period."""
        self.counts = Counter()
        self.affected = defaultdict(set)
        self.sessions = set()
        self.voices = set()
        self.size = 0

    def add(self, r: dict) -> None:
        """Consume one validated summary."""
        self.size += 1
        counts, affected, sessions = self.counts, self.affected, self.sessions
        if r["kind"] == "voice":
            self.voices.add(r["session_id"])
        sid = r["session_id"]
        sessions.add(sid)
        c = Counter({k: v for k, v in r.items() if type(v) is int})
        stages = r.get("stages", [])
        c.update(
            voice_turns=int(r["kind"] == "voice"),
            voice_failed=int("failed" in stages),
            voice_cancel=int("cancel" in stages),
            voice_slow=int((r.get("result_ms") or 0) > 10000),
            voice_timed=int(r.get("result_ms") is not None),
            swipe_failed=max(0, c["swipe_attempts"] - c["swipe_inserted"]),
        )
        c["typing_windows"] = int(r["kind"] == "typing")
        if r.get("actions") is not None:
            c["instrumented"] = 1
            c["observed_chars"] = c["typed_chars"]
            for action in r["actions"]:
                c["action_count"] += 1
                c["action_score"] += action_points(action)
                c["backspaces"] += int(action["kind"] in {"delete", "delete_word"})
                c["corrections"] += int(
                    action["kind"] in {"rewrite", "auto_undo", "swipe_fix"}
                )
                c["switches"] += int(action["kind"] == "switch")
                c["voice_returns"] += int(
                    action["kind"] == "switch"
                    and action["source"] == "voice"
                    and action["target"] == "manual"
                )
        counts.update(c)
        for key in RULES:
            if c[key]:
                affected[key].add(sid)

    def result(self) -> tuple[dict, Counter, dict]:
        """Resolve correlated outcomes after the whole window arrives."""
        counts, affected, sessions = self.counts, self.affected, self.sessions
        n = len(sessions)
        # Count only the strongest signal per session.
        strong = set()
        probable = set()
        for key, (_, _, confidence, _, _) in RULES.items():
            if confidence == "high":
                strong.update(affected[key])
            elif confidence == "medium":
                probable.update(affected[key])
        friction = pct(len(strong) + 0.5 * len(probable - strong), n)
        c = counts
        observed = c["swipe_accepted"] + c["swipe_corrected"] + c["swipe_deleted"]
        metrics = {
            "sessions": n,
            "windows": self.size,
            "effort": round((c["typed_chars"] + c["deleted_chars"]) / n, 2)
            if n
            else None,
            "quality": round(100 - friction, 2) if n else None,
            "friction": friction,
            "swipe_success": pct(c["swipe_accepted"], observed + c["swipe_failed"]),
            "coverage": pct(observed, c["swipe_inserted"]),
            "suggest_accept": pct(c["suggest_picked"], c["suggest_shown"]),
            "auto_reversal": pct(c["auto_reversed"], c["auto_applied"]),
            "voice_fallback": pct(
                len(affected["voice_manual"] & self.voices),
                len(self.voices),
            ),
            "manual_correction": pct(len(affected["rewrites"]), n),
            "swipe_ms": round(c["swipe_ms"] / c["swipe_timed"])
            if c["swipe_timed"]
            else None,
            "voice_ms": round(c["result_ms"] / c["voice_timed"])
            if c["voice_timed"]
            else None,
        }
        metrics["deletes_per_100"] = (
            round(100 * c["backspaces"] / c["observed_chars"], 2)
            if c["observed_chars"]
            else None
        )
        metrics["auto_undos"] = c["auto_reversed"] if c["typing_windows"] else None
        metrics["active_ms"] = c["active_ms"] if c["typing_windows"] else None
        for key in (
            "work_ms",
            "action_count",
            "action_score",
            "backspaces",
            "corrections",
            "switches",
            "voice_returns",
        ):
            metrics[key] = c[key] if c["instrumented"] else None
        return metrics, counts, affected


def interval(k: int, n: int) -> tuple[float, float]:
    """Wilson interval for one group."""
    # Wilson 95% bounds for affected-session prevalence.
    z = 1.96
    center = (k + z * z / 2) / (n + z * z)
    half = z * sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return center - half, center + half


class Comparison:
    """Two equal periods or concurrent release groups."""

    def __init__(
        self,
        now: datetime,
        days: int,
        app_version: str | None = None,
        baseline_version: str | None = None,
        feature: str | None = None,
        **filters: str | None,
    ) -> None:
        """Use half-open windows based on receipt time."""
        self.now = now
        self.days = days
        self.app_version = app_version
        self.baseline_version = baseline_version
        self.feature = feature
        self.filters = filters
        self.options = defaultdict(set)
        self.evidence = ActionEvidence()
        self.current = Window()
        self.previous = Window()
        self.daily = defaultdict(Window)
        self.recent = False

    def extend(self, rows: list[dict]) -> None:
        """Apply filters before counting a batch."""
        now, days, filters = self.now, self.days, self.filters
        app_version, baseline_version = self.app_version, self.baseline_version
        start = now - timedelta(days=days)
        for r in rows:
            for key in DIMENSIONS:
                if key in r and (key != "model" or len(self.options[key]) < 500):
                    self.options[key].add(str(r[key]))
            if any(v and str(r.get(k)) != v for k, v in filters.items()):
                continue
            t = r["created_at"].replace(tzinfo=UTC)
            if start <= t < now and (
                not app_version or r["app_version"] == app_version
            ):
                self.evidence.add(r)
                self.current.add(r)
                self.recent |= t >= now - timedelta(days=1)
                self.daily[t.date()].add(r)
            if baseline_version:
                if start <= t < now and r["app_version"] == baseline_version:
                    self.previous.add(r)
            elif start - timedelta(days=days) <= t < start and (
                not app_version or r["app_version"] == app_version
            ):
                self.previous.add(r)

    def result(self) -> dict:
        """Produce the admin projection without identifiers."""
        metrics, c, a = self.current.result()
        before, _, b = self.previous.result()
        feature = self.feature
        n, m = metrics["sessions"], before["sessions"]
        issues = []
        for code, (group, severity, confidence, hypothesis, action) in RULES.items():
            k, j = len(a[code]), len(b[code])
            if not k or (feature and group != feature):
                continue
            status = "recurring" if j else "observed"
            if min(n, m) >= 30 and k >= 5 and interval(k, n)[0] > interval(j, m)[1]:
                status = "regression" if j else "new"
            issues.append({
                "code": code,
                "feature": group,
                "count": c[code],
                "sessions": k,
                "severity": severity,
                "confidence": confidence,
                "rate": pct(k, n),
                "previous_rate": pct(j, m),
                "status": status,
                "hypothesis": hypothesis,
                "action": action,
            })
        order = ["high", "medium", "low"]
        issues.sort(
            key=lambda i: (
                order.index(i["severity"]),
                order.index(i["confidence"]),
                -i["sessions"],
                -i["count"],
            )
        )

        gaps = self._gaps(metrics, c, a, m)
        if c["typing_windows"] > c["instrumented"]:
            gaps.append(
                f"ثبت جداگانه‌ی اقدام‌ها در {c['instrumented']} از "
                f"{c['typing_windows']} بازه‌ی تایپ فعال بوده است"
            )
        trend = [
            {"date": d.isoformat(), **w.result()[0]}
            for d, w in sorted(self.daily.items())
        ]
        return {
            "action_groups": self.evidence.ranked(),
            "recent_actions": self.evidence.sample,
            "options": {k: sorted(self.options[k]) for k in DIMENSIONS},
            "current": metrics,
            "previous": before,
            "trend": trend,
            "issues": issues,
            "gaps": gaps,
        }

    def _gaps(self, metrics: dict, c: Counter, a: dict, m: int) -> list[str]:
        n = metrics["sessions"]
        gaps = []
        if not n:
            gaps.append("در این بازه داده‌ای دریافت نشد")
        elif not self.recent:
            gaps.append("در شبانه‌روز گذشته داده‌ای نرسید")
        if a["voice_manual"] - self.current.voices:
            gaps.append("بخشی از بازگشت‌ها به تایپ، گزارش دیکته‌ی متناظر ندارند")
        if any(
            c[x] > c[y]
            for x, y in (
                ("suggest_picked", "suggest_shown"),
                ("auto_reversed", "auto_applied"),
                ("swipe_inserted", "swipe_attempts"),
            )
        ):
            gaps.append("تعداد نتیجه‌ها با تعداد تلاش‌ها سازگار نیست")
        if min(n, m) < 30:
            gaps.append("برای تشخیص افت، هر دو گروه باید دست‌کم ۳۰ نشست داشته باشند")
        if c["send_failures"] or c["dropped"]:
            gaps.append(
                f"ارسال ناموفق {c['send_failures']} و گزارش حذف‌شده {c['dropped']}"
            )
        if not c["voice_turns"]:
            gaps.append("دیکته مشاهده نشد")
        if (metrics["coverage"] or 0) < 80:
            gaps.append("پوشش نتیجه‌ی کشیدن انگشت کم یا نامعلوم است")

        return gaps


def analyze(rows: list[dict], now: datetime, days: int, **filters: str | None) -> dict:
    """Analyze an in-memory replay with the same rules as the live cursor."""
    comparison = Comparison(now, days, **filters)
    comparison.extend(rows)
    return comparison.result()
