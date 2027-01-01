"""Admin e-mails (malrec.notify), without a database or a mail server."""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pytest

from malrec import notify
from malrec.config import settings


@pytest.fixture()
def mailer(monkeypatch):
    cfg = settings()
    monkeypatch.setattr(cfg, "smtp_host", "mail.example.org")
    monkeypatch.setattr(cfg, "smtp_user", "malrec@example.org")
    monkeypatch.setattr(cfg, "smtp_password", "x")
    monkeypatch.setattr(cfg, "admin_email", "admin@example.org")
    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("mail.example.org", 587)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self, context):
            pass

        def login(self, user, password):
            assert user == "malrec@example.org"

        def send_message(self, msg):
            sent.append(msg)
    monkeypatch.setattr(notify.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(notify, "_record", lambda *a, **k: None)
    monkeypatch.setattr(notify, "admin_lang", lambda: "de")
    return sent


def test_render_escapes_text_and_renders_links_only_from_the_link_type():
    page, text = notify.render("en", "A <b>title</b>", "lead & more", [
        {"h": "Rows", "rows": [("plain", '<a href="https://evil.example">x</a>'),
                               ("link", notify.Link("https://myanimelist.net/profile/x"))]},
        {"pre": "Traceback <script>"}])
    assert "&lt;b&gt;title&lt;/b&gt;" in page and "<b>title</b>" not in page
    assert '<a href="https://evil.example">' not in page          # a value, not markup
    assert '<a href="https://myanimelist.net/profile/x"' in page
    assert "&lt;script&gt;" in page
    assert "https://myanimelist.net/profile/x" in text and "<" not in text.split("\n")[0][:1]


def test_mails_look_like_the_app():
    """The mails kept a look the app had long dropped (2026-12-26)."""
    css = (Path(__file__).parents[1] / "app/src/styles.css").read_text()
    light = css[css.index(":root {"):css.index("@media (prefers-color-scheme: dark)")]
    dark = css[css.index('  :root:not([data-theme="light"]) {'):]
    for mail, app in ((notify.LIGHT, light), (notify.DARK, dark[:dark.index("}")])):
        assert mail == {k: re.search(rf"--{k}: (#\w+);", app)[1] for k in mail}
    page, _ = notify.render("de", "T", "L", [{"h": "H", "rows": [("a", "b")], "p": ["p"], "pre": "x"}],
                            tone="bad", badge="B", button=("https://malrec.example", "O"))
    inline = page[page.index("<body"):]
    assert "gradient" not in page and set(re.findall(r"#[0-9a-f]{6}", inline)) <= set(
        notify.LIGHT.values())
    # every colour has the class that turns it dark
    for name in re.findall(r"[cbl]-([a-z0-9-]+)(?=[ \"])", " ".join(
            re.findall(r'class="([^"]*)"', inline))):
        assert name in notify.DARK


def test_a_mail_is_html_with_a_text_part_and_the_logo_inline(mailer):
    page, text = notify.render("de", "Titel", "Einleitung", [])
    assert notify.send("Betreff", page, text) is None
    msg = mailer[0]
    assert msg["Subject"] == "[malrec] Betreff" and msg["To"] == "admin@example.org"
    from email.utils import parsedate_to_datetime
    sent_at = parsedate_to_datetime(msg["Date"])           # clients show 1970 without it
    assert abs((sent_at - dt.datetime.now(dt.UTC)).total_seconds()) < 60
    kinds = [p.get_content_type() for p in msg.walk()]
    # related around the text/HTML choice and the inline logo - nesting the
    # logo inside the HTML alternative made some clients show plain text only
    assert kinds == ["multipart/related", "multipart/alternative", "text/plain", "text/html",
                     "image/png"]
    assert msg.get_param("type") == "multipart/alternative"
    assert next(p for p in msg.walk() if p.get_content_type() == "image/png"
                )["Content-Disposition"].startswith("inline")
    assert any(p.get("Content-ID") == "<malrec-logo>" for p in msg.walk())


def test_nothing_is_sent_when_not_configured(monkeypatch):
    monkeypatch.setattr(settings(), "smtp_host", "")
    assert notify.send("x", "<p>x</p>", "x") == "notifications are not configured"
    assert notify.pending_signup(1) is False


def test_task_failures_are_bundled(mailer, monkeypatch):
    now = dt.datetime.now(dt.UTC)
    state = {"last": None, "rows": [{"kind": "rebuild", "username": "u", "error": "Boom",
                                     "finished_at": now, "attempts": 1}]}
    monkeypatch.setattr(notify, "scalar", lambda sql, p=None: state["last"])
    monkeypatch.setattr(notify, "query", lambda sql, p=None: state["rows"])
    import malrec.tasks
    monkeypatch.setattr(malrec.tasks, "status", lambda: {"queued": 0, "running": 0,
                                                         "failed_24h": 1})
    assert notify.task_failures() is True                       # the first: at once
    assert "fehlgeschlagen" in mailer[-1]["Subject"]
    state["last"] = now - dt.timedelta(minutes=5)
    assert notify.task_failures() is False                      # within 30 min: waits
    state["last"] = now - dt.timedelta(minutes=31)
    assert notify.task_failures() is True                       # then the bundle
    state["rows"] = []
    state["last"] = now - dt.timedelta(hours=2)
    assert notify.task_failures() is False                      # nothing new: no mail
    assert len(mailer) == 2


def test_nightly_mails_only_on_errors(mailer):
    assert notify.nightly([{"user": "a", "changed": False}]) is False
    assert notify.nightly([{"user": "a", "error": "MalApiError: 404"}]) is True
    assert "Listen-Abgleich" in mailer[-1]["Subject"]


def _plain(msg) -> str:
    return next(p for p in msg.walk() if p.get_content_type() == "text/plain"
                ).get_payload(decode=True).decode()


FIT = {"candidate": 22, "users": 18284, "left_out": 775, "passed": True, "activated": 22,
       "reason": "exam_passed",
       "exam": {"users": 640, "before": 0.5351, "after": 0.5362, "delta": 0.0011, "se": 0.001},
       "lists": {"users": 410, "before": 0.283, "after": 0.287, "delta": 0.004, "se": 0.005},
       "gate": {"before": 0.762, "after": 0.765},
       "prospective": {"pairs": 175, "status": "passed", "rho_before": 0.277, "rho_after": 0.284}}


def test_monthly_names_the_model_that_went_live_and_what_it_was_examined_on(mailer, monkeypatch):
    monkeypatch.setattr(notify, "scalar", lambda *a, **k: 22)
    assert notify.monthly(FIT, "rebuilt a\nrebuilt b\nrebuild of c FAILED (continuing)") is True
    text = _plain(mailer[-1])
    assert "#22" in mailer[-1]["Subject"] and "#22 · 18284 Listen (775 neue" in text
    assert "410 Listen · 28.3 % → 28.7 %" in text and "+0.4, ±0.5 Punkte" in text
    assert "nicht schlechter als das bisherige" in text and "175 Bewertungen" in text
    assert "2 neu berechnet, 1 fehlgeschlagen" in text
    # refused: the live one's number, nobody rebuilt
    monkeypatch.setattr(notify, "scalar", lambda *a, **k: 21)
    refused = {k: v for k, v in FIT.items() if k != "activated"} | {
        "passed": False, "reason": "lists_worse", "kept": 21,
        "prospective": {"pairs": 12, "status": "waiting", "note": "12 of 20"}}
    assert notify.monthly(refused) is True
    text = _plain(mailer[-1])
    assert "#21 bleibt" in mailer[-1]["Subject"] and "erst 12 von 20" in text
    assert "weniger von dem gezeigt" in text and "neu berechnet," not in text


def test_every_reason_of_the_refit_has_its_words():
    import re
    from pathlib import Path
    src = (Path(notify.__file__).parent / "recsys/refit.py").read_text()
    codes = set(re.findall(r'(?:True|False), "([a-z_]+)"', src)) - {"reason"} | {"first"}
    assert len(codes) == 9
    for lang in ("de", "en"):
        assert {k.rsplit(".", 1)[1] for k in notify.STRINGS[lang]
                if k.startswith("monthly.reason.")} == codes


def test_a_failed_monthly_run_says_that_it_tries_again(mailer):
    assert notify.job_failed("monthly", "Killed") is True
    assert "in der nächsten Nacht erneut" in _plain(mailer[-1])
    assert notify.job_failed("monthly_again", "reading") is True
    assert "beginnt gerade von vorn" in _plain(mailer[-1])
    assert notify.job_failed("backup", "disk full") is True
    assert "erneut" not in _plain(mailer[-1])


@pytest.mark.parametrize("line, shown", [
    ('anilist refreshed: {"scope":"all","due":123,"fetched":120}',
     "120 von 123 fälligen Titeln aktualisiert"),
    ("anilist refresh FAILED (non-fatal)", "Aktualisierung fehlgeschlagen"),
])
def test_monthly_reports_the_anilist_refresh_from_the_log(mailer, monkeypatch, line, shown):
    monkeypatch.setattr(notify, "scalar", lambda *a, **k: 7)
    log = f"=== monthly refresh ===\n{line}\nthe candidate was refused; users unchanged\n"
    assert notify.monthly({"candidate": 8, "passed": False, "reason": "exam_worse", "kept": 7}, log) is True
    assert shown in _plain(mailer[-1])


def test_weekly_reports_the_anilist_refresh(mailer, monkeypatch):
    monkeypatch.setattr(notify, "query", lambda *a, **k: [
        {"mal_username": "a", "n": 2, "top": ["X", "Y"], "season": 31}])
    assert notify.weekly({"catalog": 9000, "related": 2, "anilist": 340}) is True
    text = _plain(mailer[-1])
    assert "AniList aktualisiert" in text and "340" in text
    assert "Aktuelle Season: 31 Titel" in text
