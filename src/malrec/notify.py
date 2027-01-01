"""Admin notifications by e-mail.

The admin (ADMIN_EMAIL) hears about what needs a hand or a glance:

  pending       an account is waiting for approval (sent at sign-in)
  failures      background tasks failed - bundled: the first failure is
                mailed at once, later ones at most every 30 minutes
  monthly       the monthly population refresh ran: new model or kept, with
                the gate's numbers
  weekly        the weekly "coming soon" refresh ran
  job_failed    a scheduled job (backup, nightly list sync, the monthly or
                weekly run) failed

Mails are in the admin account's app language (German or English), styled
like the app, with a plain-text alternative. Off unless SMTP_HOST and
ADMIN_EMAIL are set; sending never raises into the caller - a mail problem
must not fail a sign-in or a job. Every mail is recorded in the
`notification` table, which also keeps the same event from being mailed
twice.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import logging
import smtplib
import ssl
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr, formatdate, make_msgid
from importlib import resources

from .config import settings
from .db import execute, one, query, scalar

log = logging.getLogger(__name__)

FAILURE_EVERY = dt.timedelta(minutes=30)


class Link:
    """A row value rendered as a link (everything else is escaped text)."""
    def __init__(self, url: str, label: str | None = None):
        self.url, self.label = url, label or url

    def __str__(self) -> str:
        return self.label

# the app's colours (app/src/styles.css, :root and its dark set), as literals: mail
# clients know no variables. tests/test_notify.py compares the two.
LIGHT = {"bg": "#eef0f3", "surface": "#ffffff", "surface-2": "#f5f6f8", "line": "#d5d9e0",
         "line-soft": "#e4e7ec", "text": "#1b1f27", "muted": "#4b5260", "accent": "#1f4fa8",
         "on-accent": "#ffffff", "good": "#1d7a4f", "warn": "#a35a12", "bad": "#b42335"}
DARK = {"bg": "#121418", "surface": "#1b1e24", "surface-2": "#20242b", "line": "#2d323b",
        "line-soft": "#272b33", "text": "#e6e8ec", "muted": "#a2a8b3", "accent": "#86a9f0",
        "on-accent": "#0f1420", "good": "#5cc995", "warn": "#e8a25c", "bad": "#f08a95"}
FONT = "'Source Sans 3','Segoe UI',system-ui,-apple-system,Roboto,Arial,sans-serif"
# The light set stands inline, where every client reads it. Where the reader's
# system is dark and the client knows the query, these classes replace it.
DARK_CSS = "@media (prefers-color-scheme: dark) {" + "".join(
    [f".c-{k}{{color:{v}!important}}" for k, v in DARK.items()]
    + [f".b-{k}{{background:{v}!important}}" for k, v in DARK.items()]
    + [f".l-{k}{{border-color:{v}!important}}" for k, v in DARK.items()]) + "}"

STRINGS: dict[str, dict[str, str]] = {
    "de": {
        "footer": "Du bekommst diese Mail als Admin von malrec.",
        "open_app": "malrec öffnen",
        "pending.subject": "Wartet auf Freigabe: {user}",
        "pending.title": "{user} wartet auf Freigabe",
        "pending.lead": "Ein neues Konto hat sich angemeldet und kann malrec erst nach deiner Freigabe nutzen. "
                        "Du kannst es über die Glocke oben in der App freischalten.",
        "pending.who": "Konto",
        "pending.profile": "MAL-Profil",
        "pending.when": "Angefragt",
        "pending.queue": "Wartend insgesamt",
        "pending.others": "Außerdem wartend",
        "auto.subject": "Automatisch freigeschaltet: {user} (noch {left} Plätze)",
        "auto.subject.last": "Automatisch freigeschaltet: {user} (letzter freier Platz)",
        "auto.title": "{user} ist dabei",
        "auto.lead": "Ein neues Konto wurde automatisch freigeschaltet, seine Empfehlungen werden gerade erstellt. "
                     "Sperren oder löschen kannst du es jederzeit im Admin-Bereich.",
        "auto.left": "Freie Plätze",
        "auto.full": "Alle Plätze sind vergeben: neue Konten warten ab jetzt wieder auf deine Freigabe.",
        "failures.subject": "{n} Hintergrund-Aufgabe(n) fehlgeschlagen",
        "failures.title": "Hintergrund-Aufgaben fehlgeschlagen",
        "failures.lead": "Diese Aufgaben sind seit der letzten Meldung fehlgeschlagen. Weitere Fehler werden "
                         "höchstens alle 30 Minuten gesammelt gemeldet.",
        "failures.worker": "Worker",
        "failures.queue": "{q} wartend · {r} laufend · {f} fehlgeschlagen in 24 h",
        "monthly.subject.on": "Monatliche Aktualisierung: neues Modell #{id} aktiv",
        "monthly.subject.off": "Monatliche Aktualisierung: Modell #{id} bleibt",
        "monthly.subject.dry": "Monatliche Aktualisierung (Testlauf): {result}",
        "monthly.title.on": "Neues Bevölkerungsmodell ist live",
        "monthly.title.off": "Das bisherige Modell bleibt",
        "monthly.lead.on": "Der monatliche Lauf hat ein neues Modell samt gelernten Reihenfolgen trainiert. Beides hat "
                           "die Prüfung bestanden und ist jetzt live, alle Konten wurden neu berechnet.",
        "monthly.lead.off": "Der monatliche Lauf hat ein neues Modell samt gelernten Reihenfolgen trainiert. Es hat die "
                            "Prüfung nicht bestanden, Nutzer sehen keine Änderung.",
        "monthly.lead.dry": "Testlauf: Es wurde nichts aktiviert und niemand neu berechnet.",
        "monthly.gate": "Prüfung",
        "monthly.result": "Ergebnis",
        "monthly.reason": "Begründung",
        "monthly.candidate": "Kandidat",
        "monthly.lists": "{n} Listen",
        "monthly.lists_out": "{n} Listen ({out} neue zurückgehalten für die Prüfung)",
        "monthly.exam": "Noten vorhersagen, auf neuen Listen",
        "monthly.exam_val": "{users} Listen · ρ {before} → {after} (Δ {delta}, ±{se})",
        "monthly.exam_lists": "Titel finden, auf neuen Listen",
        "monthly.exam_lists_val": "{users} Listen · {before} → {after} der später gemochten Titel in Sichere Tipps "
                                  "oder Entdecken (Δ {delta}, ±{se} Punkte)",
        "monthly.gate_user": "Referenzprofil",
        "monthly.gate_val": "ρ {before} → {after}",
        "monthly.prospective": "Empfohlen und danach bewertet",
        "monthly.prospective_val": "{n} Bewertungen · ρ {before} → {after}",
        "monthly.prospective_wait": "erst {n} von {need} nötigen Bewertungen",
        "monthly.reason.first": "Das erste Modell, es gab nichts zu vergleichen",
        "monthly.reason.exam_passed": "Auf den neuen Listen nicht schlechter als das bisherige",
        "monthly.reason.exam_clearly_better": "Auf den neuen Listen klar besser; das wiegt mehr als das "
                                              "schlechtere Ergebnis beim Referenzprofil",
        "monthly.reason.no_exam": "Zu wenige neue Listen für eine Prüfung; beim Referenzprofil nicht schlechter",
        "monthly.reason.exam_worse": "Sagt Noten auf den neuen Listen schlechter voraus",
        "monthly.reason.lists_worse": "Die Listen hätten weniger von dem gezeigt, was den Leuten später gefiel",
        "monthly.reason.user_worse": "Beim Referenzprofil klar schlechter",
        "monthly.reason.user_far_worse": "Beim Referenzprofil weit schlechter",
        "monthly.reason.prospective_worse": "Schlechter bei Titeln, die nach einer Empfehlung bewertet wurden",
        "monthly.users": "Konten",
        "monthly.rebuilt": "{ok} neu berechnet, {bad} fehlgeschlagen",
        "monthly.feedback": "Feedback für die Gewichte",
        "monthly.anilist": "AniList-Daten",
        "monthly.anilist_val": "{fetched} von {due} fälligen Titeln aktualisiert",
        "monthly.anilist_failed": "Aktualisierung fehlgeschlagen; die bisherigen Daten bleiben",
        "monthly.passed": "bestanden",
        "monthly.failed": "nicht bestanden",
        "weekly.subject": "Wöchentliche Aktualisierung: {related} neue Verknüpfungen",
        "weekly.title": "Wöchentliche Aktualisierung: MyAnimeList-Daten, Demnächst, Aktuelle Season",
        "weekly.lead": "Die MyAnimeList-Daten aller Titel (Note, Beliebtheit, Status, Termine) wurden neu gelesen, neu angekündigte Staffeln und Filme verknüpft, die AniList-Daten laufender und neuer Titel aktualisiert und die Listen „Demnächst“ und „Aktuelle Season“ neu berechnet.",
        "weekly.catalog": "Titel von MyAnimeList aktualisiert",
        "weekly.related": "Neue Verknüpfungen (Fortsetzungen, Filme …)",
        "weekly.anilist": "AniList aktualisiert (laufend, angekündigt, kürzlich)",
        "weekly.users": "Pro Konto (Demnächst)",
        "weekly.season": "Aktuelle Season: {n} Titel",
        "weekly.titles": "{n} Titel",
        "weekly.failed": "Fehlgeschlagen",
        "job.subject": "Fehlgeschlagen: {job}",
        "job.title": "{job} ist fehlgeschlagen",
        "job.lead": "Ein geplanter Job ist nicht sauber durchgelaufen. Die letzten Zeilen seines Protokolls:",
        "job.backup": "Nächtliche Datenbank-Sicherung",
        "job.list_sync": "Nächtlicher Listen-Abgleich",
        "job.aggregates": "Nächtliche Aggregate der Stichprobe",
        "job.monthly": "Monatliche Aktualisierung",
        "job.monthly_again": "Monatliche Aktualisierung (letzter Versuch)",
        "job.note.monthly": "Der bisherige Stand bleibt aktiv. Der Lauf versucht es in der nächsten Nacht erneut.",
        "job.note.monthly_again": "Der Lauf brach ohne Meldung ab, etwa durch einen Neustart des Servers. "
                                  "Er beginnt gerade von vorn, das Ergebnis kommt als eigene Mail.",
        "job.weekly": "Wöchentliche Aktualisierung (MyAnimeList-Daten, Demnächst)",
        "job.sample": "Nächtliche Pflege der Listen-Stichprobe",
        "job.deploy": "Deploy: gelernte Reihenfolge fehlt",
        "kind.rebuild": "Neuberechnung", "kind.sync": "Abgleich", "kind.login_sync": "Abgleich bei Anmeldung",
        "kind.onboard": "Einrichtung",
        "test.subject": "Testmail von malrec",
        "test.title": "Die Mails funktionieren",
        "test.lead": "Diese Mail wurde über das konfigurierte Postfach verschickt. So sehen malrec-Mails aus.",
        "sample": "Beispiel",
    },
    "en": {
        "footer": "You get this mail as an admin of malrec.",
        "open_app": "Open malrec",
        "pending.subject": "Waiting for approval: {user}",
        "pending.title": "{user} is waiting for approval",
        "pending.lead": "A new account signed in and can use malrec once you approve it. "
                        "You can approve it from the bell at the top of the app.",
        "pending.who": "Account",
        "pending.profile": "MAL profile",
        "pending.when": "Requested",
        "pending.queue": "Waiting in total",
        "pending.others": "Also waiting",
        "auto.subject": "Approved automatically: {user} ({left} slots left)",
        "auto.subject.last": "Approved automatically: {user} (last free slot)",
        "auto.title": "{user} is in",
        "auto.lead": "A new account was approved automatically, and its recommendations are being built. "
                     "You can block or delete it any time in the admin panel.",
        "auto.left": "Free slots",
        "auto.full": "All slots are taken: new accounts wait for your approval again from now on.",
        "failures.subject": "{n} background task(s) failed",
        "failures.title": "Background tasks failed",
        "failures.lead": "These tasks failed since the last report. Further failures are reported together, "
                         "at most every 30 minutes.",
        "failures.worker": "Worker",
        "failures.queue": "{q} waiting · {r} running · {f} failed in 24 h",
        "monthly.subject.on": "Monthly refresh: new model #{id} is live",
        "monthly.subject.off": "Monthly refresh: model #{id} stays",
        "monthly.subject.dry": "Monthly refresh (dry run): {result}",
        "monthly.title.on": "A new population model is live",
        "monthly.title.off": "The current model stays",
        "monthly.lead.on": "The monthly run trained a new model and its learned orders. Both passed the check and are "
                           "live now, and every account was rebuilt.",
        "monthly.lead.off": "The monthly run trained a new model and its learned orders. They did not pass the check; "
                            "users see no change.",
        "monthly.lead.dry": "Dry run: nothing was activated and nobody was rebuilt.",
        "monthly.gate": "Check",
        "monthly.result": "Result",
        "monthly.reason": "Reason",
        "monthly.candidate": "Candidate",
        "monthly.lists": "{n} lists",
        "monthly.lists_out": "{n} lists ({out} new ones kept back for the check)",
        "monthly.exam": "Predicting scores, on new lists",
        "monthly.exam_val": "{users} lists · ρ {before} → {after} (Δ {delta}, ±{se})",
        "monthly.exam_lists": "Finding titles, on new lists",
        "monthly.exam_lists_val": "{users} lists · {before} → {after} of the titles liked later in Safe Bets or "
                                  "Discover (Δ {delta}, ±{se} points)",
        "monthly.gate_user": "Reference profile",
        "monthly.gate_val": "ρ {before} → {after}",
        "monthly.prospective": "Recommended, then rated",
        "monthly.prospective_val": "{n} ratings · ρ {before} → {after}",
        "monthly.prospective_wait": "only {n} of the {need} ratings needed so far",
        "monthly.reason.first": "The first model, nothing to compare it with",
        "monthly.reason.exam_passed": "No worse on the new lists than the one before",
        "monthly.reason.exam_clearly_better": "Clearly better on the new lists, which outweighs the worse result on "
                                              "the reference profile",
        "monthly.reason.no_exam": "Too few new lists for an exam; no worse on the reference profile",
        "monthly.reason.exam_worse": "Predicts scores on the new lists worse",
        "monthly.reason.lists_worse": "The lists would have shown less of what people came to like",
        "monthly.reason.user_worse": "Clearly worse on the reference profile",
        "monthly.reason.user_far_worse": "Far worse on the reference profile",
        "monthly.reason.prospective_worse": "Worse on titles rated after they were recommended",
        "monthly.users": "Accounts",
        "monthly.rebuilt": "{ok} rebuilt, {bad} failed",
        "monthly.feedback": "Feedback for the weights",
        "monthly.anilist": "AniList data",
        "monthly.anilist_val": "{fetched} of {due} due titles refreshed",
        "monthly.anilist_failed": "Refresh failed; the existing data stays",
        "monthly.passed": "passed",
        "monthly.failed": "not passed",
        "weekly.subject": "Weekly refresh: {related} new links",
        "weekly.title": "Weekly refresh: MyAnimeList data, Coming Soon, This Season",
        "weekly.lead": "MyAnimeList's data on every title (score, popularity, status, dates) was read again, newly announced seasons and films linked, AniList data of airing and recent titles refreshed, and the Coming Soon and This Season lists rebuilt.",
        "weekly.catalog": "Titles refreshed from MyAnimeList",
        "weekly.related": "New links (sequels, films, …)",
        "weekly.anilist": "AniList refreshed (airing, announced, recent)",
        "weekly.users": "Per account (Coming Soon)",
        "weekly.season": "This Season: {n} titles",
        "weekly.titles": "{n} titles",
        "weekly.failed": "Failed",
        "job.subject": "Failed: {job}",
        "job.title": "{job} failed",
        "job.lead": "A scheduled job did not finish cleanly. The last lines of its log:",
        "job.backup": "Nightly database backup",
        "job.list_sync": "Nightly list sync",
        "job.aggregates": "Nightly sample aggregates",
        "job.monthly": "Monthly refresh",
        "job.monthly_again": "Monthly refresh (last attempt)",
        "job.note.monthly": "What was live stays live. The run tries again the next night.",
        "job.note.monthly_again": "The run broke off without a word, a restart of the server for instance. "
                                  "It is starting over now; its result comes in a mail of its own.",
        "job.weekly": "Weekly refresh (MyAnimeList data, Coming Soon)",
        "job.sample": "Nightly turn at the population sample",
        "job.deploy": "Deploy: a learned order is missing",
        "kind.rebuild": "Rebuild", "kind.sync": "Sync", "kind.login_sync": "Sync at sign-in",
        "kind.onboard": "Setup",
        "test.subject": "Test mail from malrec",
        "test.title": "Mails are working",
        "test.lead": "This mail was sent through the configured mailbox. This is what malrec mails look like.",
        "sample": "Sample",
    },
}


# ------------------------------------------------------------- basics --

def enabled() -> bool:
    cfg = settings()
    return bool(cfg.smtp_host and cfg.admin_email)


def admin_lang() -> str:
    """The admin account's app language (its saved preference), else English."""
    names = [a.strip() for a in settings().admin_users.split(",") if a.strip()]
    if names:
        lang = scalar("SELECT prefs->>'lang' FROM app_user WHERE lower(mal_username) = lower(%s)",
                      (names[0],))
        if lang in STRINGS:
            return lang
    return "en"


def _t(lang: str, key: str, **kw) -> str:
    s = STRINGS.get(lang, STRINGS["en"]).get(key) or STRINGS["en"].get(key, key)
    return s.format(**kw) if kw else s


def _when(ts: dt.datetime | str | None, lang: str) -> str:
    if ts is None:
        return "—"
    if isinstance(ts, str):
        ts = dt.datetime.fromisoformat(ts)
    try:
        from zoneinfo import ZoneInfo
        ts = ts.astimezone(ZoneInfo(settings().notify_timezone))
    except Exception:  # noqa: BLE001 - no tz data: show it as stored
        log.debug("timezone %r unavailable", settings().notify_timezone)
    return ts.strftime("%d.%m.%Y, %H:%M" if lang == "de" else "%Y-%m-%d %H:%M")


def _record(kind: str, key: str, ok: bool, error: str | None = None) -> None:
    execute("INSERT INTO notification (kind, key, ok, error) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (kind, key) DO UPDATE SET ok = EXCLUDED.ok, error = EXCLUDED.error,"
            " sent_at = now()", (kind, key, ok, error))


def _already(kind: str, key: str) -> bool:
    return bool(scalar("SELECT ok FROM notification WHERE kind=%s AND key=%s", (kind, key)))


# ------------------------------------------------------------ rendering --

def _look(css: str = "", color: str = "", back: str = "", line: str = "") -> str:
    """class and style attributes: the light colours inline, with the classes
    DARK_CSS replaces them by. `line` colours a border `css` has set."""
    names = [f"{kind}-{name}" for kind, name in (("c", color), ("b", back), ("l", line)) if name]
    style = [css] if css else []
    style += [f"color:{LIGHT[color]}"] if color else []
    style += [f"background:{LIGHT[back]}"] if back else []
    style += [f"border-color:{LIGHT[line]}"] if line else []
    return f'class="{" ".join(names)}" style="{";".join(style)}"'


def _link(url: str, label: str) -> str:
    return f'<a href="{html.escape(url)}" {_look(color="accent")}>{html.escape(label)}</a>'


def _cell(v) -> str:
    return _link(v.url, v.label) if isinstance(v, Link) else html.escape(str(v))


def render(lang: str, title: str, lead: str, sections: list[dict], tone: str = "info",
           badge: str | None = None, button: tuple[str, str] | None = None
           ) -> tuple[str, str]:
    """(html, text) for one mail, flat like the app: a white panel on grey,
    hairlines, one blue. A section is {"h": heading, "rows": [(label, value)],
    "p": [paragraph], "pre": preformatted text}."""
    e = html.escape
    state = {"ok": "good", "warn": "warn", "bad": "bad"}.get(tone, "muted")
    parts: list[str] = []
    text: list[str] = [title, "", lead, ""]

    def row(inner: str, pad: str) -> None:
        parts.append(f'<tr><td style="padding:{pad}">{inner}</td></tr>')

    for s in sections:
        if s.get("h"):
            row(f'<div {_look(f"font:700 16px/1.35 {FONT}", "text")}>{e(s["h"])}</div>',
                "20px 20px 6px")
            text.append(s["h"].upper())
        if s.get("rows"):
            cell = "border-top:1px solid;padding:7px {} 7px 0;vertical-align:top;font:400 14px/1.45 " + FONT
            rows = "".join(
                f'<tr><td width="38%" {_look(cell.format("14px"), "muted", line="line-soft")}>'
                f'{e(str(k))}</td><td {_look(cell.format("0"), "text", line="line-soft")}>'
                f'{_cell(v)}</td></tr>' for k, v in s["rows"])
            row(f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0">{rows}</table>',
                "4px 20px")
            for k, v in s["rows"]:
                text.append(f"  {k}: {v.url if isinstance(v, Link) else v}")
        for p in s.get("p", []):
            row(f'<div {_look(f"font:400 14px/1.5 {FONT}", "text")}>{e(p)}</div>', "4px 20px")
            text.append(p)
        if s.get("pre"):
            row("<pre " + _look("margin:0;padding:10px 12px;border:1px solid;border-radius:3px;"
                                "font:12px/1.5 Consolas,Menlo,monospace;white-space:pre-wrap;"
                                "word-break:break-word", "muted", "surface-2", "line-soft")
                + f'>{e(s["pre"])}</pre>', "4px 20px")
            text.append(s["pre"])
        text.append("")
    if button:
        url, label = button
        look = _look(f"display:inline-block;padding:9px 16px;border-radius:4px;font:700 14px/1.2 {FONT};"
                     "text-decoration:none", "on-accent", "accent")
        row(f'<a href="{e(url)}" {look}>{e(label)}</a>', "18px 20px 0")
        text += [f"{label}: {url}", ""]
    mark = _look("display:inline-block;margin-left:8px;padding:1px 7px;border:1px solid;border-radius:3px;"
                 f"font:400 12.5px/1.4 {FONT};vertical-align:middle", state, line=state)
    pill = f"<span {mark}>{e(badge)}</span>" if badge else ""
    footer = _t(lang, "footer")
    base = settings().app_base_url.rstrip("/")
    page = f"""<!doctype html><html lang="{lang}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark"><meta name="supported-color-schemes" content="light dark">
<title>{e(title)}</title><style>{DARK_CSS}</style></head>
<body bgcolor="{LIGHT["bg"]}" {_look("margin:0;padding:0", back="bg")}>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" {_look(back="bg")}>
<tr><td align="center" style="padding:20px 12px">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" {
    _look("max-width:600px;border:1px solid;border-radius:4px;text-align:left", back="surface", line="line")}>
<tr><td {_look("padding:12px 20px;border-bottom:1px solid", line="line")}>
<table role="presentation" cellpadding="0" cellspacing="0"><tr>
<td style="vertical-align:middle"><img src="cid:malrec-logo" width="28" height="28" alt="" style="display:block"></td>
<td {_look(f"vertical-align:middle;padding-left:10px;font:700 20px/1 {FONT};letter-spacing:-0.01em", "accent")
    }>mal<span {_look(color="text")}>rec</span></td>
</tr></table></td></tr>
<tr><td {_look(f"padding:18px 20px 4px;font:700 20px/1.3 {FONT}",
               "bad" if tone == "bad" else "text")}>{e(title)}{pill}</td></tr>
<tr><td {_look(f"padding:2px 20px 6px;font:400 15px/1.5 {FONT}", "text")}>{e(lead)}</td></tr>
{"".join(parts)}
<tr><td style="padding:0 0 20px"></td></tr>
</table>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:600px">
<tr><td {_look(f"padding:12px 20px;font:400 12.5px/1.5 {FONT};text-align:left", "muted")}>
{e(footer)} {_link(base, base.split("//")[-1])}</td></tr>
</table></td></tr></table></body></html>"""
    text.append(f"-- {footer} {base}")
    return page, "\n".join(text)


def send(subject: str, page: str, text: str) -> str | None:
    """Send to the admin address(es). Returns None on success, else the
    error. Never raises."""
    cfg = settings()
    if not enabled():
        return "notifications are not configured"
    # multipart/related (type multipart/alternative): the text/HTML choice
    # first, then the inline logo it refers to. Nesting the logo inside the
    # HTML alternative instead made some clients (SOGo among them) fall back
    # to the plain text.
    msg = MIMEMultipart("related", type="multipart/alternative")
    msg["Subject"] = f"[malrec] {subject}"
    msg["From"] = formataddr(("malrec", cfg.smtp_from or cfg.smtp_user))
    msg["To"] = ", ".join(a.strip() for a in cfg.admin_email.split(",") if a.strip())
    msg["Date"] = formatdate(localtime=True)     # neither smtplib nor the server adds it
    msg["Message-ID"] = make_msgid(domain=(cfg.smtp_from or cfg.smtp_user).split("@")[-1] or None)
    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(text, "plain", "utf-8"))
    alt.attach(MIMEText(page, "html", "utf-8"))
    msg.attach(alt)
    try:
        logo = MIMEImage(resources.files("malrec").joinpath("assets/mail-logo.png").read_bytes(),
                         "png")
        logo.add_header("Content-ID", "<malrec-logo>")
        logo.add_header("Content-Disposition", "inline", filename="malrec.png")
        msg.attach(logo)
    except Exception:  # noqa: BLE001 - a mail without its logo still goes out
        log.warning("mail logo missing")
    try:
        with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=30) as s:
            s.starttls(context=ssl.create_default_context())
            if cfg.smtp_user:
                s.login(cfg.smtp_user, cfg.smtp_password)
            s.send_message(msg)
        log.info("mail sent: %s", subject)
        return None
    except Exception as e:  # noqa: BLE001 - mail trouble must never fail the caller
        log.warning("mail %r not sent: %s", subject, type(e).__name__)
        return f"{type(e).__name__}: {e}"[:300]


def _deliver(kind: str, key: str, subject: str, page: str, text: str) -> bool:
    err = send(subject, page, text)
    try:
        _record(kind, key, err is None, err)
    except Exception:
        log.exception("could not record notification")
    return err is None


# --------------------------------------------------------------- events --

def pending_signup(user_id: int, sample: bool = False) -> bool:
    """An account asked for approval (called at sign-in, once per request)."""
    if not enabled():
        return False
    u = one("SELECT mal_username, requested_at FROM app_user WHERE id=%s", (user_id,))
    if u is None:
        return False
    key = f"{user_id}:{u['requested_at'].isoformat() if u['requested_at'] else ''}"
    if not sample and _already("pending", key):
        return False
    lang = admin_lang()
    others = [r["mal_username"] for r in query(
        "SELECT mal_username FROM app_user WHERE status='pending' AND id <> %s"
        " ORDER BY requested_at NULLS LAST LIMIT 10", (user_id,))]
    name = u["mal_username"]
    profile = f"https://myanimelist.net/profile/{name}"
    rows = [(_t(lang, "pending.who"), name),
            (_t(lang, "pending.profile"), Link(profile)),
            (_t(lang, "pending.when"), _when(u["requested_at"], lang)),
            (_t(lang, "pending.queue"), str(len(others) + 1))]
    if others:
        rows.append((_t(lang, "pending.others"), ", ".join(others)))
    page, text = render(lang, _t(lang, "pending.title", user=name), _t(lang, "pending.lead"),
                        [{"rows": rows}], tone="info",
                        badge=_t(lang, "sample") if sample else None,
                        button=(settings().app_base_url, _t(lang, "open_app")))
    return _deliver("pending", f"sample:{dt.datetime.now(dt.UTC).isoformat()}" if sample else key,
                    _t(lang, "pending.subject", user=name), page, text)


def auto_approved(user_id: int, left: int) -> bool:
    """An account was approved automatically (AUTO_APPROVE_LIMIT); left is the
    number of free slots after it."""
    if not enabled():
        return False
    u = one("SELECT mal_username, requested_at FROM app_user WHERE id=%s", (user_id,))
    if u is None:
        return False
    key = f"{user_id}:{u['requested_at'].isoformat() if u['requested_at'] else ''}"
    if _already("auto_approved", key):
        return False
    lang = admin_lang()
    name = u["mal_username"]
    rows = [(_t(lang, "pending.who"), name),
            (_t(lang, "pending.profile"), Link(f"https://myanimelist.net/profile/{name}")),
            (_t(lang, "pending.when"), _when(u["requested_at"], lang)),
            (_t(lang, "auto.left"), str(left))]
    sections: list[dict] = [{"rows": rows}]
    if left <= 0:
        sections.append({"p": [_t(lang, "auto.full")]})
    page, text = render(lang, _t(lang, "auto.title", user=name), _t(lang, "auto.lead"), sections,
                        tone="warn" if left <= 0 else "ok",
                        button=(settings().app_base_url, _t(lang, "open_app")))
    subject = (_t(lang, "auto.subject.last", user=name) if left <= 0
               else _t(lang, "auto.subject", user=name, left=left))
    return _deliver("auto_approved", key, subject, page, text)


def task_failures(sample_rows: list[dict] | None = None) -> bool:
    """Mail the tasks that failed since the last such mail - at once for the
    first, then at most every FAILURE_EVERY (called by the worker after a
    failure and once a minute)."""
    if not enabled():
        return False
    last = scalar("SELECT max(sent_at) FROM notification WHERE kind='failures' AND ok")
    now = dt.datetime.now(dt.UTC)
    if sample_rows is None:
        if last is not None and now - last < FAILURE_EVERY:
            return False
        since = last or now - dt.timedelta(days=1)
        rows = query("""SELECT t.kind, u.mal_username AS username, t.error, t.finished_at,
                               t.attempts
                          FROM task t JOIN app_user u ON u.id = t.user_id
                         WHERE t.state = 'failed' AND t.finished_at > %s
                         ORDER BY t.finished_at""", (since,))
        if not rows:
            return False
    else:
        rows = sample_rows
    lang = admin_lang()
    from .tasks import status
    w = status()
    sections = [{"h": f"{_when(r['finished_at'], lang)} · {_t(lang, 'kind.' + r['kind'])} · "
                      f"{r['username']}", "pre": r["error"] or "—"} for r in rows[:20]]
    sections.append({"h": _t(lang, "failures.worker"),
                     "p": [_t(lang, "failures.queue", q=w["queued"], r=w["running"],
                              f=w["failed_24h"])]})
    page, text = render(lang, _t(lang, "failures.title"), _t(lang, "failures.lead"), sections,
                        tone="bad", badge=_t(lang, "sample") if sample_rows is not None
                        else str(len(rows)),
                        button=(settings().app_base_url, _t(lang, "open_app")))
    return _deliver("failures" if sample_rows is None else "sample", now.isoformat(),
                    _t(lang, "failures.subject", n=len(rows)), page, text)


def _fmt(x, nd: int = 3, signed: bool = False) -> str:
    if x is None:
        return "—"
    if isinstance(x, int | float):
        return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return str(x)


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def monthly(fit: dict, log_tail: str = "", dry_run: bool = False, sample: bool = False) -> bool:
    """The monthly refresh finished: fit is `malrec population refit`'s output."""
    if not enabled():
        return False
    lang = admin_lang()
    on = "activated" in fit and not dry_run
    cid = fit.get("candidate")
    rows = [(_t(lang, "monthly.result"),
             _t(lang, "monthly.passed") if fit.get("passed") else _t(lang, "monthly.failed"))]
    if fit.get("reason"):
        rows.append((_t(lang, "monthly.reason"), _t(lang, f"monthly.reason.{fit['reason']}")))
    rows.append((_t(lang, "monthly.candidate"), f"#{cid} · " + (
        _t(lang, "monthly.lists_out", n=fit.get("users", "—"), out=fit["left_out"])
        if fit.get("left_out") else _t(lang, "monthly.lists", n=fit.get("users", "—")))))
    if x := fit.get("exam"):
        rows.append((_t(lang, "monthly.exam"), _t(
            lang, "monthly.exam_val", users=x["users"], before=_fmt(x["before"]),
            after=_fmt(x["after"]), delta=_fmt(x["delta"], 4, signed=True), se=_fmt(x["se"], 4))))
    if x := fit.get("lists"):
        rows.append((_t(lang, "monthly.exam_lists"), _t(
            lang, "monthly.exam_lists_val", users=x["users"], before=_pct(x["before"]),
            after=_pct(x["after"]), delta=_fmt(100 * x["delta"], 1, signed=True),
            se=_fmt(100 * x["se"], 1))))
    if g := fit.get("gate"):
        rows.append((_t(lang, "monthly.gate_user"), _t(
            lang, "monthly.gate_val", before=_fmt(g["before"]), after=_fmt(g["after"]))))
    if p := fit.get("prospective"):
        from .recsys.service import PROSPECTIVE_MIN
        rows.append((_t(lang, "monthly.prospective"),
                     _t(lang, "monthly.prospective_wait", n=p.get("pairs", 0), need=PROSPECTIVE_MIN)
                     if p.get("status") == "waiting" else
                     _t(lang, "monthly.prospective_val", n=p["pairs"],
                        before=_fmt(p["rho_before"]), after=_fmt(p["rho_after"]))))
    sections = [{"h": _t(lang, "monthly.gate"), "rows": rows}]
    rebuilt = [ln for ln in log_tail.splitlines() if ln.startswith("rebuilt ")]
    failed = [ln for ln in log_tail.splitlines() if "FAILED" in ln and ln.startswith("rebuild of")]
    if on:
        sections.append({"h": _t(lang, "monthly.users"),
                         "p": [_t(lang, "monthly.rebuilt", ok=len(rebuilt), bad=len(failed))]
                         + failed})
    al = next((ln for ln in log_tail.splitlines() if ln.startswith("anilist refresh")), None)
    if al:
        try:
            r = json.loads(al.split(": ", 1)[1])
            al = _t(lang, "monthly.anilist_val", fetched=r.get("fetched"), due=r.get("due"))
        except (IndexError, ValueError, AttributeError):
            al = _t(lang, "monthly.anilist_failed")
        sections.append({"h": _t(lang, "monthly.anilist"), "p": [al]})
    fb = next((ln for ln in log_tail.splitlines() if '"status": "' in ln and "feedback" in ln), None)
    if fb:
        sections.append({"h": _t(lang, "monthly.feedback"),
                         "p": [fb.split('"status": "', 1)[1].rstrip('",')]})
    old = scalar("SELECT id FROM global_model WHERE active")
    title = _t(lang, "monthly.title.on" if on else "monthly.title.off")
    lead = _t(lang, "monthly.lead.dry" if dry_run else "monthly.lead.on" if on else "monthly.lead.off")
    subject = (_t(lang, "monthly.subject.dry", result=_t(lang, "monthly.passed") if fit.get("passed")
                  else _t(lang, "monthly.failed")) if dry_run
               else _t(lang, "monthly.subject.on" if on else "monthly.subject.off",
                       id=cid if on else old))
    page, text = render(lang, title, lead, sections, tone="ok" if on else "info",
                        badge=_t(lang, "sample") if sample else None,
                        button=(settings().app_base_url, _t(lang, "open_app")))
    return _deliver("sample" if sample else "monthly",
                    dt.datetime.now(dt.UTC).isoformat(), subject, page, text)


def weekly(result: dict, sample: bool = False) -> bool:
    """The weekly coming-soon and this-season refresh finished: result is
    `malrec sync upcoming`'s output."""
    if not enabled():
        return False
    lang = admin_lang()
    per_user = query("""SELECT u.mal_username, count(r.mal_id) AS n,
                               (array_agg(coalesce(a.title_en, a.title) ORDER BY r.rank))[1:3] AS top,
                               (SELECT count(*) FROM recommendation s
                                 WHERE s.user_id = u.id AND s.surface = 'this_season') AS season
                          FROM app_user u
                          LEFT JOIN recommendation r ON r.user_id = u.id AND r.surface = 'coming_soon'
                          LEFT JOIN anime a ON a.mal_id = r.mal_id
                         WHERE u.status = 'approved'
                         GROUP BY u.id, u.mal_username ORDER BY u.mal_username""")
    rows = [(_t(lang, "weekly.catalog"), str(result.get("catalog", "—"))),
            (_t(lang, "weekly.related"), str(result.get("related", "—"))),
            (_t(lang, "weekly.anilist"), str(result.get("anilist", "—")))]
    users = [(u["mal_username"], _t(lang, "weekly.titles", n=u["n"])
              + (f" · {', '.join(t for t in (u['top'] or []) if t)}" if u["n"] else "")
              + " · " + _t(lang, "weekly.season", n=u["season"]))
             for u in per_user]
    sections = [{"rows": rows}, {"h": _t(lang, "weekly.users"), "rows": users}]
    if result.get("failed"):
        sections.append({"h": _t(lang, "weekly.failed"),
                         "rows": list(result["failed"].items())})
    page, text = render(lang, _t(lang, "weekly.title"), _t(lang, "weekly.lead"), sections,
                        tone="warn" if result.get("failed") else "ok",
                        badge=_t(lang, "sample") if sample else None,
                        button=(settings().app_base_url, _t(lang, "open_app")))
    return _deliver("sample" if sample else "weekly", dt.datetime.now(dt.UTC).isoformat(),
                    _t(lang, "weekly.subject", related=result.get("related", 0)), page, text)


def job_failed(job: str, detail: str, sample: bool = False) -> bool:
    """A scheduled job failed; detail is the tail of its log."""
    if not enabled():
        return False
    lang = admin_lang()
    name = _t(lang, f"job.{job}") if f"job.{job}" in STRINGS["en"] else job
    tail = "\n".join(detail.strip().splitlines()[-30:]) or "—"
    note = [{"p": [_t(lang, f"job.note.{job}")]}] if f"job.note.{job}" in STRINGS["en"] else []
    page, text = render(lang, _t(lang, "job.title", job=name), _t(lang, "job.lead"),
                        [{"pre": tail}, *note], tone="bad",
                        badge=_t(lang, "sample") if sample else None,
                        button=(settings().app_base_url, _t(lang, "open_app")))
    return _deliver("sample" if sample else "job_failed",
                    f"{job}:{dt.datetime.now(dt.UTC).isoformat()}",
                    _t(lang, "job.subject", job=name), page, text)


def nightly(result: list[dict]) -> bool:
    """The nightly list sync's per-user results: mail only if any failed."""
    errors = [r for r in result if r.get("error")]
    if not errors:
        return False
    return job_failed("list_sync", "\n".join(f"{r['user']}: {r['error']}" for r in errors))


def test(all_kinds: bool = False) -> dict[str, bool]:
    """A plain test mail, and with all_kinds one sample of every kind."""
    lang = admin_lang()
    page, text = render(lang, _t(lang, "test.title"), _t(lang, "test.lead"), [], tone="ok",
                        button=(settings().app_base_url, _t(lang, "open_app")))
    out = {"test": _deliver("sample", f"test:{dt.datetime.now(dt.UTC).isoformat()}",
                            _t(lang, "test.subject"), page, text)}
    if all_kinds:
        uid = scalar("SELECT id FROM app_user ORDER BY (status='pending') DESC, id LIMIT 1")
        out["pending"] = pending_signup(uid, sample=True) if uid else False
        now = dt.datetime.now(dt.UTC)
        out["failures"] = task_failures(sample_rows=[
            {"kind": "rebuild", "username": "example_user", "attempts": 1, "finished_at": now,
             "error": "MalApiError: 503 Service Unavailable"},
            {"kind": "sync", "username": "example_user", "attempts": 1, "finished_at": now,
             "error": "ReadTimeout: api.myanimelist.net"}])
        out["monthly"] = monthly({
            "candidate": 12, "users": 18284, "left_out": 775, "passed": True, "activated": 12,
            "reason": "exam_passed",
            "exam": {"users": 640, "before": 0.5351, "after": 0.5362, "delta": 0.0011,
                     "se": 0.0010},
            "lists": {"users": 410, "before": 0.283, "after": 0.287, "delta": 0.004, "se": 0.005},
            "gate": {"before": 0.762, "after": 0.765},
            "prospective": {"pairs": 175, "status": "passed", "rho_before": 0.277,
                            "rho_after": 0.284}},
            log_tail="rebuilt user_a\nrebuilt user_b\nrebuilt user_c\nrebuilt user_d", sample=True)
        out["weekly"] = weekly({"catalog": 31146, "related": 2,
                                "rebuilt": "coming_soon for every user"}, sample=True)
        out["job_failed"] = job_failed(
            "backup", "2026-10-04T04:15:02+02:00 only 14 GB free; backup skipped", sample=True)
    return out
