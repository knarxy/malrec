# How malrec works

The model, the ranking, how both are measured, and how to run it. The README
has the short version, [RESEARCH.md](RESEARCH.md) the literature and the
record of what was tried.

This page describes what runs today. Until 2026-12-22 it was also a diary; the
long version, and the one-off scripts (`exp_*.py`) that comments in the code
name, are in the git history (`experiments/README.md` has the command).

"rho" is the rank correlation of predicted and given scores; "recall@50" the
share of the titles a user went on to like that stand in a tab's first 50;
"IPS recall" the same with each title weighted against its popularity. The
"reference profile" is the account in `MALREC_USER`.

## Services

| service | port | what it is |
|---|---|---|
| `app` | 3000 | React + Vite, served by nginx, which also proxies `/api` |
| `api` | 8000 | FastAPI; ingestion, model, ranking, sign-in |
| `worker` | – | background tasks from a Postgres queue: rebuilds, list syncs, onboarding (`malrec.tasks`) |
| `db` | 5433 | Postgres 17 + pgvector (loopback only) |
| `lab` | – | profile `lab`: the benchmark and long jobs against the working tree |

The browser makes only same-origin requests; nginx re-resolves the API through
Docker's DNS, so recreating the API container never leaves the app on 502.

## Sign in with MyAnimeList

OAuth2 authorization code with PKCE against MAL's own endpoints
(`https://myanimelist.net/v1/oauth2/...`; the OAuth server is v1 although the
resource API is v2).

**Setup:** at <https://myanimelist.net/apiconfig> set *App Redirect URL* to
exactly the value of `MAL_REDIRECT_URI` (default
`http://localhost:3000/api/auth/callback`). If they differ, MAL answers with
`401 invalid_client`, which a browser shows as a password prompt that can
never succeed; `/auth/login` checks for that first and explains it in the app.

Signed in, a user can add titles to Plan to Watch, rate from the app (an
unlisted or planned title becomes *completed*, any other keeps its status),
sync their list (once per 5 minutes), and keep language and filters on the
account.

- Tokens stay server-side, encrypted; the browser holds an opaque HttpOnly
  cookie, the database only its hash. Over https the cookie is
  `__Host-malrec_session`.
- `state` is single-use, expires after ten minutes and belongs to the browser
  that started the sign-in; state-changing calls need an `X-Requested-With`
  header.
- An account is a MAL *user*, found by MAL's numeric id: a rename on MAL
  renames the account, a name that changes hands gives a new one.
- Un-queueing removes an entry **only while it is still Plan to Watch**.
- Signing in also reads **private** lists, which username lookup cannot.

## 1. Data

Nothing is fetched that nobody asked for, and nothing twice: every item is
stamped as it lands, and all jobs resume. A user's list costs one MAL request
plus one per title the catalogue does not know in detail.

One authorised full fetch (`malrec sync full`) built the population layer:

| stage | requests | yields |
|---|---|---|
| MAL catalogue | ~65 | all ~30,600 anime |
| AniList catalogue (50 per call) | ~430 | tags, staff, drop rates, relations, recommendations |
| forum user discovery | ~100 | ~6,000 usernames |
| public user lists | ~6,500 | ~5,000 lists |
| MAL detail pages (≥5,000 members) | ~9,400 | recommendations, relations, status counts |

The sample grew to ~20,000 lists on 2026-10-09/10. AniList's client reads the
live rate limit from its responses (documented 90 a minute, currently 30,
counted over fixed minutes) and names 500 ids a query, so the third of MAL's
titles AniList has never heard of costs no requests of its own. MAL publishes no limit; the jobs run
at 1 request a second.

Sampled users are pseudonymous: the username is kept until the list is
fetched, then only its hash. App users are not in the sample, and a list
leaves it when its owner creates an account (`store.leave_sample`), so nobody
is evaluated on a model that has read their own ratings.

**Keeping the catalogue current.** Every Monday MAL's whole popularity ranking
is read again (`jobs.sync_catalog`: every anime with its score, members,
status and dates, 63 requests), so none of MAL's numbers is older than a week.
This season's titles, the next one's and the last one's are read every night
(`jobs.sync_season`, 3 requests): a show that began on a Tuesday is in This
Season on Wednesday or Thursday, not on the next Monday. AniList's data on what airs, is announced or is recent follows in the same job;
the whole catalogue has its turn in the monthly run, before the fit (`malrec
sync anilist-refresh`, ~15 minutes). Detail pages (one request a title) are
read once: what they add is shown as evidence, the model does not use it.

**Keeping the sample current.** Every night at 03:00
`scripts/nightly_sample.sh` (`malrec sync sample`, ~1,000 requests, 20 minutes)
reads what was posted on MAL's forum since the night before, and with what is
left of its requests goes further back from where it last stopped:

- Someone the sample has never met joins it, up to 25 a night.
- Someone it knows (by the hash of the name) has their list read again if it is
  older than 60 days.
- Who never turns up keeps the old list. For every new person, one list that
  nobody has read for a year leaves.

Not every list needs reading again: an old one still says the right thing about
older titles. Of the first 1,254 lists read again (2026-12-22) 90 % had moved in
the 90 days before, of the others 52 %; they held 6.2 of the 30 largest autumn
2026 series each, the others 2.0.

On the 1st of each month `scripts/monthly_refresh.sh` makes a new population
model and its learned orders from the sample (`recsys/refit.py`). Both are
finished next to the live ones, examined together (Evaluation) and put live in
one step; then every account is rebuilt. The month's new people are the exam:
the live state has not seen them, and the new one is made without them, so they
are learned from a month later. A list read again never sits it, the live model
has learned from its older state. A run that breaks off leaves everything as it
was, mails the admin, and is made up the next night.

**Series and franchises** (`recsys/series.py`, rebuilt after every catalogue
sync). A *series* is one story: its seasons and films, other versions of it,
and the side stories and recaps that hang off it. A *franchise* adds spin-offs
and alternative settings. Continuations and retellings merge outright; a title
that hangs off others joins only the larger one, so a crossover bridges
nothing (as plain connected components, 45 franchises held unrelated shows).
A list shows one title per franchise.

## 2. Model

**Population layer** (`recsys/cf.py`, `malrec population fit`), on every
sampled list with 5+ ratings (18,806 lists, 7.9M ratings):

- *item bias*: how far above their own mean people rate a title (shrunk);
- *item-kNN*: cosine over co-ratings, centred per rater, 60 neighbours;
- *matrix factorisation*: ALS, rank 32, on what the bias leaves;
- *co-occurrence*: which titles share **lists**, whatever the score;
- *EASE*: a closed-form item-item model over the same lists (Steck 2019). It
  and co-occurrence are the relevance signal.

A user is placed by **fold-in** from their own ratings, without retraining.
A *stacker* (ridge), fitted on users the layer never saw, blends the signals
with the community scores. Every one of those users counts the same, however
many ratings they have.

**Personal layer** (`recsys/hybrid.py`): a ridge regression per user on MAL's
categories, AniList's weighted tags and the consensus scores. Recent ratings
weigh more (half-life 0.35 or 0.5 years, chosen per user); dropped, on-hold
and "Not for me" titles count as low ratings of little weight.

**The blend**: `lam(n) * personal + (1 - lam(n)) * population`, `lam` logistic
in the number of ratings (50/50 at 150) and never above 0.5. From 300 ratings
`lam` is chosen on five random folds of the user's own ratings by rank
correlation, never below 0.3. The population layer predicts better for almost
everyone; the personal model is a bounded correction. How strongly the ranking
dials below act follows an older, steeper curve (`ranking_share_n0` 80).

**The number on the card** goes through a linear calibration fitted on ratings
the model had not seen: the user's own, or for small accounts that of
population users with a list as long (a second line for the tops of lists,
which the general one understates by 0.16-0.44 points). It does not change the
order.

**The likely range** ("most likely 7-8") is the shortest run of whole ratings
that holds half of the past errors; out of time it kept 56-66 % of later
ratings.

## 3. Rank

```
rank key = calibrated prediction + relevance bonus + novelty bonus - risk
           + (Safe Bets) popularity prior and long-memory share
           + the tab's learned order
           (+ Safe Bets: its first 300 moved halfway toward the prediction)
```

- **Prediction**: how much someone would like a title *if* they watched it. On
  its own that is a trap: devotee classics are rated almost only by devotees,
  and every newcomer got the same 1970s boxing dramas.
- **Relevance**: co-occurrence and EASE with the user's own list, asking
  whether a title is in their world at all. In proportion to the population
  share for thin lists, through `relevance_weight_personal` for long ones.
- **Novelty**: the lesser known up. Off in Safe Bets, 2.0 in Discover.
- **Risk**, scaled by the trust in the personal model: the personal model far
  below where it usually is for a title the population rates this high; a
  genre the user has never listed; 50+ episodes; and a prediction that rests on
  acclaim with no co-rated title of the user's behind it. It came in when
  Hajime no Ippo led the reference profile's Safe Bets; top-10 hits
  .169 -> .244 there, held-out users level.
- **Long memory** (Safe Bets): half the prediction of a second model that
  weighs all ratings the same, at most 0.15 points either way.

**The learned order** (`recsys/ltr.py`; Safe Bets 0.5, all of it below 40
ratings; Discover 0.75). LightGBM lambdarank models, three per tab and read as
their mean, re-rank the key's first 600 and are mixed with the key as z-scores.
They are trained for each population model on the ~2,800 lists held out for it,
each of the three stopped early on another fifth of them. A list is cut at two
of five sizes (10-400 entries): what the user went on to rate at least their
mean is a hit, 1.5 above it a strong one, a point under it or dropped with a
score ranks below never watched. Inputs are the key's own terms plus the title's age, the
user's taste for that age and for long series, how closely they follow MAL's
score and how mainstream their list is; for Safe Bets also the population
model's parts one by one. Discover's labels are balanced by the user's age
habit. Hidden Gems uses the key alone.

A ranker belongs to one population model and one set of key settings
(`ltr.FINGERPRINT_SETTINGS`). When either changes the tab falls back to the
key until `malrec ranker train` has run; `malrec ranker check`, part of every
deploy, says so.

**What leaves the pool or moves down**

- titles with an unwatched prerequisite (a recursive walk over prequels; main
  formats only);
- known stories: sequels (Up Next's) and other versions of a title on the
  list; side stories and recaps (Side Stories');
- all but one title per franchise; the franchise of a "Not for me";
- **passed over** (Discover, This Season): on screen on more than ten days
  without a reaction, up to 0.3 points off. Not in Safe Bets: the best picks
  stay on top until acted on (the owner, 2026-11-15).

**Balance.** The list is then built greedily against the user's genre mix
(Steck 2018, strength 0.7) and age mix (how old titles were when they watched
them, strength 1, this year's titles counted half), and ordered by the key
within blocks of 20. The age balance halved the distance to the user's own mix
at no loss of recall, after a user who watches older anime had found every tab
full of this year's. The two work as one: neither can be switched off or
measured alone (`genre_calibration` in the config says why).

Filters narrow each tab's stored shortlist (up to 300 titles) and re-rank it on
read as it was built; nothing is refitted. A tab offers only the filters that
tell its titles apart: no release year on This Season and Coming Soon, OVAs and
specials only on Side Stories and Plan to Watch.

## 4. Tabs

| tab | purpose |
|---|---|
| Safe Bets | what you will most likely love. Judged by what is liked, not by what is found (the owner, 2026-12-05) |
| Discover | what you would like and hardly find on your own: without the titles Safe Bets stores, the lesser known up, every 3rd slot from Hidden Gems. Under a filter both tabs refill on their own and can show the same title |
| Hidden Gems | not a tab of its own: strong fits with a small audience *for their age* (`recsys/popularity.py`). A settled one is marked "Geheimtipp" everywhere |
| This Season | airing now, by fit; a later season of a series you have not reached is placed and scored as where the series starts for you |
| Up Next | the next season or film of what you finished, in a learned order of its own (`recsys/next_order.py`). Predicted half by the model, half by your score for the season before and how raters of both moved |
| Coming Soon | announced continuations of franchises you like, soonest first, without a score |
| Plan to Watch | your own, by predicted fit |
| Side Stories | OVAs and specials of franchises you know |

**What the dials trade.** Mostly *finding* (titles a user goes on to watch and
like) against *landing* (of the picks they watch, the share they like):

| dial | value | measured |
|---|---|---|
| `safe_bets_liked` | 0.5 | liked titles stand further up, a quarter fewer bad picks in the top 10, which finds 14 % less; Discover shows part of that. The reference profile's Safe Bets recall@50 falls .471 -> .375: the trade the aim asks for. 0.7 and 1.0 lose too much |
| `order_ranker_weight` | 0.5 | against none the top 10 finds 25 % more, two thirds of it taken from Discover's, with twice the bad picks. At 0.25 both top tens together find less: it stays (the owner, 2026-12-22) |
| `discover_ranker_weight` | 0.75 | 1.0 within noise |
| `discover_novelty_weight` | 2.0 | against 1.0 15 % more of the lesser known, 14 % fewer of the older titles users went on to like |
| `discover_gems_every` | 3 | against Discover alone recall@50 +.010 / +.026 at 150 / 400 entries |
| `next_up_order` | learned | its first 5 hold 65 % of the continuations begun next; newest-first rule 53 %, by prediction 40 % |

Every other setting stands in `src/malrec/config.py` with its measurement. The
first two rows and the fourth are from 800 whole lists no earlier run had read
(`experiments/results_audit_2026-12-22.txt`). All of them were moved up and
down once more on the renewed sample, chosen on one half of the held-out users
and confirmed on the other (`experiments/results_tune_2026-12-22.txt`): of 71
changes one held, Hidden Gems' novelty at 3.0.

## 5. Evaluation

**The benchmark** (`make bench`, [experiments/README.md](../experiments/README.md))
is the gate for every ranking change: frozen data, production code, held-out
users at 25 / 150 / 400 entries and with whole lists, one cutoff half a year
before the snapshot, so that nothing knows what came later.

**What the model adds** (rank correlation on the newest ratings, 2026-09-27):

| list entries | community score | mean + item bias | shipped |
|---|---|---|---|
| 10 | .438 | .447 | .454 |
| 60 | .443 | .450 | .479 |
| 150 | .493 | .493 | .512 |
| 400 | .517 | .514 | .562 |
| reference profile | .750 | .766 | .779 |

For most people that is 0.02-0.04 over the community score. The larger gain is
in retrieval, and for long, idiosyncratic histories.

**The learned orders** against the key alone, at one cutoff: Safe Bets'
recall@50 .114 / .134 / .149 -> .130 / .160 / .182 at 25 / 150 / 400 entries,
the tabs' first 50 together .142 / .183 / .198 -> .192 / .234 / .265
(2026-11-07, before the leak below was found).

**The monthly gate** (`malrec population refit`; `--dry-run` only reports). The
newest month's lists are the exam: the live state predates them, the candidate
and its learned orders are made without them. A model that has read a list
predicts it better (+.031 rho, 2027-01-01), so an exam on lists the candidate
knows says nothing. Two things are compared:

- *ratings*: the candidate fails if it loses more than .002 mean rho *and* more
  than one standard error;
- *lists*: every exam list is cut half a year ago and Safe Bets and Discover are
  built from it with either state. What counts is the share of the titles liked
  since that stand in the first 50. The candidate fails if it loses more than
  .01 and more than two standard errors. With the 107 usable lists of 2027-01-01
  that is .031: this check catches a broken order, not a slightly worse one.

The gate user vetoes a loss above .01 on their own 8 splits while the rating
exam is within two standard errors, and above .05 always. With fewer than 100
new lists their splits decide alone.

Every step runs in a process of its own (`parallel.apart`), which gives its
memory back: the two trainings of learned orders, one after the other in one
process, ran into the lab container's 5 GB.

**In use.** `malrec report` (admin panel) says what became of each tab's top 10
and of the cards seen, by account, and compares before and after
`learning_since`. `malrec eval-lists --cut DATE` asks the same around a date;
`malrec eval-prospective` scores predictions as they were shown against ratings
given later. `malrec learn-weights` estimates what relevance and novelty are
worth from the users' reactions and stays silent below 200 of them from 8
accounts with both kinds.

### What to keep in mind when reading a number

- **From 2026-10-10 to 2026-12-05 the benchmark's learned orders read the live
  catalogue** instead of the snapshot's. Re-measured since: Discover's and Safe
  Bets' weights, the memory mix, Hidden Gems. Not re-measured: the inputs and
  training variants of the rankers, and Up Next's order.
- **The learned orders are mostly consensus.** MAL's mean carries 48 % of Safe
  Bets' gain, the title's age 12 %, the number of scorers 10 %, the shown
  prediction 0.4 %; in Discover popularity and age lead, the prediction is
  under 1 % (live rankers, 2026-12-22). Not a weak prediction but another
  question: their labels say almost only whether a title was *begun*, which
  the prediction does not know, while among titles rated later the prediction
  tells liked from not liked better than the learned order (.75-.80 against
  .64-.67). `safe_bets_liked` brings it back in.
- **Their training looks back too far.** The median training cutoff is 4.5
  years ago, seen with today's score and popularity; a quarter of the pool had
  not aired then. Trained on the last half-year alone Discover finds half as
  much again, mostly this year's titles, and as many more bad picks
  (`ranker_train_window_days`); the owner decided against it (12-23).
- **Drops without a score are no labels**: 59 % of the sample's. As labels they
  cost Discover hits and save no bad picks (`ranker_unscored_drops`).
- **The same 364 held-out users decided almost every setting** until
  2026-12-22. On 893 unread ones December's aims held, one conclusion did not
  (Discover's novelty), and two draws of 300 to 500 contradicted each other at
  z +2.3 and -2.3: a close call needs more than one draw. The reference
  profile's 8 splits overlap, so its error bars flatter.
- **They all come from MAL's forum**, and the future is one half-year. More of
  them does not make them more like the app's users.
- **Consensus scores are today's**, in every evaluation. MAL publishes no
  history.

## 6. In the app

**"Why this?"** (`GET /explain/{mal_id}`) carries the whole derivation: both
models and their weights, the calibration, what pushes the prediction up or
down, the rated titles that vouch for it, and every term of the order on the
tabs sorted by them. A title's details show at most four reasons, for and
against, each marked as the user's own or the viewers', and the arithmetic
from the two models to the score behind a click; its rows add up to it.

The user's reasons come from their own ratings of a genre, theme, studio, era
or length (`taste.evidence_for`), not from the model's largest terms, of which
only 15 % were backed by those ratings: a line needs enough different series, a
clear difference, and has to survive Benjamini-Hochberg over all tests of the
list. The viewers' reasons are what moves the population model by 0.05 points
or more; its two readings of the user's own ratings (kNN, matrix factorisation)
are one line, viewers with the same taste like the title better, or less, than
others do. It is read from what they come to on the median well-known title:
their zero is not neutral, as the user's mean already holds the good titles
they mostly watch.

A title that follows one the user has scored names that score first, and on Up
Next the arithmetic has the step that counts it in (`surfaces.anchored`).

**Profile** (`taste.py`): one card per question, each only with what the list
supports; every series counts once. Labels a page should not announce about
someone never appear.

**Rating round** (below 60 ratings): the most-listed titles first. 15 ratings
on top of 10 double recall@50 in simulation; a "smart" order did worse.

**Watch together**: a shared list of two accounts, average without misery;
only predicted scores are shared.

## 7. Configuration

Settings live in `src/malrec/config.py`; its defaults are what production runs
on. An environment variable of the same name overrides one (with Docker, add
it to `docker-compose.yml`). `.env.example` lists what a deployment has to
set. The ones an operator may want besides:

| setting | default | note |
|---|---|---|
| `AUTO_APPROVE_LIMIT` | 0 | approve new accounts while fewer than this many are |
| `MAL_RPS` / `ANILIST_RPM` | 1.0 / 30 | request rates |
| `MIN_SCORING_USERS` | 2000 | the candidate pool's floor |
| `LEARNING_SINCE` | 2026-12-05 in compose | reactions count from this day; set it when the lists change |
| `TRAIN_WORKERS` | the lab's CPUs | processes for the monthly training |

## 8. The MAL API

- A **public** list needs only the `X-MAL-CLIENT-ID` header; that is how the
  sample is read. Signing in, private lists and writes use OAuth.
- `limit` is at most 1000 on lists, 500 on rankings, 100 on search;
  `/anime/{id}` returns at most 10 recommendations.
- The OpenAPI spec is embedded in the page at
  `myanimelist.net/apiconfig/references/api/v2` as `__redoc_state`.

## 9. Operations

### Local development

```bash
make db-up                    # just Postgres
make install && make init     # venv + migrations
make serve                    # API on :8000 (ENABLE_DOCS=true for /docs)
make worker                   # background tasks - or TASKS_INLINE=true for `serve` alone
make app-dev                  # Vite dev server on :5173, proxying to :8000
make test-db && make check    # lint and tests on a throwaway Postgres (port 5434)
```

`make dev-test` runs the suite on the server against a copy of last night's
backup, never the live database. `make audit` runs ruff's security rules,
bandit, vulture, pip-audit, npm audit, semgrep and gitleaks into `audit/`
(not tracked). `make sim-up` serves the real app on a copy of the database.

On GitHub, `.github/workflows/vulnerabilities.yml` builds the three images every
morning and reads them against the known vulnerabilities; a run fails when
something serious and fixable is new. Dependabot names newer base images, npm
packages and actions (`.github/dependabot.yml`), CodeQL reads the code.

### Services

The API only enqueues; the `worker` runs one task per user at a time. The API
keeps up to 16 users' models in memory (~20 MB each). Everything but the app
binds to loopback; put a TLS-terminating reverse proxy in front of `app`. nginx
decides the client address the rate limits key on and replaces any
`X-Forwarded-For` a client sent. Services are CPU- and memory-capped, without
Linux capabilities; the `lab` mounts the tree read-only except `experiments/`.

`eligible_candidates()` is the one definition of what may be recommended to a
user, for the API, the CLI and the evaluation alike.

Migrations (`db/migrations`) run at every API start, each once, by a hash of
its text, under an advisory lock and a 15-second lock timeout.

### Scheduled jobs (`scripts/malrec.cron`)

| when | job | cost |
|---|---|---|
| nightly 03:00 | `scripts/nightly.sh`, one after the other, about 35 minutes: | |
| | the population sample (section 1) | ~1,000 MAL requests |
| | on Mondays MAL's data on every anime, announcements, AniList for what airs | ~65-100 MAL requests |
| | the titles of this season, the next and the last one; every approved account's list; a full rebuild for those that changed, Up Next, Side Stories, This Season and Coming Soon for the others | 3 MAL requests, 1-2 per user, plus new titles |
| nightly 04:15 | `scripts/backup.sh`: `pg_dump -Fc`, read back, 7 kept, skipped below 20 GB free | ~340 MB each |
| 1st, 05:00 | `scripts/monthly_refresh.sh`: AniList for the whole catalogue (~15 minutes), new population model and learned orders (Safe Bets, Discover, Up Next), exam, rebuilds, report. Started every night, it ends at once when the month is done | ~430 AniList requests |

A show is in This Season the morning after it has begun and 100 people have
scored it, mostly a day or two after its first episode. Let a host that updates
itself do so, and restart, before 03:00, and keep the hour before that free:
daylight saving skips or repeats it.

The MAL jobs share a lock. Dumps are not encrypted; only the MAL tokens inside
are, with `TOKEN_KEY` from `.env`, which the dumps do not contain: keep a copy
elsewhere. Restore a dump with:

```bash
docker compose stop api worker
scripts/restore.sh backups/malrec-YYYY-MM-DD.dump malrec --clean --if-exists
docker compose start api worker
```

It fills the materialized views after an ANALYZE; a plain `pg_restore` plans
them blind and runs for more than 20 minutes.

`scripts/deploy.sh` (`make dev-up`) tries the migrations on a copy of the last
backup, dumps the live database, and rolls the images back if the new
containers are not healthy within three minutes. The cron jobs run on the
synced tree, so after a rollback they run the new code until the old one is
synced again.

### Admin e-mails

With `SMTP_HOST` and `ADMIN_EMAIL` set, `malrec.notify` mails the admin when an
account waits for approval, when background tasks or a nightly job failed, and
the result of the weekly and monthly refresh. Each event is mailed once
(`notification` table); `malrec notify test --all` sends a sample of every
kind.
