// A title's details, in the order one asks: what it is, how much it is likely
// to be liked, what to do with it, the story, why it is here. The arithmetic
// behind the estimate and similar titles open on a click.
import { useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { api, ApiError, type Breakdown, type Reason, type Recommendation, type SimilarHit } from './api'
import { compact, LineSkeleton, RateControl, unaired, useSeason } from './components'
import { atRest, Drawer } from './drawer'
import { CONSENSUS, nameOf, OpenTitle, POPULARITY, startsWith, TitleLink, withTitles } from './explain'
import { useI18n } from './i18n'

/** Facts in one line, broken between them and never inside one. */
function Facts({ items, className }: { items: (ReactNode | null | undefined | false)[]; className?: string }) {
  const shown = items.filter(Boolean)
  if (!shown.length) return null
  return (
    <span className={`facts${className ? ` ${className}` : ''}`}>
      {shown.map((x, k) => <span key={k}>{x}{k < shown.length - 1 ? ' ·' : ''}</span>)}
    </span>
  )
}

/** Who wrote or supplied the text, which MAL appends as its last paragraph. */
const CREDIT = /^[[(]\s*(written by|source|adapted from)\b[^\])]*[\])]\.?$/i

/** Five lines and "read more"; a text only a line or two longer is shown whole. */
function Story({ text }: { text: string }) {
  const { t } = useI18n()
  const ref = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  const [long, setLong] = useState(true)
  const parts = text.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean)

  useLayoutEffect(() => {
    const el = ref.current
    if (!el || open) return
    const measure = () => {
      // the dialog is not open yet when this first runs: no height says nothing
      if (!el.clientHeight) return
      const had = el.classList.contains('clamp')
      el.classList.add('clamp')
      const more = el.scrollHeight - el.clientHeight
      const line = parseFloat(getComputedStyle(el).lineHeight) || 24
      if (!had) el.classList.remove('clamp')
      setLong(more > 2.5 * line)
    }
    measure()
    const seen = new ResizeObserver(measure)      // a turned phone, the web font
    seen.observe(el)
    return () => seen.disconnect()
  }, [open, text])

  return (
    <section>
      <h3>{t('Story')}</h3>
      {/* MAL's synopses are English in either language of the app */}
      <div ref={ref} lang="en" className={`d-story${long && !open ? ' clamp' : ''}`}>
        {parts.map((p, k) => <p key={k} className={CREDIT.test(p) ? 'credit' : undefined}>{p}</p>)}
      </div>
      {long && (
        <button className="button-link d-more" aria-expanded={open} onClick={() => setOpen(!open)}>
          {t(open ? 'd.less' : 'd.more')}
        </button>
      )}
    </section>
  )
}

/** One reason: for or against, from the user's own list or from viewers. */
interface Line { key: string; up: boolean; mine: boolean; text: ReactNode }

const REASONS_SHOWN = 4

/** One of each side in turn, the user's own first. */
function inTurn(xs: Line[]): Line[] {
  const mine = xs.filter((x) => x.mine), theirs = xs.filter((x) => !x.mine)
  return Array.from({ length: Math.max(mine.length, theirs.length) }, (_, k) => [mine[k], theirs[k]])
    .flat().filter(Boolean)
}

/** The strongest reasons, at most four: what speaks for the title, then what
 *  speaks against it - always at least one of those if there is any, and two
 *  if the estimate is below the user's average. */
function pick(lines: Line[], low: boolean): Line[] {
  const pros = inTurn(lines.filter((x) => x.up)), cons = inTurn(lines.filter((x) => !x.up))
  const against = Math.min(cons.length, Math.max(low ? 2 : 1, REASONS_SHOWN - pros.length))
  return [...pros.slice(0, REASONS_SHOWN - against), ...cons.slice(0, against)]
}

function useLines(b: Breakdown | null | undefined, reasons: Reason[], surface: string): Line[] {
  const { t, label } = useI18n()
  if (!b) return []
  const lines: Line[] = []
  const prev = b.previous
  const cont = reasons.find((r): r is Extract<Reason, { kind: 'continues' }> => r.kind === 'continues')
  // the part before, or what of the series put it on this tab: with the
  // user's score, or finished without one and then with nothing to quote
  const part = prev ?? cont
  if (part) {
    const key = prev ? (prev.relation === 'side_story' ? 'd.side_of' : 'd.previous')
      : surface === 'coming_soon' ? 'd.new_part' : surface === 'side_stories' ? 'd.side_of' : 'd.previous'
    const low = !!part.your_score && part.your_score < b.your_mean
    lines.push({ key: 'part', up: !low, mine: true,
      text: withTitles(t(`${key}${!part.your_score ? '_done' : low ? '_low' : ''}`, { s: part.your_score }),
        prev ? <TitleLink of={prev} /> : nameOf(part)) })
  }
  for (const e of b.evidence ?? []) {
    const name = label(e.label)
    lines.push({ key: `${e.kind}:${e.name}`, up: e.lift > 0, mine: true,
      text: withTitles(t(e.lift > 0 ? 'd.ev_up' : 'd.ev_down', { d: Math.abs(e.lift).toFixed(1) }),
        name.charAt(0).toUpperCase() + name.slice(1)) })
  }
  const liked = b.because_you_liked
    .filter((l) => l.your_score > b.your_mean && l.mal_id !== prev?.mal_id).slice(0, 2)
  if (liked.length) {
    lines.push({ key: 'fans', up: true, mine: false, text: (
      <>{t('d.fans')}{' '}
        {liked.map((l, k) => (
          <span key={l.mal_id}>
            <b><TitleLink of={l} /></b>{'\u00a0'}({l.your_score}){k < liked.length - 1 ? ` ${t('and')} ` : ''}
          </span>
        ))}
      </>
    ) })
  }
  const say = (s: string) => { const x = label(s); return x.charAt(0).toUpperCase() + x.slice(1) }
  for (const [side, up] of [['up', true], ['down', false]] as const) {
    const said = (b.sides?.population[side] ?? []).filter((d) => !POPULARITY.has(d.label))
    // what viewers like the user say before what everyone does, and of that
    // one line: MAL's and AniList's scores say the same thing
    for (const d of [...said.filter((x) => !CONSENSUS.has(x.label)),
      ...said.filter((x) => CONSENSUS.has(x.label)).slice(0, 1)]) {
      lines.push({ key: `${side}:${d.label}`, up, mine: false, text: say(d.label) })
    }
  }
  return lines
}

const signed = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`
const tone = (v: number) => (v >= 0 ? 'pos' : 'neg')

/** From the two models to the score shown, one step a row; every row adds up
 *  to the last. On the tabs sorted by more than that, the way to the place. */
function Arithmetic({ b, surface, rank }: { b: Breakdown; surface: string; rank: number }) {
  const { t } = useI18n()
  const p = Math.round(b.personal_share * 100)
  const trim = b.shown - b.raw
  const anchor = b.previous ? b.anchor : null
  const total = anchor?.shown ?? b.shown
  const r = b.ranking
  const terms = r ? [
    { key: 'relevance', v: r.relevance_bonus },
    { key: 'novelty', v: r.novelty_bonus },
    { key: 'memory', v: r.memory_bonus ?? 0 },
    { key: 'learned', v: r.learned_bonus ?? 0 },
    { key: 'liked', v: r.liked_bonus ?? 0 },
    { key: 'popularity', v: r.popularity_bonus ?? 0 },
    { key: 'passed', v: r.passed_over ?? 0 },
    ...(r.risk_parts
      ? Object.entries(r.risk_parts).map(([k, v]) => ({ key: `risk_${k}`, v }))
      : [{ key: 'risk', v: r.risk_penalty ?? 0 }]),
  ].sort((x, y) => Math.abs(y.v) - Math.abs(x.v)) : []
  const large = terms.filter((a) => Math.abs(a.v) >= 0.05)
  const rest = terms.filter((a) => Math.abs(a.v) < 0.05).reduce((s, a) => s + a.v, 0)

  return (
    <>
      <table className="d-sum">
        <tbody>
          {b.personal !== null && (
            <tr><td><i className="you" />{t('d.c_you')}</td><td>{b.personal.toFixed(2)}</td></tr>
          )}
          <tr><td><i />{t('d.c_them')}</td><td>{b.population.toFixed(2)}</td></tr>
          {b.personal !== null && (
            <tr className="step">
              <td>{t(p === 50 ? 'd.c_half' : 'd.c_mixed', { p, q: 100 - p })}</td><td>{b.raw.toFixed(2)}</td>
            </tr>
          )}
          {Math.abs(trim) >= 0.005 && (
            <tr>
              <td>{t(`d.c_trim${b.calibration.source === 'population' ? '_pop' : ''}_${trim < 0 ? 'down' : 'up'}`)}</td>
              <td className={tone(trim)}>{signed(trim)}</td>
            </tr>
          )}
          {anchor && b.previous && (
            <tr>
              <td>{withTitles(t('d.c_anchor', { s: b.previous.your_score }), nameOf(b.previous))}</td>
              <td className={tone(anchor.shown - b.shown)}>{signed(anchor.shown - b.shown)}</td>
            </tr>
          )}
          <tr className="total"><td>{t('d.c_total')}</td><td>{total.toFixed(2)}</td></tr>
        </tbody>
      </table>
      {b.personal === null && <p className="d-foot">{t('why2.only_them')}</p>}

      {rank > 0 && r?.order_score !== undefined && (
        <>
          <h4>{t('why2.place', { n: rank, s: t(`tab.${surface}`) })}</h4>
          <table className="d-sum">
            <tbody>
              <tr><td>{t('d.p_estimate')}</td><td>{(r.predicted ?? b.shown).toFixed(2)}</td></tr>
              {large.map((a) => (
                <tr key={a.key}>
                  <td>{t(a.key.startsWith('risk_') ? `why2.${a.key}` : `why2.${a.key}_${a.v >= 0 ? 'up' : 'down'}`)}</td>
                  <td className={tone(a.v)}>{signed(a.v)}</td>
                </tr>
              ))}
              {Math.abs(rest) >= 0.005 && (
                <tr><td>{t('d.p_rest')}</td><td className={tone(rest)}>{signed(rest)}</td></tr>
              )}
              <tr className="total"><td>{t('d.p_order')}</td><td>{r.order_score.toFixed(2)}</td></tr>
            </tbody>
          </table>
        </>
      )}
      {rank > 0 && surface === 'next_up' && (
        <>
          <h4>{t('why2.place', { n: rank, s: t('tab.next_up') })}</h4>
          <p className="d-foot">{t('why2.place_next_up')}</p>
        </>
      )}
    </>
  )
}

/** "Why this?": the strongest reasons, and the arithmetic behind a click. */
function Why({ item, user, surface, rated }: {
  item: Recommendation; user: string; surface: string; rated: number | null
}) {
  const { t } = useI18n()
  const [b, setB] = useState<Breakdown | null | undefined>(undefined)
  const reasons = item.reasons ?? []
  const onList = item.rank > 0
  // a later season scored as where the series starts: that part's breakdown
  const mal_id = startsWith(reasons)?.mal_id ?? item.mal_id
  const soon = unaired(item)

  useEffect(() => {
    let alive = true
    setB(undefined)
    // rank 0 = looked up (search, a tag, a similar title): the general calibration applies
    api.explain(user, mal_id, surface, onList).then(atRest)
      .then((r) => alive && setB(r)).catch(() => alive && setB(null))
    return () => { alive = false }
  }, [user, mal_id, surface, onList])

  const all = useLines(b, reasons, surface)
  const total = b ? (b.previous && b.anchor ? b.anchor.shown : b.shown) : null
  const lead = b && total !== null ? total - b.your_mean : 0
  const lines = pick(all, lead < 0)

  return (
    <>
      <section>
        <h3>{t(onList ? 'Why this?' : rated ? 'why.h_rated' : 'why.h_browse')}</h3>
        {/* a looked-up title the user has not rated: the answer first */}
        {b && !onList && !rated && !soon && (
          <p className="d-verdict">
            {t(lead >= 1 ? 'd.v_up2' : lead >= 0.4 ? 'd.v_up' : lead <= -1 ? 'd.v_down2'
              : lead <= -0.4 ? 'd.v_down' : 'd.v_even', { m: b.your_mean.toFixed(2) })}
          </p>
        )}
        {b === undefined && <LineSkeleton n={4} label={t('Loading…')} />}
        {b === null && <p className="surface-note">{t('why.none')}</p>}
        {b && !lines.length && <p className="surface-note">{t('d.none')}</p>}
        {lines.length > 0 && (
          <ul className="d-why">
            {lines.map((x) => (
              <li key={x.key}>
                <span className={x.up ? 'sgn-up' : 'sgn-down'}>{x.up ? '+' : '−'}</span>
                <span>{x.text}</span>
                <span className={x.mine ? 'who you' : 'who'}>{t(x.mine ? 'd.you' : 'd.them')}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
      {/* what has not aired is not scored on its card either */}
      {b && total !== null && !soon && (
        <details className="d-fold">
          <summary>{t(rated ? 'd.calc_rated' : 'd.calc', { p: total.toFixed(1) })}</summary>
          <Arithmetic b={b} surface={surface} rank={item.rank} />
        </details>
      )}
    </>
  )
}

/** Similar titles, asked for when opened. */
function Similar({ mal_id }: { mal_id: number }) {
  const { t } = useI18n()
  const open = useContext(OpenTitle)
  const [hits, setHits] = useState<SimilarHit[] | null | undefined>(undefined)

  function load() {
    setHits(undefined)
    api.similar(mal_id).then(setHits).catch(() => setHits(null))
  }

  return (
    <details className="d-fold" onToggle={(e) => { if (e.currentTarget.open && !hits) load() }}>
      <summary>{t('d.similar')}</summary>
      {hits === undefined && <LineSkeleton n={5} label={t('Loading…')} />}
      {hits === null && <p className="surface-note">{t('d.similar_err')}</p>}
      {hits?.length === 0 && <p className="surface-note">{t('d.similar_none')}</p>}
      {!!hits?.length && (
        <div className="results tag-results">
          {hits.map((s) => (
            <button key={s.mal_id} onClick={() => open?.(s.mal_id, 'similar')}>
              {s.picture_medium && <img src={s.picture_medium} alt="" />}
              <span>
                <span className="t">{nameOf(s)}</span><br />
                <span className="s">
                  {t('{p}% match', { p: (s.similarity * 100).toFixed(0) })}
                  {s.mal_mean ? ` · ★ ${s.mal_mean.toFixed(2)}` : ''}
                </span>
              </span>
            </button>
          ))}
        </div>
      )}
    </details>
  )
}

const FORMATS: Record<string, string> = {
  tv: 'TV', ona: 'ONA', ova: 'OVA', special: 'Special', tv_special: 'TV-Special', movie: 'Film',
}

export function Details({ item, user, surface, from, canRate, onClose, onBack, onRated, onStatus }: {
  item: Recommendation
  user: string
  surface: string
  /** 'search', 'tag' or 'similar' when opened from there, else the tab's card */
  from?: string
  canRate: boolean
  onClose: () => void
  onBack?: () => void
  onRated: (mal_id: number) => void
  /** the list status or score changed here: the card on the page shows it too */
  onStatus: (mal_id: number, status: string | null, score: number) => void
}) {
  const { t, label, lang } = useI18n()
  const season = useSeason()
  const [score, setScore] = useState(item.list_score ?? 0)
  const [status, setStatus] = useState<string | null>(item.list_status ?? null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)

  const soon = unaired(item)
  const predicted = Number.isFinite(item.predicted_score) && !soon ? item.predicted_score : null
  const rated = score > 0 ? score : null
  const planned = status === 'plan_to_watch'
  const reasons = item.reasons ?? []
  const start = startsWith(reasons)
  const coming = reasons.find((r): r is Extract<Reason, { kind: 'coming' }> => r.kind === 'coming')
  const likely = item.likely
  const cover = item.picture_large ?? item.picture_medium

  function changed(st: string | null, sc: number) {
    setStatus(st)
    setScore(sc)
    onStatus(item.mal_id, st, sc)
  }

  async function togglePlan() {
    setBusy(true)
    setMsg(null)
    try {
      const r = planned ? await api.unqueue(item.mal_id, from ?? surface)
        : await api.queue(item.mal_id, from ?? surface)
      changed(r.list_status, score)
    } catch (e) {
      setMsg(e instanceof ApiError ? e.message : t('Could not reach MyAnimeList.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Drawer label={nameOf(item)} className="details" onClose={onClose} onBack={onBack}>
      <header className="d-head">
        {cover && <img src={cover} alt="" />}
        <div>
          <h2>{nameOf(item)}</h2>
          {item.title_en && item.title !== item.title_en && <p className="orig" lang="ja-Latn">{item.title}</p>}
          <Facts items={[
            item.media_type && (FORMATS[item.media_type] ?? item.media_type.toUpperCase()),
            item.media_type !== 'movie' && item.num_episodes ? `${item.num_episodes} ${t('ep')}` : null,
            season(item), item.mal_studios?.[0],
          ]} />
          <Facts className="muted" items={(item.mal_genres ?? []).map(label)} />
          {coming && (
            <p className="coming">
              {coming.date
                ? t('starts', { d: new Date(coming.date).toLocaleDateString(lang === 'de' ? 'de-DE' : 'en-GB',
                    { day: 'numeric', month: 'short', year: 'numeric' }) })
                : t('tba')}
            </p>
          )}
          {status && !planned && !rated && <p>{t('hero.on_list', { s: t(`status.${status}`) })}</p>}
        </div>
      </header>

      {(!soon || item.mal_mean != null) && (
        <div className="d-scores">
          {!soon && (
            <div className="you">
              <b>{rated ?? predicted?.toFixed(1) ?? '—'}</b>
              <div>
                <strong>{t(rated ? 'hero.your_rating' : 'card.for_you')}</strong>
                {rated ? predicted !== null && <Facts items={[t('hero.predicted', { p: predicted.toFixed(1) })]} />
                  : likely && (
                    <span title={t('likely.title')}>
                      <Facts items={[
                        t(likely.low === likely.high ? 'd.likely1' : 'd.likely', { lo: likely.low, hi: likely.high }),
                        t('d.p9', { p: Math.round(likely.p9 * 100) }),
                      ]} />
                    </span>
                  )}
              </div>
            </div>
          )}
          {item.mal_mean != null && (
            <div>
              <b>{item.mal_mean.toFixed(2)}</b>
              <div>
                <strong>MyAnimeList</strong>
                <Facts items={[
                  item.mal_popularity && t('d.pop', { n: item.mal_popularity }),
                  item.mal_num_list_users && compact(item.mal_num_list_users, lang),
                ]} />
              </div>
            </div>
          )}
        </div>
      )}
      {start && (
        <p className="d-note">{withTitles(t(start.begun ? 'd.goes_on_with' : 'd.starts_with'), <TitleLink of={start} />)}</p>
      )}

      <div className="d-act">
        {canRate && (!status || planned) && (
          <button className={planned ? 'planned' : 'primary'} onClick={togglePlan} disabled={busy}
                  title={planned ? t('queue.remove') : t('queue.add')}>
            {busy ? '…' : planned ? t('✓ Planned') : t('+ Plan to watch')}
          </button>
        )}
        {canRate && !soon && (
          <RateControl item={{ ...item, list_score: score }}
                       onRated={(s, st) => { changed(st, s); onRated(item.mal_id) }} />
        )}
        <a href={`https://myanimelist.net/anime/${item.mal_id}`} target="_blank" rel="noreferrer">MyAnimeList ↗</a>
      </div>
      {msg && <div className="card-msg d-msg">{msg}</div>}

      {item.synopsis && <Story text={item.synopsis} />}
      <Why item={item} user={user} surface={surface} rated={rated} />
      <Similar mal_id={item.mal_id} />
    </Drawer>
  )
}
