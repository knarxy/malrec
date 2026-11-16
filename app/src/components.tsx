import { type ReactNode, useCallback, useEffect, useRef, useState } from 'react'
import {
  api, ApiError, type Breakdown, type Evidence, type Filters,
  type Recommendation, type SearchHit, type SimilarHit,
} from './api'
import { Likely, POPULARITY, Reasons, Why } from './explain'
import { useI18n } from './i18n'
import { TagLink } from './tags'
import { effectiveTheme, setTheme, type Theme } from './theme'
import { track, whenSeen } from './usage'

const SEASONS: Record<string, [string, string]> = {
  winter: ['Winter', 'Winter'], spring: ['Spring', 'Frühling'],
  summer: ['Summer', 'Sommer'], fall: ['Fall', 'Herbst'],
}

function useSeason() {
  const { lang } = useI18n()
  return (r: Recommendation): string | null => {
    if (!r.season_year) return null
    const s = r.season ? SEASONS[r.season]?.[lang === 'de' ? 1 : 0] ?? r.season : null
    return s ? `${s} ${r.season_year}` : `${r.season_year}`
  }
}

function unaired(r: Recommendation): boolean {
  return (r.reasons ?? []).some((x) => x.kind === 'coming')
    || (r as unknown as { status?: string }).status === 'not_yet_aired'
}

/** 1-10 score picker that writes to MyAnimeList. */
export function RateControl({
  item, onRated,
}: {
  item: Recommendation
  onRated: (score: number, status: string | null) => void
}) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)
  const score = item.list_score ?? 0

  async function set(v: number) {
    setBusy(true)
    setMsg(null)
    try {
      const r = await api.rate(item.mal_id, v)
      onRated(r.list_score, r.list_status)
    } catch (e) {
      setMsg(e instanceof ApiError ? e.message : t('Could not reach MyAnimeList.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="rate" title={t('rate.title')}>
      <select
        value={score || ''}
        disabled={busy}
        aria-label={t('Rate')}
        onChange={(e) => set(Number(e.target.value))}
      >
        <option value="" disabled>{score ? t('Rated {n}', { n: score }) : t('Seen it? Rate it')}</option>
        {[10, 9, 8, 7, 6, 5, 4, 3, 2, 1].map((v) => (
          <option key={v} value={v}>({v}) {t(`score.${v}`)}</option>
        ))}
        {score > 0 && <option value={0}>{t('Clear score')}</option>}
      </select>
      {msg && <div className="card-msg">{msg}</div>}
    </div>
  )
}

/** 2,2 Mio. / 615 Tsd. (en: 2.2M / 615K) */
function compact(n: number, lang: string): string {
  const de = lang === 'de'
  const fmt = (x: number, d: number) => x.toLocaleString(de ? 'de-DE' : 'en-GB', { maximumFractionDigits: d })
  if (n >= 1e6) return de ? `${fmt(n / 1e6, 1)} Mio.` : `${fmt(n / 1e6, 1)}M`
  if (n >= 1e3) return de ? `${fmt(n / 1e3, 0)} Tsd.` : `${fmt(n / 1e3, 0)}K`
  return fmt(n, 0)
}

export function Card({
  item, surface, user, onOpen, canQueue, onRated,
}: {
  item: Recommendation
  surface: string
  user: string
  onOpen: (r: Recommendation) => void
  /** true only when signed in with MyAnimeList and looking at your own list:
      every action on the card (plan, rate, Not for me) needs it */
  canQueue: boolean
  onRated: (mal_id: number) => void
}) {
  const { t, label, lang } = useI18n()
  const season = useSeason()
  const [dismissed, setDismissed] = useState(false)
  const [listStatus, setListStatus] = useState<string | null>(item.list_status ?? null)
  const [score, setScore] = useState<number>(item.list_score ?? 0)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const ref = useRef<HTMLElement>(null)

  // a card counts as seen after a second at least half on screen (own lists only)
  useEffect(() => {
    if (!canQueue || !ref.current) return
    return whenSeen(ref.current, () =>
      track({ kind: 'card_seen', surface, mal_id: item.mal_id, rank: item.rank }))
  }, [canQueue, surface, item.mal_id, item.rank])

  async function dismiss() {
    setBusy(true)
    try {
      if (dismissed) {
        await api.undoFeedback(user, item.mal_id)
        setDismissed(false)
      } else {
        await api.feedback(user, item.mal_id, 'not_interested', surface)
        setDismissed(true)
      }
    } finally {
      setBusy(false)
    }
  }

  async function toggleQueue() {
    setBusy(true)
    setMessage(null)
    try {
      const r = listStatus === 'plan_to_watch'
        ? await api.unqueue(item.mal_id, surface)
        : await api.queue(item.mal_id, surface)
      setListStatus(r.list_status)
    } catch (e) {
      setMessage(e instanceof ApiError ? e.message : t('Could not reach MyAnimeList.'))
    } finally {
      setBusy(false)
    }
  }

  const planned = listStatus === 'plan_to_watch'
  // Anything else on the list (watching, completed, ...) is not ours to touch.
  const otherStatus = listStatus && !planned ? t(`status.${listStatus}`) : null
  const eps = item.media_type === 'movie' ? t('Film')
    : item.num_episodes ? `${item.num_episodes} ${t('ep')}` : null
  const bits = [season(item), eps, item.mal_studios?.[0]].filter(Boolean)

  const members = item.mal_num_list_users ? compact(item.mal_num_list_users, lang) : null
  const title = item.title_en || item.title

  return (
    <article ref={ref} className={`card${dismissed ? ' dismissed' : ''}${score ? ' rated' : ''}`}>
      <div className="card-head">
        <span className="card-rank">#{item.rank}</span>
        <div className="card-title">
          <h3><button className="title-link" onClick={() => onOpen(item)}>{title}</button></h3>
          <div className="meta">{bits.join(' · ')}</div>
        </div>
        <div className="card-scores">
          {/* an unaired title has no community score or ratings yet, so the
              model's number for it means little; coming_soon is ordered by date */}
          {!unaired(item) && (
            <div className="score you" title={t('predicted score for you')}>
              <b>{item.predicted_score.toFixed(1)}</b><span>{t('card.for_you')}</span>
            </div>
          )}
          {item.mal_mean != null && (
            <div className="score">
              <b>{item.mal_mean.toFixed(2)}</b>
              <span>MAL{members ? ` · ${members}` : ''}</span>
            </div>
          )}
        </div>
      </div>
      {item.mal_genres?.length > 0 && (
        <div className="card-genres">{item.mal_genres.slice(0, 4).map(label).join(' · ')}</div>
      )}
      <div className="card-body">
        <button className="cover" onClick={() => onOpen(item)} aria-label={title}>
          {item.picture_large || item.picture_medium ? (
            <img src={item.picture_large ?? item.picture_medium!} alt="" loading="lazy" />
          ) : null}
        </button>
        <Reasons item={item} />
      </div>
      {message && <div className="card-msg">{message}</div>}
      <div className="card-actions">
        {canQueue && !otherStatus && (
          <button
            className={planned ? 'planned' : 'primary'}
            onClick={toggleQueue}
            disabled={busy}
            title={planned ? t('queue.remove') : t('queue.add')}
          >
            {busy ? '…' : planned ? t('✓ Planned') : t('+ Plan to watch')}
          </button>
        )}
        {canQueue && otherStatus && (
          <button disabled title={t('Already on your MyAnimeList')}>
            {t('On list: {s}', { s: otherStatus })}
          </button>
        )}
        {canQueue && !unaired(item) && (
          <RateControl
            item={{ ...item, list_score: score }}
            onRated={(s, st) => { setScore(s); setListStatus(st); onRated(item.mal_id) }}
          />
        )}
        {/* feedback always goes to the signed-in account, so an admin
            looking at someone else's lists must not get the button */}
        {canQueue && (
          <button onClick={dismiss} disabled={busy}>
            {dismissed ? t('Undo') : t('Not for me')}
          </button>
        )}
        <button className="link" onClick={() => onOpen(item)}>{t('card.full_why')}</button>
      </div>
    </article>
  )
}

export function Skeletons({ n = 8 }: { n?: number }) {
  return (
    <div className="grid">
      {Array.from({ length: n }, (_, i) => <div className="skeleton" key={i} />)}
    </div>
  )
}

function Signed({ v }: { v: number }) {
  return <span className={v >= 0 ? 'pos' : 'neg'}>{v >= 0 ? '+' : '−'}{Math.abs(v).toFixed(2)}</span>
}

/** Light/dark switch. Before the first click the page follows the system. */
export function ThemeToggle({ onChange }: { onChange?: (t: Theme) => void }) {
  const { t } = useI18n()
  const [theme, setState] = useState<Theme>(effectiveTheme)
  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-color-scheme: dark)')
    if (!mq) return
    const follow = () => setState(effectiveTheme())
    mq.addEventListener('change', follow)
    return () => mq.removeEventListener('change', follow)
  }, [])
  const next: Theme = theme === 'dark' ? 'light' : 'dark'
  const name = t(next === 'dark' ? 'theme.to_dark' : 'theme.to_light')
  return (
    <button className="bar-btn icon-btn" aria-label={name} title={name}
            onClick={() => { setTheme(next); setState(next); onChange?.(next) }}>
      {theme === 'dark' ? (
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
             strokeLinecap="round" aria-hidden="true">
          <circle cx="12" cy="12" r="4.5" />
          <path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8" />
        </svg>
      ) : (
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
             strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" />
        </svg>
      )}
    </button>
  )
}

/** The app icon: a flat tile with the m. */
export function BrandMark({ size = 30 }: { size?: number }) {
  return (
    <svg className="brand-mark" width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <rect width="64" height="64" rx="10" fill="var(--accent)" />
      <path d="M17 46V24.5h6.2l.4 3.1c1.6-2.4 4-3.6 6.9-3.6 3 0 5.1 1.3 6.2 3.8 1.7-2.5 4.2-3.8 7.4-3.8 4.6 0 7 2.9 7 8.4V46h-6.6V33.3c0-2.6-1-3.9-3.1-3.9-2.2 0-3.6 1.5-3.6 4.3V46h-6.6V33.3c0-2.6-1-3.9-3.1-3.9-2.2 0-3.6 1.5-3.6 4.3V46z" fill="var(--on-accent)" />
    </svg>
  )
}

function Arrow({ up }: { up: boolean }) {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke={up ? 'var(--good)' : 'var(--warn)'}
         strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={up ? 'M12 19V5M6 11l6-6 6 6' : 'M12 5v14M6 13l6 6 6-6'} />
    </svg>
  )
}

type Side = { up: { label: string }[]; down: { label: string }[] }


function VoiceReasons({ side, extra }: { side: Side | null | undefined; extra?: ReactNode }) {
  const { label } = useI18n()
  const up = side?.up.filter((d) => !POPULARITY.has(d.label)) ?? []
  const down = side?.down.filter((d) => !POPULARITY.has(d.label)) ?? []
  return (
    <ul>
      {up.slice(0, 3).map((d) => (
        <li key={`u${d.label}`}><span className="sgn-up">+</span><span>{label(d.label)}</span></li>
      ))}
      {extra}
      {down.slice(0, 2).map((d) => (
        <li key={`d${d.label}`}><span className="sgn-down">−</span><span>{label(d.label)}</span></li>
      ))}
    </ul>
  )
}

/** The personal voice: what the user's own ratings clearly say about the
 *  title's attributes, pros first, each with how many series back it. */
function EvidenceLines({ items }: { items: Evidence[] }) {
  const { t, label, lang } = useI18n()
  if (!items.length) return <p className="ev-none">{t('why2.ev_none')}</p>
  const num = (x: number) => Math.abs(x).toLocaleString(lang === 'de' ? 'de-DE' : 'en-GB',
    { minimumFractionDigits: 1, maximumFractionDigits: 1 })
  const sorted = [...items.filter((e) => e.lift > 0), ...items.filter((e) => e.lift <= 0)]
  return (
    <ul>
      {sorted.map((e) => {
        const up = e.lift > 0
        return (
          <li key={`${e.kind}:${e.name}`}>
            <span className={up ? 'sgn-up' : 'sgn-down'}>{up ? '+' : '−'}</span>
            <span>
              {e.kind === 'theme' ? <TagLink tag={e.name}>{label(e.label)}</TagLink> : label(e.label)}{' '}
              <b className={up ? 'sgn-up' : 'sgn-down'}>{up ? '+' : '−'}{num(e.lift)}</b>
              <span className="ev-n">{t('why2.ev_series', { n: e.series })}</span>
            </span>
          </li>
        )
      })}
    </ul>
  )
}

/** "Why this?" as two voices: what your preferences say, what viewers with
 *  your taste say, how the two are weighed into the shown score, and what
 *  moves the title within its list. */
function WhyPanel({ user, mal_id, surface, rank, rated }: {
  user: string; mal_id: number; surface: string; rank: number
  rated: number | null           // the user's own score for the title, if any
}) {
  const { t } = useI18n()
  const [b, setB] = useState<Breakdown | null | undefined>(undefined)
  const onList = rank > 0
  // opened from search, a tag or similar titles: the user looked it up, nothing
  // recommended it - the panel answers "is it for me?" instead of "why this?"
  const browsed = !onList

  useEffect(() => {
    let alive = true
    setB(undefined)
    // rank 0 = opened from search, where the general calibration applies
    api.explain(user, mal_id, surface, onList)
      .then((r) => alive && setB(r)).catch(() => alive && setB(null))
    return () => { alive = false }
  }, [user, mal_id, surface, onList])

  if (b === undefined) return <p className="surface-note">{t('Loading…')}</p>
  if (b === null) return <p className="surface-note">{t('why.none')}</p>
  const p = b.personal !== null ? Math.round(b.personal_share * 100) : 0
  const liked = b.because_you_liked.filter((l) => l.your_score > b.your_mean).slice(0, 2)
  const evidence = b.evidence ?? []
  // recommended although everything the ratings clearly say is against it
  const against = evidence.length > 0 && evidence.every((e) => e.lift < 0)
  const trim = b.shown - b.raw
  const r = b.ranking
  const adjustments = r ? [
    { key: 'relevance', v: r.relevance_bonus },
    { key: 'novelty', v: r.novelty_bonus },
    { key: 'memory', v: r.memory_bonus ?? 0 },
    { key: 'popularity', v: r.popularity_bonus ?? 0 },
    { key: 'passed', v: r.passed_over ?? 0 },
    { key: 'known', v: r.known_already ?? 0 },
    ...(r.risk_parts
      ? Object.entries(r.risk_parts).map(([k, v]) => ({ key: `risk_${k}`, v }))
      : [{ key: 'risk', v: r.risk_penalty ?? 0 }]),
  ].filter((a) => Math.abs(a.v) >= 0.005).sort((x, y) => Math.abs(y.v) - Math.abs(x.v)) : []

  const fans = liked.length > 0 && (
    <li key="fans"><span className="sgn-up">+</span>
      <span>{t('why2.fans')}{' '}
        {liked.map((l, k) => (
          <span key={l.title}><b>{l.title}</b> ({l.your_score}){k < liked.length - 1 ? ` ${t('and')} ` : ''}</span>
        ))}
      </span>
    </li>
  )

  // a looked-up title the user has not rated: where the estimate sits against
  // their own average (a rated one shows its score and the estimate above)
  const lead = b.shown - b.your_mean
  const verdict = t(lead >= 1 ? 'why2.v_up2' : lead >= 0.4 ? 'why2.v_up' : lead <= -1 ? 'why2.v_down2'
      : lead <= -0.4 ? 'why2.v_down' : 'why2.v_even', { p: b.shown.toFixed(1), m: b.your_mean.toFixed(2) })

  return (
    <div className="whypanel">
      {browsed && !rated && <p className="verdict">{verdict}</p>}
      <div className={`voices${b.personal === null ? ' single' : ''}`}>
        {b.personal !== null && (
          <div className="voice you">
            <div className="who-says">{t('why2.you')}</div>
            <div className="num">{b.personal.toFixed(2)}</div>
            <EvidenceLines items={evidence} />
          </div>
        )}
        <div className="voice them">
          <div className="who-says">{t('why2.them')}</div>
          <div className="num">{b.population.toFixed(2)}</div>
          <VoiceReasons side={b.sides?.population} extra={fans} />
        </div>
      </div>
      {b.personal !== null && against && (
        <p className="ev-against">
          {t(!browsed ? 'why2.ev_against'
            : b.population > b.personal ? 'why2.ev_against_browse' : 'why2.ev_against_only')}
        </p>
      )}
      {b.personal !== null && evidence.length > 0 && <p className="ev-note">{t('why2.ev_note')}</p>}

      <div className="weigh">
        {b.personal !== null ? (
          <>
            <div className="weigh-bar">
              <div className="you" style={{ width: `${p}%` }} />
              <div className="them" style={{ width: `${100 - p}%` }} />
            </div>
            <div className="weigh-legend">
              <span>{t('why2.w_you', { p })}</span><span>{t('why2.w_them', { q: 100 - p })}</span>
            </div>
            <p>{t('why2.mixed')} <b>{b.raw.toFixed(2)}</b>.{' '}
              {t(b.share_measured ? 'why2.share_tested' : 'why2.share_size')}</p>
          </>
        ) : (
          <p>{t('why2.only_them')}</p>
        )}
        {/* the calibration line read at this estimate: how far estimates like
            it were off on the ratings it was fitted on (the user's newest, or
            population users' with a list this long) */}
        <p>
          {Math.abs(trim) < 0.05 ? (
            <>
              {t('why2.kept')} <b>{b.shown.toFixed(2)}</b>{' '}
              <span style={{ color: 'var(--muted)' }}>({t('why2.mean', { m: b.your_mean.toFixed(2) })})</span>
            </>
          ) : (
            <>
              {t(`why2.trim${b.calibration.source === 'population' ? '_pop' : ''}_${trim < 0 ? 'down' : 'up'}`,
                { d: Math.abs(trim).toFixed(2) })}{' '}
              <b>{b.shown.toFixed(2)}</b>.
            </>
          )}
        </p>
      </div>

      {onList && r && adjustments.length > 0 && (
        <>
          <h3 className="section-h">
            {t('why2.place', { n: rank, s: t(`tab.${surface}`) })}
          </h3>
          <p className="why-text" style={{ margin: '0 0 8px', color: 'var(--muted)', fontSize: 13 }}>
            {t('why2.place_sub')}
          </p>
          {adjustments.map((a) => (
            <div className="adj" key={a.key}>
              <Arrow up={a.v >= 0} />
              <span>{a.key.startsWith('risk_') ? t(`why2.${a.key}`)
                : t(`why2.${a.key}_${a.v >= 0 ? 'up' : 'down'}`)}</span>
              <b className={a.v >= 0 ? 'pos' : 'neg'}>{a.v >= 0 ? '+' : '−'}{Math.abs(a.v).toFixed(2)}</b>
            </div>
          ))}
          {r.order_score !== undefined && (
            <div className="adj total">
              <span />
              <span>{t('why2.order', { p: (r.predicted ?? b.shown).toFixed(2) })}</span>
              <b>{r.order_score.toFixed(2)}</b>
            </div>
          )}
        </>
      )}

      <details className="tech">
        <summary>{t('why2.tech')}</summary>
        <p>
          {t('why.population')}: {b.population.toFixed(2)}
          {b.personal !== null && <> · {t('why.personal')}: {b.personal.toFixed(2)} · {t('why.weights', { p, q: 100 - p })}</>}
          <br />
          {t('why.calibration')}: {b.calibration.slope.toFixed(2)} × {b.raw.toFixed(2)}
          {b.calibration.intercept >= 0 ? ' + ' : ' − '}{Math.abs(b.calibration.intercept).toFixed(2)} = {b.shown.toFixed(2)}
          {r && <><br />{t('why.relevance')}: {r.relevance_z >= 0 ? '+' : ''}{r.relevance_z.toFixed(1)} σ → <Signed v={r.relevance_bonus} /></>}
        </p>
      </details>
    </div>
  )
}

/** Slide-over with the full synopsis, the "why", and tag-space neighbours. */
export function Details({
  item, user, surface, from, canRate, onClose, onRated,
}: {
  item: Recommendation
  user: string
  surface: string
  /** 'search' or 'tag' when opened from there, else the tab's card */
  from?: string
  canRate: boolean
  onClose: () => void
  onRated: (mal_id: number) => void
}) {
  const { t, label } = useI18n()
  const [similar, setSimilar] = useState<SimilarHit[] | null>(null)
  const [score, setScore] = useState(item.list_score ?? 0)
  const [listStatus, setListStatus] = useState<string | null>(item.list_status ?? null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    api.similar(item.mal_id).then((s) => alive && setSimilar(s)).catch(() => {})
    return () => { alive = false }
  }, [item.mal_id])

  const predicted = Number.isFinite(item.predicted_score) && !unaired(item) ? item.predicted_score : null
  const rated = score > 0 ? score : null
  // opened from search, a tag or similar titles rather than from a tab
  const browsed = !(item.rank > 0)
  const planned = listStatus === 'plan_to_watch'
  // a looked-up title can be planned here as on a card (a tab's card keeps
  // its own button, so the drawer opened from it does not repeat it); what
  // is on the list otherwise is not ours to touch
  const canPlan = canRate && browsed && (!listStatus || planned)

  async function toggleQueue() {
    setBusy(true)
    setMsg(null)
    try {
      const r = planned ? await api.unqueue(item.mal_id, from ?? surface)
        : await api.queue(item.mal_id, from ?? surface)
      setListStatus(r.list_status)
    } catch (e) {
      setMsg(e instanceof ApiError ? e.message : t('Could not reach MyAnimeList.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="drawer-bg" onClick={onClose}>
      <div className="drawer" onClick={(e) => e.stopPropagation()}>
        <button className="close" onClick={onClose}>{t('Close')}</button>
        <h2>{item.title_en || item.title}</h2>
        {item.title_en && item.title !== item.title_en && (
          <p className="surface-note" style={{ margin: '2px 0 0' }}>{item.title}</p>
        )}

        <div className="drawer-hero">
          <div className="hero-score">{rated ?? (predicted === null ? '—' : predicted.toFixed(1))}</div>
          <div>
            <div className="k">{rated ? t('hero.your_rating') : t('Predicted for you')}</div>
            {rated
              ? predicted !== null && <div className="likely">{t('hero.predicted', { p: predicted.toFixed(1) })}</div>
              : !unaired(item) && <Likely item={item} />}
            {!rated && browsed && listStatus && !canPlan && (
              <div className="likely">{t('hero.on_list', { s: t(`status.${listStatus}`) })}</div>
            )}
          </div>
        </div>

        <div className="stat-grid">
          <div className="stat">
            <div className="k">{t('MAL community')}</div>
            <div className="v">{item.mal_mean?.toFixed(2) ?? '—'}</div>
          </div>
          <div className="stat">
            <div className="k">{t('Popularity rank')}</div>
            <div className="v">#{item.mal_popularity ?? '—'}</div>
          </div>
          <div className="stat">
            <div className="k">{t('Format')}</div>
            <div className="v">
              {item.media_type === 'movie' ? t('Film')
                : `${item.media_type?.toUpperCase() ?? '—'}${item.num_episodes
                  ? ` · ${item.num_episodes} ${t('ep')}` : ''}`}
            </div>
          </div>
        </div>

        {canRate && (canPlan || !unaired(item)) && (
          <div className="drawer-actions">
            {canPlan && (
              <button className={planned ? 'planned' : 'primary'} onClick={toggleQueue} disabled={busy}
                      title={planned ? t('queue.remove') : t('queue.add')}>
                {busy ? '…' : planned ? t('✓ Planned') : t('+ Plan to watch')}
              </button>
            )}
            {!unaired(item) && (
              <RateControl item={{ ...item, list_score: score }}
                           onRated={(s, st) => { setScore(s); setListStatus(st); onRated(item.mal_id) }} />
            )}
          </div>
        )}
        {msg && <div className="card-msg drawer-msg">{msg}</div>}

        <Why reasons={item.reasons ?? []} />

        <h3 className="section-h">{t(!browsed ? 'Why this?' : rated ? 'why.h_rated' : 'why.h_browse')}</h3>
        <WhyPanel user={user} mal_id={item.mal_id} surface={surface} rank={item.rank} rated={rated} />

        {item.synopsis && (
          <>
            <h3 className="section-h">{t('Story')}</h3>
            <p style={{ fontSize: 13.5, color: 'var(--muted)', margin: 0, lineHeight: 1.65 }}>
              {item.synopsis.slice(0, 700)}{item.synopsis.length > 700 ? '…' : ''}
            </p>
          </>
        )}

        <div className="chips" style={{ marginTop: 14 }}>
          {item.mal_genres?.map((g) => <span className="chip" key={g}>{label(g)}</span>)}
        </div>

        <h3 className="section-h">{t('Similar in tag space')}</h3>
        {similar === null ? (
          <p className="surface-note">{t('Loading…')}</p>
        ) : (
          <div className="results" style={{ position: 'static', marginTop: 8 }}>
            {similar.map((s) => (
              <button key={s.mal_id} style={{ cursor: 'default' }}>
                {s.picture_medium && <img src={s.picture_medium} alt="" />}
                <span>
                  <span className="t">{s.title}</span><br />
                  <span className="s">
                    {t('{p}% match', { p: (s.similarity * 100).toFixed(0) })}
                    {s.mal_mean ? ` · ★ ${s.mal_mean.toFixed(2)}` : ''}
                  </span>
                </span>
              </button>
            ))}
          </div>
        )}

        <p style={{ marginTop: 20 }}>
          <a href={`https://myanimelist.net/anime/${item.mal_id}`} target="_blank" rel="noreferrer">
            {t('Open on MyAnimeList ↗')}
          </a>
        </p>
      </div>
    </div>
  )
}

const MEDIA_TYPES = ['tv', 'movie', 'ona', 'ova', 'special']

/** Filters. Controlled; the parent persists them. */
export function Controls({ filters, onFilters }: {
  filters: Filters
  onFilters: (f: Filters) => void
}) {
  const { t, label } = useI18n()
  const [open, setOpen] = useState(false)
  const [genres, setGenres] = useState<string[]>([])
  useEffect(() => {
    if (open && genres.length === 0) api.genres().then(setGenres).catch(() => {})
  }, [open, genres.length])

  const n = (filters.media_types?.length ? 1 : 0) + (filters.exclude_genres?.length ? 1 : 0)
    + (filters.eps_min !== undefined || filters.eps_max !== undefined ? 1 : 0)
    + (filters.year_min !== undefined || filters.year_max !== undefined ? 1 : 0)

  const num = (v: string) => (v.trim() === '' ? undefined : Math.max(0, Math.floor(Number(v))))
  const toggle = (list: string[] | undefined, v: string) =>
    list?.includes(v) ? list.filter((x) => x !== v) : [...(list ?? []), v]

  return (
    <div className="controls">
      <div className="controls-row">
        <span className="spacer" />
        <button onClick={() => setOpen((o) => !o)} aria-expanded={open}>
          {t('Filters')}{n > 0 ? ` · ${t('filters.active', { n })}` : ''}
        </button>
        {n > 0 && <button onClick={() => onFilters({})}>{t('Reset')}</button>}
      </div>
      {open && (
        <div className="filters">
          <div className="frow">
            <span className="fk">{t('Format')}</span>
            {MEDIA_TYPES.map((m) => (
              <button key={m} className={`tab small${filters.media_types?.includes(m) ? ' on' : ''}`}
                      aria-pressed={!!filters.media_types?.includes(m)}
                      onClick={() => onFilters({ ...filters, media_types: toggle(filters.media_types, m) })}>
                {m.toUpperCase()}
              </button>
            ))}
          </div>
          <div className="frow">
            <span className="fk">{t('Episodes')}</span>
            <input type="number" min={0} placeholder={t('from')} value={filters.eps_min ?? ''}
                   onChange={(e) => onFilters({ ...filters, eps_min: num(e.target.value) })} />
            <input type="number" min={0} placeholder={t('to')} value={filters.eps_max ?? ''}
                   onChange={(e) => onFilters({ ...filters, eps_max: num(e.target.value) })} />
            <span className="fk">{t('Year')}</span>
            <input type="number" min={1950} placeholder={t('from')} value={filters.year_min ?? ''}
                   onChange={(e) => onFilters({ ...filters, year_min: num(e.target.value) })} />
            <input type="number" min={1950} placeholder={t('to')} value={filters.year_max ?? ''}
                   onChange={(e) => onFilters({ ...filters, year_max: num(e.target.value) })} />
          </div>
          <div className="frow wrap-row">
            <span className="fk">{t('Hide genres')}</span>
            {genres.map((g) => (
              <button key={g} className={`tab small${filters.exclude_genres?.includes(g) ? ' on' : ''}`}
                      aria-pressed={!!filters.exclude_genres?.includes(g)}
                      onClick={() => onFilters({ ...filters, exclude_genres: toggle(filters.exclude_genres, g) })}>
                {label(g)}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

/** The catalogue search. Inline in the top bar on a wide screen; on a phone
 *  behind the bar's search button (`open`), as a full-width row over the bar
 *  with its results below. The results close on Escape, on a tap or click
 *  outside, or once one is picked - not on blur: on a touch screen the field
 *  can lose focus before the tap on a result arrives. */
export function SearchBox({ onOpen, open = false, onClose }: {
  onOpen: (mal_id: number) => void
  open?: boolean
  onClose?: () => void
}) {
  const { t } = useI18n()
  const [q, setQ] = useState('')
  const [hits, setHits] = useState<SearchHit[] | null>(null)
  const timer = useRef<number | undefined>(undefined)
  const box = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLInputElement>(null)

  useEffect(() => {
    window.clearTimeout(timer.current)
    if (q.trim().length < 2) { setHits(null); return }
    timer.current = window.setTimeout(() => {
      api.search(q.trim()).then(setHits).catch(() => setHits([]))
    }, 220)
    return () => window.clearTimeout(timer.current)
  }, [q])

  useEffect(() => { if (open) input.current?.focus() }, [open])

  const close = useCallback(() => {
    setHits(null)
    if (open) { setQ(''); onClose?.() }
  }, [open, onClose])

  useEffect(() => {
    if (!hits && !open) return
    const away = (e: PointerEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) close()
    }
    document.addEventListener('pointerdown', away)
    return () => document.removeEventListener('pointerdown', away)
  }, [hits, open, close])

  return (
    <div ref={box} className={open ? 'searchbox open' : 'searchbox'} role="search">
      <input
        ref={input}
        type="search"
        enterKeyHint="search"
        value={q}
        aria-label={t('Search the catalogue…')}
        placeholder={t('Search the catalogue…')}
        onChange={(e) => setQ(e.target.value)}
        onFocus={() => {
          // closed by a tap outside: the same query shows its results again
          if (q.trim().length >= 2 && !hits) api.search(q.trim()).then(setHits).catch(() => {})
        }}
        onKeyDown={(e) => { if (e.key === 'Escape') close() }}
      />
      {open && (
        <button className="bar-btn icon-btn search-close" aria-label={t('Close')} onClick={close}>
          <span aria-hidden="true">✕</span>
        </button>
      )}
      {hits && hits.length > 0 && (
        <div className="results">
          {hits.map((h) => (
            <button key={h.mal_id} onMouseDown={(e) => e.preventDefault()}
                    onClick={() => { setHits(null); setQ(''); onClose?.(); onOpen(h.mal_id) }}>
              {h.picture_medium && <img src={h.picture_medium} alt="" />}
              <span>
                <span className="t">{h.title_en || h.title}</span><br />
                <span className="s">
                  {h.season_year ?? '—'} · {h.media_type ?? '—'}
                  {h.mal_mean ? ` · ★ ${h.mal_mean.toFixed(2)}` : ''}
                </span>
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
