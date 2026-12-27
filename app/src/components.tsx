import { type ReactNode, useCallback, useEffect, useRef, useState } from 'react'
import {
  api, ApiError, type Breakdown, type Evidence, type Filters,
  type Reason, type Recommendation, type SearchHit, type SimilarHit,
} from './api'
import { Likely, nameOf, POPULARITY, Reasons, startsWith, Why } from './explain'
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
          <button className="quiet" onClick={dismiss} disabled={busy}>
            {dismissed ? t('Undo') : t('Not for me')}
          </button>
        )}
        <button className="link" onClick={() => onOpen(item)}>{t('card.full_why')}</button>
      </div>
    </article>
  )
}

/** A few grey lines where text is about to appear: the drawer's breakdown
 *  and similar titles load after it opens, and a block the size of what
 *  comes keeps the page from jumping when it does. */
function LineSkeleton({ n, label }: { n: number; label: string }) {
  return (
    <div className="line-skel" role="status" aria-label={label}>
      {Array.from({ length: n }, (_, i) => <span key={i} style={{ width: `${92 - (i * 17) % 40}%` }} />)}
    </div>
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

  if (b === undefined) return <LineSkeleton n={5} label={t('Loading…')} />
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
    { key: 'learned', v: r.learned_bonus ?? 0 },
    { key: 'liked', v: r.liked_bonus ?? 0 },
    { key: 'popularity', v: r.popularity_bonus ?? 0 },
    { key: 'passed', v: r.passed_over ?? 0 },
    ...(r.risk_parts
      ? Object.entries(r.risk_parts).map(([k, v]) => ({ key: `risk_${k}`, v }))
      : [{ key: 'risk', v: r.risk_penalty ?? 0 }]),
  ].filter((a) => Math.abs(a.v) >= 0.005).sort((x, y) => Math.abs(y.v) - Math.abs(x.v)) : []

  const fans = liked.length > 0 && (
    <li key="fans"><span className="sgn-up">+</span>
      <span>{t('why2.fans')}{' '}
        {liked.map((l, k) => (
          <span key={l.title}><b>{nameOf(l)}</b> ({l.your_score}){k < liked.length - 1 ? ` ${t('and')} ` : ''}</span>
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
  const tags = item.reasons?.find(
    (r): r is Extract<Reason, { kind: 'tags' }> => r.kind === 'tags')?.tags ?? []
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
        {/* a later season scored as where the series starts: its breakdown */}
        <WhyPanel user={user} mal_id={startsWith(item.reasons)?.mal_id ?? item.mal_id} surface={surface}
                  rank={item.rank} rated={rated} />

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
        {/* the title's matching tags: on the card until 2026-12-05, where
            they mostly repeated its bars and genres */}
        {tags.length > 0 && (
          <div className="r-tags drawer-tags">
            {tags.map((g) => <TagLink tag={g} className="tag" key={g} />)}
          </div>
        )}

        <h3 className="section-h">{t('Similar in tag space')}</h3>
        {similar === null ? (
          <LineSkeleton n={4} label={t('Loading…')} />
        ) : (
          <div className="results" style={{ position: 'static', marginTop: 8 }}>
            {similar.map((s) => (
              <button key={s.mal_id} style={{ cursor: 'default' }}>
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

/** What a tab's filters leave out because it cannot tell its titles apart:
 *  the release year where all are new or still to come, and OVAs and
 *  specials where the tab never has any (surfaces.py, SPECS' formats). */
const UNDATED = new Set(['this_season', 'coming_soon'])
const ANY_FORMAT = new Set(['side_stories', 'plan_to_watch'])
const formatsOf = (surface: string) =>
  (ANY_FORMAT.has(surface) ? MEDIA_TYPES : MEDIA_TYPES.filter((m) => m !== 'ova' && m !== 'special'))

/** The saved filters as they count on this tab: they are kept across tabs,
 *  and one this tab does not offer must not thin it out unseen. */
export function filtersFor(surface: string, f: Filters): Filters {
  const on = { ...f, media_types: f.media_types?.filter((m) => formatsOf(surface).includes(m)) }
  return clean(UNDATED.has(surface) ? { ...on, year_min: undefined, year_max: undefined } : on)
}

/** Length and release presets: most choices are one of a few ranges, so a
 *  tap instead of two number fields; "custom" keeps the fields for the rest. */
interface Range { key: string; min?: number; max?: number }
const LENGTHS: Range[] = [
  { key: 'short', max: 13 }, { key: 'mid', min: 14, max: 26 }, { key: 'long', min: 27 },
]
function eras(year: number): Range[] {
  return [{ key: 'recent', min: year - 2 }, { key: 'decade', min: year - 9 },
    { key: 'classic', max: 2009 }]
}
const preset = (ranges: Range[], min?: number, max?: number) =>
  min === undefined && max === undefined ? 'all'
    : ranges.find((r) => r.min === min && r.max === max)?.key ?? 'custom'

/** Filters (2026-12-05: the panel of number fields and forty genre buttons
 *  was too heavy). The row shows a "Filter" button and each filter in force
 *  as a chip that removes it - what is narrowing the list stays in view
 *  (Baymard: applied filters visible above the results). The choices open
 *  in a popover, on a phone in a bottom sheet: format as chips, length and
 *  release as presets with a custom range, genres to hide as a searchable
 *  list. Every change applies at once; controlled, the parent persists them.
 *  Shows and clears only what counts on this tab (filtersFor). */
export function Controls({ surface, filters: saved, onFilters }: {
  surface: string
  filters: Filters
  onFilters: (f: Filters) => void
}) {
  const { t, label } = useI18n()
  const [open, setOpen] = useState(false)
  const [genres, setGenres] = useState<string[]>([])
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (open && genres.length === 0) api.genres().then(setGenres).catch(() => {})
  }, [open, genres.length])
  useEffect(() => {
    if (!open) return
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    const click = (e: MouseEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('keydown', key)
    document.addEventListener('mousedown', click)
    return () => { document.removeEventListener('keydown', key); document.removeEventListener('mousedown', click) }
  }, [open])

  const year = new Date().getFullYear()
  const filters = filtersFor(surface, saved)
  const chips = filterChips(filters, year, t, label)
  const set = (patch: Partial<Filters>) => onFilters(clean({ ...saved, ...patch }))
  const clear = () => set(Object.assign({}, ...chips.map((c) => c.clear)))

  return (
    <div className="controls" ref={box}>
      <div className="controls-row">
        <button className={`fbtn${chips.length ? ' on' : ''}`} onClick={() => setOpen((o) => !o)}
                aria-expanded={open} aria-haspopup="dialog">
          <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
            <path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" stroke="currentColor"
                  strokeWidth="2" strokeLinecap="round" fill="none" />
            <circle cx="16" cy="6" r="2" stroke="currentColor" strokeWidth="2" fill="none" />
            <circle cx="10" cy="12" r="2" stroke="currentColor" strokeWidth="2" fill="none" />
            <circle cx="18" cy="18" r="2" stroke="currentColor" strokeWidth="2" fill="none" />
          </svg>
          {t('Filters')}{chips.length > 0 && <span className="fcount">{chips.length}</span>}
        </button>
        {chips.map((c) => (
          <button key={c.key} className="fchip" onClick={() => set(c.clear)}
                  aria-label={t('f.remove', { x: c.text })} title={t('f.remove', { x: c.text })}>
            {c.text}<span aria-hidden="true">×</span>
          </button>
        ))}
        {chips.length > 1 && (
          <button className="button-link fclear" onClick={clear}>{t('f.clear')}</button>
        )}
      </div>
      {open && (
        <>
          <div className="fsheet-bg" onClick={() => setOpen(false)} aria-hidden="true" />
          <div className="fpanel" role="dialog" aria-label={t('Filters')}>
            <div className="fpanel-head">
              <b>{t('Filters')}</b>
              <button className="button-link" onClick={clear} disabled={!chips.length}>
                {t('f.clear')}
              </button>
            </div>
            <fieldset className="fsec">
              <legend>{t('Format')}</legend>
              <div className="fopts">
                {formatsOf(surface).map((m) => {
                  const on = !!filters.media_types?.includes(m)
                  return (
                    <button key={m} className={`fopt${on ? ' on' : ''}`} aria-pressed={on}
                            onClick={() => set({ media_types: toggle(filters.media_types, m) })}>
                      {t(`fmt.${m}`)}
                    </button>
                  )
                })}
              </div>
            </fieldset>
            <RangePick legend={t('f.length')} ranges={LENGTHS} prefix="len" min={filters.eps_min}
                       max={filters.eps_max} floor={0}
                       onPick={(min, max) => set({ eps_min: min, eps_max: max })} />
            {!UNDATED.has(surface) && (
              <RangePick legend={t('f.years')} ranges={eras(year)} prefix="yr" min={filters.year_min}
                         max={filters.year_max} floor={1950}
                         onPick={(min, max) => set({ year_min: min, year_max: max })} />
            )}
            <GenrePick genres={genres} hidden={filters.exclude_genres ?? []}
                       onChange={(g) => set({ exclude_genres: g })} />
            <div className="fpanel-foot">
              <button className="primary" onClick={() => setOpen(false)}>{t('f.done')}</button>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

function toggle(list: string[] | undefined, v: string): string[] {
  return list?.includes(v) ? list.filter((x) => x !== v) : [...(list ?? []), v]
}

/** Without the keys that filter nothing, so "no filters" is `{}` again. */
function clean(f: Filters): Filters {
  const out: Filters = {}
  for (const [k, v] of Object.entries(f) as [keyof Filters, Filters[keyof Filters]][]) {
    if (v === undefined || (Array.isArray(v) && v.length === 0)) continue
    ;(out as Record<string, unknown>)[k] = v
  }
  return out
}

/** One chip per filter in force, with what removing it clears. */
function filterChips(f: Filters, year: number, t: (k: string, v?: Record<string, string | number>) => string,
  label: (s: string) => string): { key: string; text: string; clear: Partial<Filters> }[] {
  const out: { key: string; text: string; clear: Partial<Filters> }[] = []
  if (f.media_types?.length) {
    out.push({ key: 'fmt', text: f.media_types.map((m) => t(`fmt.${m}`)).join(', '),
      clear: { media_types: undefined } })
  }
  const range = (min: number | undefined, max: number | undefined, ranges: Range[], p: string, unit: string) => {
    const k = preset(ranges, min, max)
    if (k === 'all') return null
    if (k !== 'custom') return t(`f.${p}.${k}`)
    return min !== undefined && max !== undefined ? t(`f.chip.${unit}`, { a: min, b: max })
      : min !== undefined ? t(`f.chip.${unit}_min`, { a: min }) : t(`f.chip.${unit}_max`, { b: max ?? '' })
  }
  const eps = range(f.eps_min, f.eps_max, LENGTHS, 'len', 'eps')
  if (eps) out.push({ key: 'eps', text: eps, clear: { eps_min: undefined, eps_max: undefined } })
  const yrs = range(f.year_min, f.year_max, eras(year), 'yr', 'years')
  if (yrs) out.push({ key: 'yrs', text: yrs, clear: { year_min: undefined, year_max: undefined } })
  const hidden = f.exclude_genres ?? []
  if (hidden.length) {
    const names = hidden.slice(0, 2).map(label).join(', ')
    out.push({ key: 'genres', clear: { exclude_genres: undefined },
      text: t('f.chip.without', { list: hidden.length > 2 ? `${names} +${hidden.length - 2}` : names }) })
  }
  return out
}

/** A range as presets plus "custom" with two fields, committed on Enter or
 *  when a field is left (not per keystroke: typing 2015 asked for 2, 20 and
 *  201 on the way). */
function RangePick({ legend, ranges, prefix, min, max, floor, onPick }: {
  legend: string; ranges: Range[]; prefix: string; min?: number; max?: number; floor: number
  onPick: (min?: number, max?: number) => void
}) {
  const { t } = useI18n()
  const current = preset(ranges, min, max)
  const [custom, setCustom] = useState(current === 'custom')
  const [lo, setLo] = useState(min?.toString() ?? '')
  const [hi, setHi] = useState(max?.toString() ?? '')
  useEffect(() => {
    setLo(min?.toString() ?? ''); setHi(max?.toString() ?? '')
    if (min === undefined && max === undefined) setCustom(false)   // removed from its chip
  }, [min, max])
  const num = (v: string) => (v.trim() === '' || !Number.isFinite(Number(v)) ? undefined
    : Math.max(floor, Math.floor(Number(v))))
  const commit = () => onPick(num(lo), num(hi))
  const shown = custom ? 'custom' : current
  return (
    <fieldset className="fsec">
      <legend>{legend}</legend>
      <div className="fopts">
        {[{ key: 'all' } as Range, ...ranges].map((r) => (
          <button key={r.key} className={`fopt${shown === r.key ? ' on' : ''}`} aria-pressed={shown === r.key}
                  onClick={() => { setCustom(false); onPick(r.min, r.max) }}>
            {t(r.key === 'all' ? 'f.all' : `f.${prefix}.${r.key}`)}
          </button>
        ))}
        <button className={`fopt${shown === 'custom' ? ' on' : ''}`} aria-pressed={shown === 'custom'}
                onClick={() => setCustom(true)}>{t('f.custom')}</button>
      </div>
      {shown === 'custom' && (
        <div className="frange">
          <input type="number" inputMode="numeric" min={floor} placeholder={t('from')} value={lo}
                 aria-label={`${legend} ${t('from')}`} onChange={(e) => setLo(e.target.value)}
                 onBlur={commit} onKeyDown={(e) => { if (e.key === 'Enter') commit() }} />
          <span aria-hidden="true">–</span>
          <input type="number" inputMode="numeric" min={floor} placeholder={t('to')} value={hi}
                 aria-label={`${legend} ${t('to')}`} onChange={(e) => setHi(e.target.value)}
                 onBlur={commit} onKeyDown={(e) => { if (e.key === 'Enter') commit() }} />
        </div>
      )}
    </fieldset>
  )
}

/** Genres to hide: the hidden ones as chips, the rest behind a search field
 *  in a short scrolling list - forty buttons at once were a wall. */
function GenrePick({ genres, hidden, onChange }: {
  genres: string[]; hidden: string[]; onChange: (g: string[]) => void
}) {
  const { t, label } = useI18n()
  const [q, setQ] = useState('')
  const needle = q.trim().toLowerCase()
  const rest = genres.filter((g) => !hidden.includes(g)
    && (!needle || label(g).toLowerCase().includes(needle) || g.toLowerCase().includes(needle)))
  return (
    <fieldset className="fsec">
      <legend>{t('Hide genres')}</legend>
      {hidden.length > 0 && (
        <div className="fopts">
          {hidden.map((g) => (
            <button key={g} className="fchip" onClick={() => onChange(hidden.filter((x) => x !== g))}
                    aria-label={t('f.remove', { x: label(g) })}>
              {label(g)}<span aria-hidden="true">×</span>
            </button>
          ))}
        </div>
      )}
      <input type="search" className="fsearch" placeholder={t('f.genre_search')} value={q}
             aria-label={t('f.genre_search')} onChange={(e) => setQ(e.target.value)} />
      <div className="flist" role="group" aria-label={t('Hide genres')}>
        {rest.map((g) => (
          <button key={g} className="flist-item" onClick={() => { onChange([...hidden, g]); setQ('') }}>
            <span>{label(g)}</span><span aria-hidden="true">+</span>
          </button>
        ))}
        {genres.length > 0 && rest.length === 0 && <p className="fnone">{t('f.no_genre')}</p>}
      </div>
    </fieldset>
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
