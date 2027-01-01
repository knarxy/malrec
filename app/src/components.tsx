import { useCallback, useEffect, useRef, useState } from 'react'
import {
  api, ApiError, type Filters, type Recommendation, type SearchHit,
} from './api'
import { Reasons } from './explain'
import { useI18n } from './i18n'
import { effectiveTheme, setTheme, type Theme } from './theme'
import { track, whenSeen } from './usage'

const SEASONS: Record<string, [string, string]> = {
  winter: ['Winter', 'Winter'], spring: ['Spring', 'Frühling'],
  summer: ['Summer', 'Sommer'], fall: ['Fall', 'Herbst'],
}

export function useSeason() {
  const { lang } = useI18n()
  return (r: Recommendation): string | null => {
    if (!r.season_year) return null
    const s = r.season ? SEASONS[r.season]?.[lang === 'de' ? 1 : 0] ?? r.season : null
    return s ? `${s} ${r.season_year}` : `${r.season_year}`
  }
}

export function unaired(r: Recommendation): boolean {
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
export function compact(n: number, lang: string): string {
  const de = lang === 'de'
  const fmt = (x: number, d: number) => x.toLocaleString(de ? 'de-DE' : 'en-GB', { maximumFractionDigits: d })
  if (n >= 1e6) return de ? `${fmt(n / 1e6, 1)} Mio.` : `${fmt(n / 1e6, 1)}M`
  if (n >= 1e3) return de ? `${fmt(n / 1e3, 0)} Tsd.` : `${fmt(n / 1e3, 0)}K`
  return fmt(n, 0)
}

export function Card({
  item, surface, user, onOpen, canQueue, onRated, onStatus, onTouched,
}: {
  item: Recommendation
  surface: string
  user: string
  onOpen: (r: Recommendation) => void
  /** true only when signed in with MyAnimeList and looking at your own list:
      every action on the card (plan, rate, Not for me) needs it */
  canQueue: boolean
  onRated: (mal_id: number) => void
  /** its list status or score changed: its details show the same */
  onStatus: (mal_id: number, status: string | null, score: number) => void
  /** dismissed or taken back: the other tabs' lists are no longer right */
  onTouched: () => void
}) {
  const { t, label, lang } = useI18n()
  const season = useSeason()
  const [dismissed, setDismissed] = useState(false)
  const [listStatus, setListStatus] = useState<string | null>(item.list_status ?? null)
  const [score, setScore] = useState<number>(item.list_score ?? 0)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const ref = useRef<HTMLElement>(null)

  // changed in its details
  useEffect(() => {
    setListStatus(item.list_status ?? null)
    setScore(item.list_score ?? 0)
  }, [item.list_status, item.list_score])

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
      onTouched()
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
      onStatus(item.mal_id, r.list_status, score)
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
            onRated={(s, st) => {
              setScore(s); setListStatus(st); onStatus(item.mal_id, st, s); onRated(item.mal_id)
            }}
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

/** A few grey lines where text is about to appear: a title's reasons and
 *  similar titles load after its details open, and a block the size of what
 *  comes keeps the page from jumping when it does. */
export function LineSkeleton({ n, label }: { n: number; label: string }) {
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
