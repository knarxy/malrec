// Written explanations and the likely-rating range shown on cards. Built only from the reasons the API attached (no free text
// is generated), so every sentence is backed by the model or by the user's own
// ratings (the "evidence" reason: what they clearly rate above their average).
import { createContext, useContext, type ReactNode } from 'react'
import type { Evidence, Reason, Recommendation } from './api'
import { useI18n } from './i18n'
import { TagLink } from './tags'

// Driver labels that describe general acclaim rather than this user's taste.
export const CONSENSUS = new Set([
  "loved by those who've seen it", 'highly rated on MyAnimeList', 'highly rated on AniList',
  'widely watched', 'a favourite for many people',
])
// How well known a title is says nothing about taste, and raw counts
// misjudge new titles.
export const POPULARITY = new Set(['a popular title', 'under the radar', 'widely watched'])
const PROFILE = new Set([
  'fits your taste profile', 'similar to shows you rated highly', 'matches your tag profile',
])

function joinList(xs: string[], lang: string): string {
  const and = lang === 'de' ? 'und' : 'and'
  if (xs.length <= 1) return xs.join('')
  return `${xs.slice(0, -1).join(', ')} ${and} ${xs[xs.length - 1]}`
}

/** Fill {a} / {b} placeholders with bold titles. */
export function withTitles(text: string, a: ReactNode, b?: ReactNode): ReactNode {
  return text.split(/(\{a\}|\{b\})/).map((part, k) =>
    part === '{a}' ? <b key={k}>{a}</b> : part === '{b}' ? <b key={k}>{b}</b> : part)
}

/** A title as the cards name it: in English where it has an English name. */
export const nameOf = (x: { title: string; title_en?: string | null }) => x.title_en || x.title

/** Opens a title's details by its id (App); `from` where that is not the tab. */
export const OpenTitle = createContext<((mal_id: number, from?: string) => void) | null>(null)

/** A title named in a sentence, as a link that opens its details here (its
 *  address is the page on MyAnimeList, for a new tab). A link rather than a
 *  button: a long title then breaks with the sentence around it. */
export function TitleLink({ of }: { of: { mal_id: number; title: string; title_en?: string | null } }) {
  const open = useContext(OpenTitle)
  const { t } = useI18n()
  if (!open) return <>{nameOf(of)}</>
  return (
    <a className="name-link" href={`https://myanimelist.net/anime/${of.mal_id}`} title={t('r.open_title')}
       onClick={(e) => { e.preventDefault(); e.stopPropagation(); open(of.mal_id) }}>
      {nameOf(of)}
    </a>
  )
}

/** Up to three plain sentences: what on your list the title is tied to,
 *  which of your tastes it matches, and context (acclaim, rarity, or an
 *  honest "no direct link"). */
export function Why({ reasons }: { reasons: Reason[] }) {
  const { t, label, lang } = useI18n()
  const liked = reasons.filter(
    (r): r is Extract<Reason, { kind: 'because_you_liked' }> => r.kind === 'because_you_liked')
  const cont = reasons.find(
    (r): r is Extract<Reason, { kind: 'continues' }> => r.kind === 'continues')
  const coming = reasons.find(
    (r): r is Extract<Reason, { kind: 'coming' }> => r.kind === 'coming')
  const gem = reasons.some((r) => r.kind === 'deep_cut')
  const drivers = reasons.find(
    (r): r is Extract<Reason, { kind: 'drivers' }> => r.kind === 'drivers')
  const labels = drivers?.items.map((d) => d.label) ?? []
  // the user's tastes it matches: only what their own ratings clearly back
  const traits = pros(reasons).map((e) => e.label).slice(0, 3)
  // a driver may only count less against this title than against the others:
  // praise needs one that counts for it
  const acclaimed = drivers?.items.some((d) => d.weight > 0 && CONSENSUS.has(d.label)) ?? false
  const common = labels.includes('common on lists like yours')
  const profile = labels.some((l) => PROFILE.has(l))

  const start = startsWith(reasons)
  const s: ReactNode[] = []
  if (start) s.push(withTitles(t(start.begun ? 'x.goes_on_with' : 'x.starts_with'), <TitleLink of={start} />))
  if (cont) {
    // a sequel of a title finished without a score has no score to quote
    const key = coming ? 'x.new_in' : cont.your_score ? 'x.continues' : 'x.continues_done'
    s.push(withTitles(t(key, { s: cont.your_score }), nameOf(cont)))
  } else if (liked.length) {
    const two = liked.slice(0, 2)
    s.push(withTitles(t(two.length > 1 ? 'x.fans2' : 'x.fans1',
      { s1: two[0].your_score, s2: two[1]?.your_score ?? '' }), nameOf(two[0]), two[1] && nameOf(two[1])))
  } else if (common) {
    s.push(t('x.common'))
  }
  if (traits.length) s.push(t('x.traits', { list: joinList(traits.map(label), lang) }))
  else if (profile) s.push(t('x.profile'))
  if (gem) s.push(t('x.gem'))
  else if (acclaimed && s.length < 3) s.push(t('x.acclaim'))
  if (!cont && !liked.length && !common && drivers && !drivers.has_affinity) s.push(t('x.nolink'))

  return (
    <div className="why">
      {coming && (
        <div className="line coming">
          {coming.date
            ? t('starts', { d: new Date(coming.date).toLocaleDateString(lang === 'de' ? 'de-DE' : 'en-GB',
                { day: 'numeric', month: 'short', year: 'numeric' }) })
            : t('tba')}
        </div>
      )}
      {s.length > 0 && (
        <p className="explain">
          {s.map((x, k) => <span key={k}>{x}{k < s.length - 1 ? ' ' : ''}</span>)}
        </p>
      )}
    </div>
  )
}

/** This Season's later season of a series the user has not reached: where it
 *  starts for them, which the score and the reasons are about. */
export function startsWith(reasons: Reason[] | null | undefined) {
  return (reasons ?? []).find(
    (r): r is Extract<Reason, { kind: 'starts_with' }> => r.kind === 'starts_with')
}

/** The attributes the user's own ratings clearly rate above their average. */
function pros(reasons: Reason[]): Evidence[] {
  const ev = reasons.find(
    (r): r is Extract<Reason, { kind: 'evidence' }> => r.kind === 'evidence')
  return ev?.items.filter((e) => e.lift > 0) ?? []
}

/** Drivers are drawn on one fixed scale, so bars compare across cards. */
const DRIVER_SCALE = 1.05

/** The card's reasons, laid out rather than written: one line naming the
 *  titles on your list it is tied to (with your score), and what speaks for
 *  it as up to three bars split into your list's signals and the
 *  community's. Titles with neither a link nor drivers fall back to the
 *  written sentences. No tags: they mostly repeated the bars and the genres
 *  (2026-12-05, a card was a phone screen). */
export function Reasons({ item }: { item: Recommendation }) {
  const { t, label } = useI18n()
  const reasons = item.reasons ?? []
  const liked = reasons.filter(
    (r): r is Extract<Reason, { kind: 'because_you_liked' }> => r.kind === 'because_you_liked')
  const cont = reasons.find(
    (r): r is Extract<Reason, { kind: 'continues' }> => r.kind === 'continues')
  const coming = reasons.find(
    (r): r is Extract<Reason, { kind: 'coming' }> => r.kind === 'coming')
  // your side: the attributes your ratings clearly back (as in "Why this?"),
  // the community's: the model's consensus terms
  const community = (reasons.find(
    (r): r is Extract<Reason, { kind: 'drivers' }> => r.kind === 'drivers')?.items ?? [])
    .filter((d) => !d.personal && d.weight > 0 && !POPULARITY.has(d.label))
  const drivers = [
    ...pros(reasons).map((e) => ({ label: e.label, weight: e.lift, personal: true, tag: e.kind === 'theme' ? e.name : null })),
    ...community.map((d) => ({ ...d, tag: null })),
  ].sort((a, b) => b.weight - a.weight).slice(0, 3)
  const gem = reasons.some((r) => r.kind === 'deep_cut')
  const start = startsWith(reasons)
  const two = liked.slice(0, 2)
  // a sequel of a title finished without a score has no score to quote
  const link = cont
    ? withTitles(t(coming ? 'r.line_new_in' : cont.your_score ? 'r.line_continues' : 'r.line_continues0',
      { s: cont.your_score }), nameOf(cont))
    : two.length
      ? withTitles(t(two.length > 1 ? 'r.line_liked2' : 'r.line_liked1',
        { s1: two[0].your_score, s2: two[1]?.your_score ?? '' }), nameOf(two[0]), two[1] && nameOf(two[1]))
      : null

  return (
    <div className="reasons">
      <div className="r-links">
        {start && (
          <div className="r-start">{withTitles(t(start.begun ? 'r.goes_on_with' : 'r.starts_with'), <TitleLink of={start} />)}</div>
        )}
        {(coming || item.also_in || gem) && (
          <div className="r-flags">
            {coming && <Why reasons={[coming]} />}
            {item.also_in && <span className="flag">{t('card.also_in', { tab: t(`tab.${item.also_in}`) })}</span>}
            {gem && <span className="flag" title={t('r.gem_title')}>{t('r.gem')}</span>}
          </div>
        )}
        {link ? (
          <div className="r-line">{link}</div>
        ) : (
          <Why reasons={reasons.filter((r) => r.kind !== 'coming')} />
        )}
        {!unairedReasons(reasons) && <Likely item={item} />}
      </div>
      {drivers.length > 0 && (
        <div className="r-drivers">
          <div className="r-h">{t('r.drivers_h')}</div>
          {drivers.map((d) => (
            <div className="r-driver" key={d.label}
                 title={t(d.personal ? 'r.from_you' : 'r.from_all')}>
              <span className="r-label">
                {d.tag ? <TagLink tag={d.tag}>{label(d.label)}</TagLink> : label(d.label)}
              </span>
              <span className="r-track">
                <span className={d.personal ? 'r-bar you' : 'r-bar all'}
                      style={{ width: `${Math.min(100, (d.weight / DRIVER_SCALE) * 100)}%` }} />
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function unairedReasons(reasons: Reason[]): boolean {
  return reasons.some((r) => r.kind === 'coming')
}

/** The two bar colours, explained once above the cards. */
export function ReasonLegend() {
  const { t } = useI18n()
  return (
    <div className="legend" aria-hidden="true">
      <span><i className="r-bar you" />{t('r.from_you')}</span>
      <span><i className="r-bar all" />{t('r.from_all')}</span>
    </div>
  )
}

/** "most likely 7-8 · 35 % chance of 9+" under a prediction. */
export function Likely({ item }: { item: Recommendation }) {
  const { t } = useI18n()
  const l = item.likely
  if (!l) return null
  return (
    <div className="likely" title={t('likely.title')}>
      {t(l.low === l.high ? 'likely.one' : 'likely', { lo: l.low, hi: l.high })}
      {' · '}<span className="nowrap">{t('p9', { p: Math.round(l.p9 * 100) })}</span>
    </div>
  )
}
