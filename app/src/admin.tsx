// The admin panel. Shown only to admin accounts; the API checks every request
// itself (malrec.admin), this is just the controls. Strings are in i18n.tsx
// under "adm.*".
import { useCallback, useEffect, useRef, useState } from 'react'
import {
  api, ApiError, type AdminSystem, type AdminUser, type PendingUser, type UsageFunnel,
} from './api'
import { useI18n } from './i18n'
import { Jobs } from './jobs'
import { SantaHat, Snow } from './snow'

type Tab = 'users' | 'usage' | 'system' | 'report' | 'log'

function useWhen() {
  const { lang } = useI18n()
  return (iso: string | null | undefined): string => {
    if (!iso) return '—'
    return new Date(iso).toLocaleString(lang === 'de' ? 'de-DE' : 'en-GB',
      { dateStyle: 'short', timeStyle: 'short' })
  }
}

/** "5 min ago", "3 hr ago", "2 days ago" - in the chosen language. */
function useAgo() {
  const { lang } = useI18n()
  return (iso: string | null | undefined): string => {
    if (!iso) return '—'
    const rtf = new Intl.RelativeTimeFormat(lang, { numeric: 'auto', style: 'short' })
    const min = Math.round((new Date(iso).getTime() - Date.now()) / 60000)
    if (Math.abs(min) < 60) return rtf.format(min, 'minute')
    if (Math.abs(min) < 60 * 24) return rtf.format(Math.round(min / 60), 'hour')
    return rtf.format(Math.round(min / 1440), 'day')
  }
}

export function Admin({ onClose }: { onClose: () => void }) {
  const { t } = useI18n()
  const [tab, setTab] = useState<Tab>('users')
  return (
    <>
      <header className="topbar">
        <Snow />
        <div className="wrap topbar-inner">
          <span className="brand"><SantaHat />mal<span>rec</span><span className="brand-suffix">&nbsp;· {t('adm.title')}</span></span>
          <span className="spacer" />
          <button style={{ whiteSpace: 'nowrap' }} onClick={onClose}>{t('adm.back')}</button>
        </div>
      </header>
      <main className="wrap admin">
        <nav className="tabs" role="tablist">
          {(['users', 'usage', 'system', 'report', 'log'] as Tab[]).map((k) => (
            <button key={k} role="tab" className="tab" aria-selected={tab === k}
                    onClick={() => setTab(k)}>{t(`adm.tab.${k}`)}</button>
          ))}
        </nav>
        {tab === 'users' && <Users />}
        {tab === 'usage' && <Usage />}
        {tab === 'system' && <System />}
        {tab === 'report' && <Report />}
        {tab === 'log' && <Log />}
      </main>
    </>
  )
}

function Users() {
  const { t } = useI18n()
  const when = useWhen()
  const ago = useAgo()
  const actionText = (a: NonNullable<AdminUser['last_action']>) => {
    const label = t(`adm.do.${a.kind}`)
    if (!a.title) return label
    return a.score ? `${label}: ${a.title} (${a.score})` : `${label}: ${a.title}`
  }
  const weekSummary = (w: Record<string, number>) => {
    const parts = Object.entries(w).sort((x, y) => y[1] - x[1])
      .map(([k, n]) => `${n}× ${t(`adm.do.${k}`)}`)
    return `${t('adm.week')}: ${parts.length ? parts.join(', ') : t('adm.week.none')}`
  }
  const [users, setUsers] = useState<AdminUser[] | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState<number | null>(null)
  const [auto, setAuto] = useState<AdminSystem['auto_approve'] | null>(null)

  const load = useCallback(() => {
    api.adminSystem().then((s) => setAuto(s.auto_approve ?? null)).catch(() => {})
    api.adminUsers().then(setUsers)
      .catch((e) => setMsg(e instanceof ApiError ? e.message : t('adm.error')))
  }, [t])
  useEffect(() => { load() }, [load])

  async function act(u: AdminUser, action: Parameters<typeof api.adminAction>[1] | 'delete',
                     confirmKey?: string) {
    if (confirmKey && !window.confirm(t(confirmKey, { user: u.mal_username }))) return
    setBusy(u.id); setMsg(null)
    try {
      if (action === 'delete') await api.adminDelete(u.id)
      else await api.adminAction(u.id, action)
      setMsg(`${u.mal_username}: ${t(`adm.done.${action}`)}`)
      load()
    } catch (e) {
      setMsg(e instanceof ApiError ? e.message : t('adm.failed'))
    } finally {
      setBusy(null)
    }
  }

  if (!users) return <p className="surface-note">{msg ?? t('Loading…')}</p>
  const pending = users.filter((u) => u.status === 'pending')
  const rest = users.filter((u) => u.status !== 'pending')
  return (
    <>
      {msg && <div className="notice">{msg}</div>}
      {auto && auto.limit > 0 && (
        <div className="notice" style={{ marginTop: 18 }}>
          {auto.left ? t('adm.auto.on', { left: auto.left, limit: auto.limit })
            : t('adm.auto.full', { limit: auto.limit })}
        </div>
      )}
      <h3>{t('adm.pending', { n: pending.length })}</h3>
      {pending.length === 0 && <p className="surface-note">{t('adm.pending.none')}</p>}
      {pending.map((u) => (
        <div className="admin-row" key={u.id}>
          <div>
            <b>{u.mal_username}</b>{' '}
            <a href={`https://myanimelist.net/profile/${encodeURIComponent(u.mal_username)}`}
               target="_blank" rel="noreferrer">{t('adm.mal_profile')}</a>
            <div className="surface-note">{t('adm.requested', { when: when(u.requested_at) })}</div>
          </div>
          <div className="admin-actions">
            <button className="primary" disabled={busy === u.id} onClick={() => act(u, 'approve')}>
              {t('adm.approve')}
            </button>
            <button disabled={busy === u.id}
                    onClick={() => act(u, 'reject', 'adm.confirm.reject')}>{t('adm.reject')}</button>
          </div>
        </div>
      ))}

      <h3>{t('adm.accounts', { n: rest.length })}</h3>
      <div className="admin-table admin-users">
        <table>
          <thead>
            <tr><th>{t('adm.col.account')}</th><th>{t('adm.col.status')}</th>
              <th>{t('adm.col.rated')}</th><th>{t('adm.col.recs')}</th>
              <th>{t('adm.col.active')}</th><th>{t('adm.col.last_action')}</th>
              <th>{t('adm.col.login')}</th><th>{t('adm.col.sync')}</th>
              <th>{t('adm.col.actions')}</th></tr>
          </thead>
          <tbody>
            {rest.map((u) => (
              <tr key={u.id}>
                <td className="admin-account">
                  <b>{u.mal_username}</b>{u.is_admin && <span className="chip" style={{ marginLeft: 6 }}>Admin</span>}
                  {u.onboarding === 'running' && <div className="surface-note">{t('adm.onboarding.running')}</div>}
                  {u.onboarding === 'failed' && <div className="surface-note">{t('adm.onboarding.failed')}</div>}
                </td>
                <td data-label={t('adm.col.status')}>
                  <span className={`badge ${u.status}`}>{t(`adm.status.${u.status}`)}</span></td>
                <td data-label={t('adm.col.rated')}>{u.scored} / {u.entries}</td>
                <td data-label={t('adm.col.recs')}>{u.recs}</td>
                <td data-label={t('adm.col.active')} title={when(u.last_active)}>{ago(u.last_active)}</td>
                <td data-label={t('adm.col.last_action')} title={weekSummary(u.week)}>
                  {u.last_action ? <span>
                    <span className="last-action">{actionText(u.last_action)}</span>
                    <span className="surface-note"> · {ago(u.last_action.at)}</span>
                  </span> : '—'}
                </td>
                <td data-label={t('adm.col.login')}>{when(u.last_login_at)}</td>
                <td data-label={t('adm.col.sync')}>{when(u.last_sync_at)}</td>
                <td><div className="admin-actions">
                  {u.status === 'approved' && <>
                    <a className="button-link" href={`/?user=${encodeURIComponent(u.mal_username)}`}>{t('adm.view')}</a>
                    <button disabled={busy === u.id} onClick={() => act(u, 'sync')}>{t('adm.sync')}</button>
                    <button disabled={busy === u.id} onClick={() => act(u, 'rebuild')}>{t('adm.rebuild')}</button>
                  </>}
                  {!u.is_admin && <>
                    <button disabled={busy === u.id || u.sessions === 0}
                            onClick={() => act(u, 'logout', 'adm.confirm.logout')}>
                      {t('adm.logout', { n: u.sessions })}
                    </button>
                    {u.status === 'approved'
                      ? <button disabled={busy === u.id}
                                onClick={() => act(u, 'block', 'adm.confirm.block')}>{t('adm.block')}</button>
                      : <button disabled={busy === u.id} onClick={() => act(u, 'unblock')}>{t('adm.unblock')}</button>}
                    <button disabled={busy === u.id}
                            onClick={() => act(u, 'delete', 'adm.confirm.delete')}>
                      {t('adm.delete')}
                    </button>
                  </>}
                </div></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

/** How far each account got: sign-up to a first action, and the last week. */
function Usage() {
  const { t } = useI18n()
  const when = useWhen()
  const ago = useAgo()
  const [u, setU] = useState<UsageFunnel | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  useEffect(() => {
    api.adminUsage().then(setU).catch((e) => setMsg(e instanceof ApiError ? e.message : t('adm.error')))
  }, [t])
  if (!u) return <p className="surface-note">{msg ?? t('Loading…')}</p>
  const top = Math.max(1, u.steps[0]?.users ?? 1)
  const missing = (row: UsageFunnel['users'][number]) =>
    u.steps.find((s) => !row.steps[s.step])?.step
  return (
    <>
      <p className="surface-note">
        {u.since ? t('adm.usage.since', { when: when(u.since) }) : t('adm.usage.none')}
      </p>
      <h3>{t('adm.usage.funnel')}</h3>
      <div className="funnel">
        {u.steps.map((s) => (
          <div className="funnel-row" key={s.step}>
            <span className="funnel-label">{t(`adm.usage.step.${s.step}`)}</span>
            <span className="funnel-bar"><span style={{ width: `${(s.users / top) * 100}%` }} /></span>
            <b>{s.users}</b>
          </div>
        ))}
      </div>
      <h3>{t('adm.usage.accounts')}</h3>
      <div className="admin-table">
        <table>
          <thead>
            <tr><th>{t('adm.col.account')}</th><th>{t('adm.usage.stuck')}</th>
              <th>{t('adm.usage.last_visit')}</th><th>{t('adm.usage.week')}</th></tr>
          </thead>
          <tbody>
            {u.users.map((r) => {
              const stop = missing(r)
              return (
                <tr key={r.id}>
                  <td><b>{r.mal_username}</b><div className="surface-note" style={{ margin: 0 }}>
                    {t('adm.requested', { when: when(r.signed_up) })}</div></td>
                  <td>{stop ? t(`adm.usage.step.${stop}`) : t('adm.usage.all_done')}</td>
                  <td>{ago(r.last_visit)}</td>
                  <td style={{ fontVariantNumeric: 'tabular-nums' }}>
                    {t('adm.usage.week_line', {
                      d: r.days_7, c: r.cards_7, o: r.details_7, a: r.actions_7,
                    })}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </>
  )
}

function System() {
  const { t, lang } = useI18n()
  const when = useWhen()
  const [s, setS] = useState<AdminSystem | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    api.adminSystem().then(setS).catch((e) => setErr(e instanceof ApiError ? e.message : t('adm.error')))
  }, [t])
  if (!s) return <p className="surface-note">{err ?? t('Loading…')}</p>
  const w = s.worker
  const aa = s.auto_approve
  const locale = lang === 'de' ? 'de-DE' : 'en-GB'
  const num = (n: number) => n.toLocaleString(locale)
  const short = (n: number) => n.toLocaleString(locale, { notation: 'compact', maximumFractionDigits: 1 })
  return (
    <>
      {w && (
        <>
          <h3>{t('adm.worker')}</h3>
          <div className="admin-row">
            <div>
              <b>{t('adm.worker.name')}</b>{' '}
              <span className={`badge ${w.state === 'ok' ? 'approved' : w.state === 'never' ? 'pending' : 'blocked'}`}>
                {t(`adm.worker.state.${w.state}`)}
              </span>
              <div className="surface-note">
                {t('adm.worker.seen', { when: when(w.last_seen), since: when(w.started_at) })}
              </div>
              <div className="surface-note">
                {t('adm.worker.counts', { q: w.queued, r: w.running, d: w.done_24h, f: w.failed_24h })}
                {w.oldest_queued_s !== null && w.queued > 0 &&
                  ` · ${t('adm.worker.oldest', { s: w.oldest_queued_s })}`}
              </div>
              {w.recent_failures.length > 0 && (
                <pre className="log-tail">{w.recent_failures.map((f) =>
                  `${when(f.finished_at)}  ${f.kind}  ${f.username}  ${f.error ?? ''}`).join('\n')}</pre>
              )}
            </div>
          </div>
        </>
      )}
      {aa && (
        <>
          <h3>{t('adm.auto')}</h3>
          <p className="surface-note">
            {aa.limit <= 0 ? t('adm.auto.off')
              : aa.left ? t('adm.auto.on', { left: aa.left, limit: aa.limit })
              : t('adm.auto.full', { limit: aa.limit })}
          </p>
        </>
      )}
      <h3>{t('adm.jobs')}</h3>
      <Jobs jobs={s.jobs} liveModel={s.population_model?.id} when={when} />
      <h3>{t('adm.data')}</h3>
      <div className="stat-grid wide">
        <Stat k={t('adm.count.anime')} v={num(s.counts.anime)} />
        <Stat k={t('adm.count.lists')} v={num(s.sample.lists)}
              sub={t('adm.count.lists_sub', { n: num(s.sample.used), min: s.sample.min_scored })} />
        <Stat k={t('adm.count.entries')} v={short(s.sample.entries)}
              sub={t('adm.count.entries_sub', { n: short(s.sample.scored) })} />
        <Stat k={t('adm.count.users')} v={num(s.counts.users)} />
        <Stat k={t('adm.count.pending')} v={num(s.counts.pending)} />
        <Stat k={t('adm.count.sessions')} v={num(s.counts.sessions)} />
      </div>
      <h3>{t('adm.model')}</h3>
      <p className="surface-note">
        {s.population_model ? t('adm.population', {
          id: s.population_model.id, when: when(s.population_model.created_at),
          n: num(s.population_model.users),
        }) : '—'}
      </p>
    </>
  )
}

function Stat({ k, v, sub }: { k: string; v: string; sub?: string }) {
  return (
    <div className="stat">
      <div className="k">{k}</div><div className="v">{v}</div>
      {sub && <div className="k">{sub}</div>}
    </div>
  )
}

type ProspectiveCheck = {
  pairs: number; status: 'waiting' | 'passed' | 'failed'; note?: string
  users: Record<string, { pairs: number; rho_before: number; rho_as_shown: number }>
}

type TabQuality = {
  titles: number; users: number; open: number
  added_user_mean: number | null; liked_user_mean: number | null
  disliked_user_mean: number | null; dismissed_user_mean: number | null
}

type ListQuality = {
  top: number; days: number; since: number
  tabs: Record<string, TabQuality>; seen?: Record<string, TabQuality>
}

type Period = {
  titles: number; pending: number; users: number
  positive_user_mean: number | null; negative_user_mean: number | null
}
type Paired = { users: number; change: number; se: number | null } | null
type ListChange = {
  cut: string; top: number; days: number
  tabs: Record<string, { before: Period; after: Period; paired: { positive: Paired; negative: Paired } }>
}

type ReportValue = {
  lists?: ListQuality
  since_change?: ListChange
  population_model?: { id: number; range_coverage_80_by_size: Record<string, number | null> }
  prospective_check?: ProspectiveCheck
  users?: Record<string, {
    ratings: number; half_life: number | null; range_coverage_80?: number; likely_coverage?: number
    prospective: { pairs: number; spearman?: number; bias?: number }
    gate: string | Record<string, { mean: number }>
    gate_new?: Record<string, { mean: number }>
    known_share?: number
  }>
}

/** What became of each tab's top 10 (learn.tab_quality): the part of the
 * report that judges the lists, not the predicted scores. */
function ListQualityTable({ q }: { q: ListQuality }) {
  const { t } = useI18n()
  return (
    <>
      <h3>{t('adm.lq.title')}</h3>
      <p className="surface-note">{t('adm.lq.text', { top: q.top, days: q.days, since: q.since })}</p>
      <OutcomeTable tabs={q.tabs} />
      {q.seen && (
        <>
          <p className="surface-note">{t('adm.lq.seen', { days: q.days })}</p>
          <OutcomeTable tabs={q.seen} />
        </>
      )}
      <h3>{t('adm.report.per_account')}</h3>
    </>
  )
}

/** Each tab's top 10 before and after the last change of the lists
 * (report since_change): positive and negative reactions within two weeks,
 * and the change for the accounts seen in both periods. */
function ChangeTable({ c }: { c: ListChange }) {
  const { t } = useI18n()
  const pct = (v: number | null) => (v === null ? '—' : `${(v * 100).toFixed(1)} %`)
  const diff = (p: Paired) => (p === null ? '—'
    : `${p.change >= 0 ? '+' : ''}${(p.change * 100).toFixed(1)}${p.se === null ? '' : ` ± ${(p.se * 100).toFixed(1)}`} (${p.users})`)
  return (
    <>
      <h3>{t('adm.ch.title', { cut: c.cut })}</h3>
      <p className="surface-note">{t('adm.ch.text', { top: c.top, days: c.days })}</p>
      <div className="admin-table">
        <table>
          <thead>
            <tr><th>{t('adm.lq.tab')}</th><th>{t('adm.ch.before')}</th><th>{t('adm.ch.after')}</th>
              <th>{t('adm.ch.pos_change')}</th><th>{t('adm.ch.neg_change')}</th></tr>
          </thead>
          <tbody>
            {Object.entries(c.tabs).map(([s, v]) => (
              <tr key={s} style={{ fontVariantNumeric: 'tabular-nums' }}>
                <td><b>{t(`tab.${s}`)}</b></td>
                <td>{pct(v.before.positive_user_mean)} / {pct(v.before.negative_user_mean)}
                  <div className="surface-note" style={{ margin: 0 }}>
                    {t('adm.ch.titles', { n: v.before.titles, open: v.before.pending })}</div></td>
                <td>{pct(v.after.positive_user_mean)} / {pct(v.after.negative_user_mean)}
                  <div className="surface-note" style={{ margin: 0 }}>
                    {t('adm.ch.titles', { n: v.after.titles, open: v.after.pending })}</div></td>
                <td>{diff(v.paired.positive)}</td>
                <td>{diff(v.paired.negative)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function OutcomeTable({ tabs: rows }: { tabs: Record<string, TabQuality> }) {
  const { t } = useI18n()
  const pct = (v: number | null) => (v === null ? '—' : `${(v * 100).toFixed(1)} %`)
  const tabs = Object.entries(rows)
  return (
    <>
      {tabs.length === 0 ? <p className="surface-note">{t('adm.lq.none')}</p> : (
        <div className="admin-table">
          <table>
            <thead>
              <tr><th>{t('adm.lq.tab')}</th><th>{t('adm.lq.titles')}</th><th>{t('adm.lq.added')}</th>
                <th>{t('adm.lq.liked')}</th><th>{t('adm.lq.disliked')}</th><th>{t('adm.lq.dismissed')}</th></tr>
            </thead>
            <tbody>
              {tabs.map(([s, v]) => (
                <tr key={s} style={{ fontVariantNumeric: 'tabular-nums' }}>
                  <td><b>{t(`tab.${s}`)}</b></td>
                  <td>{v.titles}<div className="surface-note" style={{ margin: 0 }}>
                    {t('adm.lq.users', { n: v.users, open: v.open })}</div></td>
                  <td>{pct(v.added_user_mean)}</td>
                  <td>{pct(v.liked_user_mean)}</td>
                  <td>{pct(v.disliked_user_mean)}</td>
                  <td>{pct(v.dismissed_user_mean)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  )
}

function Report() {
  const { t } = useI18n()
  const when = useWhen()
  const [r, setR] = useState<{ at: string | null; running: boolean; value: unknown } | null>(null)
  const load = useCallback(() => { api.adminReport().then(setR).catch(() => {}) }, [])
  useEffect(() => {
    load()
    const id = window.setInterval(load, 5000)
    return () => window.clearInterval(id)
  }, [load])
  const v = (r?.value ?? null) as ReportValue | null
  return (
    <>
      <p className="surface-note">{t('adm.report.intro')}</p>
      <button className="primary" disabled={r?.running}
              onClick={() => api.adminRunReport().then(load)}>
        {r?.running ? t('adm.report.running') : t('adm.report.run')}
      </button>
      {r?.at && <p className="surface-note">{t('adm.report.at', { when: when(r.at) })}</p>}
      {v?.since_change && <ChangeTable c={v.since_change} />}
      {v?.lists && <ListQualityTable q={v.lists} />}
      {v?.prospective_check && <ProspectiveNote c={v.prospective_check} />}
      {v?.users && Object.entries(v.users).map(([name, u]) => (
        <div className="admin-row" key={name}>
          <div>
            <b>{name}</b> · {t('adm.report.ratings', { n: u.ratings })}
            {u.half_life ? ` · ${t('adm.report.half_life', { y: u.half_life })}` : ''}
            {typeof u.gate === 'object' ? (
              <div className="surface-note">
                {t('adm.report.gate', {
                  model: u.gate.model.mean, community: u.gate['community score'].mean,
                  bias: u.gate['mean + item bias'].mean,
                })}
              </div>
            ) : <div className="surface-note">{t('adm.report.no_history')}</div>}
            {u.gate_new && (
              <div className="surface-note">
                {t('adm.report.gate_new', {
                  model: u.gate_new.model.mean, community: u.gate_new['community score'].mean,
                  bias: u.gate_new['mean + item bias'].mean,
                  p: Math.round((u.known_share ?? 0) * 100),
                })}
              </div>
            )}
            {u.range_coverage_80 !== undefined && (
              <div className="surface-note">
                {t('adm.report.coverage', { p: Math.round(u.range_coverage_80 * 100) })}
              </div>
            )}
            {u.likely_coverage !== undefined && (
              <div className="surface-note">
                {t('adm.report.likely', { p: Math.round(u.likely_coverage * 100) })}
              </div>
            )}
            <div className="surface-note">
              {t('adm.report.new', { n: u.prospective.pairs })}
              {u.prospective.spearman !== undefined &&
                ` · ${t('adm.report.new_fit', { rho: u.prospective.spearman, bias: u.prospective.bias ?? '—' })}`}
            </div>
          </div>
        </div>
      ))}
    </>
  )
}

function ProspectiveNote({ c }: { c: ProspectiveCheck }) {
  const { t } = useI18n()
  return (
    <div className="admin-row">
      <div>
        <b>{t('adm.pro.title')}</b>{' '}
        <span className={`badge ${c.status === 'failed' ? 'blocked' : c.status === 'passed' ? 'approved' : 'pending'}`}>
          {c.status === 'waiting' ? t('adm.pro.waiting', { n: c.pairs }) : t('adm.pro.count', { n: c.pairs })}
        </span>
        <div className="surface-note">
          {t('adm.pro.text')}
          {c.status === 'waiting' && ` ${t('adm.pro.until')}`}
        </div>
        {Object.entries(c.users).map(([name, u]) => (
          <div className="surface-note" key={name}>
            {t('adm.pro.user', { name, n: u.pairs, rho: u.rho_before, shown: u.rho_as_shown })}
          </div>
        ))}
      </div>
    </div>
  )
}

function Log() {
  const { t } = useI18n()
  const when = useWhen()
  const [rows, setRows] = useState<{ admin: string; action: string; target: string | null; at: string }[] | null>(null)
  useEffect(() => { api.adminLog().then(setRows).catch(() => setRows([])) }, [])
  if (!rows) return <p className="surface-note">{t('Loading…')}</p>
  if (!rows.length) return <p className="surface-note">{t('adm.log.empty')}</p>
  const action = (a: string) => {
    const key = `adm.act.${a.replace(/ /g, '_')}`
    const s = t(key)
    return s === key ? a : s
  }
  return (
    <div className="admin-table">
      <table>
        <thead><tr><th>{t('adm.log.time')}</th><th>Admin</th><th>{t('adm.log.action')}</th>
          <th>{t('adm.col.account')}</th></tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}><td>{when(r.at)}</td><td>{r.admin}</td><td>{action(r.action)}</td>
              <td>{r.target ?? '—'}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

const BELL_POLL_MS = 60_000

/** Admin only: a bell in the top bar with the number of accounts waiting for
 *  approval (also shown in the tab title), and a dropdown to approve them or
 *  open the panel. Polls while the tab is visible, and again on return. */
export function AdminBell({ onOpenPanel }: { onOpenPanel: () => void }) {
  const { t } = useI18n()
  const ago = useAgo()
  const [pending, setPending] = useState<PendingUser[]>([])
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState<number | null>(null)
  const ref = useRef<HTMLDivElement>(null)

  const load = useCallback(() => {
    if (document.visibilityState !== 'visible') return
    api.adminPending().then(setPending).catch(() => {})
  }, [])
  useEffect(() => {
    load()
    const id = window.setInterval(load, BELL_POLL_MS)
    document.addEventListener('visibilitychange', load)
    return () => {
      window.clearInterval(id)
      document.removeEventListener('visibilitychange', load)
    }
  }, [load])

  // "(2) malrec" in the tab while someone waits
  useEffect(() => {
    const base = document.title.replace(/^\(\d+\) /, '')
    document.title = pending.length ? `(${pending.length}) ${base}` : base
    return () => { document.title = document.title.replace(/^\(\d+\) /, '') }
  }, [pending.length])

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  async function approve(u: PendingUser) {
    setBusy(u.id)
    try {
      await api.adminAction(u.id, 'approve')
      setPending((p) => p.filter((x) => x.id !== u.id))
    } catch { load() } finally { setBusy(null) }
  }

  const n = pending.length
  return (
    <div className="account" ref={ref}>
      <button className={`bar-btn bell-btn${n ? ' has-news' : ''}`} aria-haspopup="menu" aria-expanded={open}
              aria-label={n ? t('bell.label_n', { n }) : t('bell.label')}
              title={n ? t('bell.label_n', { n }) : t('bell.label')}
              onClick={() => { setOpen((o) => !o); if (!open) load() }}>
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
             strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9" />
          <path d="M10.3 21a1.94 1.94 0 0 0 3.4 0" />
        </svg>
        {n > 0 && <span className="bell-count" aria-hidden="true">{n > 9 ? '9+' : n}</span>}
      </button>
      {open && (
        <div className="menu bell-menu" role="menu">
          <div className="menu-head">
            <b>{t('bell.title')}</b>
            {n === 0 && <div>{t('bell.none')}</div>}
          </div>
          {pending.map((u) => (
            <div className="bell-row" key={u.id}>
              <div className="bell-who">
                <b>{u.mal_username}</b>
                <span>{t('adm.requested', { when: ago(u.requested_at) })}</span>
              </div>
              <button className="primary" disabled={busy === u.id} onClick={() => approve(u)}>
                {t('adm.approve')}
              </button>
            </div>
          ))}
          <button onClick={() => { setOpen(false); onOpenPanel() }}>{t('bell.open')}</button>
        </div>
      )}
    </div>
  )
}
