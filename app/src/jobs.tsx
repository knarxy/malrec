// The scheduled jobs on the admin panel's System tab: per job how the last run
// went, one line on what it did, what went wrong in it, and its whole log on
// request. The API sends codes and numbers (malrec.joblog); the words are in
// i18n.tsx under "adm.job*", "adm.did.*" and "adm.problem.*".
import { useEffect, useMemo, useRef, useState } from 'react'
import { api, ApiError, type JobLogLine, type JobRun } from './api'
import { useI18n, type T } from './i18n'

const BADGE: Record<string, string> = {
  ok: 'approved', partial: 'pending', overdue: 'pending', never: 'pending',
  failed: 'blocked', running: '',
}

function took(t: T, s: number): string {
  if (s < 100) return t('adm.took.s', { n: s })
  const min = Math.round(s / 60)
  return min < 100 ? t('adm.took.min', { n: min })
    : t('adm.took.h', { h: Math.floor(min / 60), min: min % 60 })
}

/** What the run did, as the parts of one line. */
function did(t: T, code: string, run: JobRun, liveModel: number | undefined, locale: string): string[] {
  const d = run.did ?? {}
  const has = (k: string) => typeof d[k] === 'number'
  const num = (n: number) => n.toLocaleString(locale)
  const part = (k: string, key = k) =>
    t(d[k] === 1 ? `adm.did.${key}.1` : `adm.did.${key}`, { n: num(d[k]) })
  const size = (mb: number) => mb >= 1024
    ? `${(mb / 1024).toLocaleString(locale, { maximumFractionDigits: 1 })} GB` : `${num(Math.round(mb))} MB`
  const parts: string[] = []
  if (code === 'sample') {
    for (const k of ['new', 'renewed']) if (has(k)) parts.push(part(k))
    for (const k of ['unavailable', 'missed', 'retired']) if (d[k] > 0) parts.push(part(k))
  } else if (code === 'list_sync' && has('accounts')) {
    parts.push(part('accounts'), part('rebuilt', 'changed'))
    if (has('season')) parts.push(part('season'))
    if (!run.problems?.length) parts.push(t('adm.did.clean'))
  } else if (code === 'backup' && has('mb')) {
    parts.push(size(d.mb), `${part('kept')} (${t('adm.did.total', { size: size(d.total_mb) })})`)
  } else if (code === 'upcoming') {
    for (const k of ['catalog', 'related', 'anilist']) if (has(k)) parts.push(part(k))
  } else if (code === 'monthly') {
    if (has('activated')) parts.push(t('adm.did.live', { id: d.activated }), part('rebuilt'))
    else if (has('candidate')) {
      parts.push(d.candidate === liveModel ? t('adm.did.refused_live', { id: d.candidate })
        : t('adm.did.refused', { id: d.candidate, kept: d.kept ?? '—' }))
    }
    if (has('anilist')) parts.push(part('anilist'))
  }
  return parts
}

export function Jobs({ jobs, liveModel, when }: {
  jobs: Record<string, JobRun>; liveModel: number | undefined
  when: (iso: string | null | undefined) => string
}) {
  const { t, lang } = useI18n()
  const [open, setOpen] = useState<string | null>(null)
  return (
    <>
      {Object.entries(jobs).map(([code, run]) => {
        const parts = did(t, code, run, liveModel, lang === 'de' ? 'de-DE' : 'en-GB')
        return (
          <div className="admin-row job" key={code}>
            <div>
              <b>{t(`adm.job.${code}`)}</b>{' '}
              <span className={`badge ${BADGE[run.state] ?? ''}`}>{t(`adm.jobstate.${run.state}`)}</span>
              {parts.length > 0 && <div className="job-did">{parts.join(' · ')}</div>}
              {run.problems && run.problems.length > 0 && (
                <ul className="job-problems">
                  {run.problems.map((p, i) => (
                    <li key={i}>
                      {t(`adm.problem.${p.code}`, { n: p.n ?? '', who: p.who ?? '' })}
                      {p.detail && <code>{p.detail}</code>}
                    </li>
                  ))}
                </ul>
              )}
              {run.at && (
                <div className="surface-note">
                  {t(run.state === 'running' ? 'adm.running_since' : 'adm.last_run', { when: when(run.at) })}
                  {run.seconds != null && ` · ${took(t, run.seconds)}`}
                </div>
              )}
            </div>
            {run.at && (
              <div className="admin-actions">
                <button onClick={() => setOpen(code)}>{t('adm.joblog.open')}</button>
              </div>
            )}
          </div>
        )
      })}
      {open && <JobLog code={open} sub={when(jobs[open]?.at)} onClose={() => setOpen(null)} />}
    </>
  )
}

/** The whole log of a job's last run. A native modal dialog: Escape, the focus
 *  inside it and its way back to the button are the browser's. */
function JobLog({ code, sub, onClose }: { code: string; sub: string; onClose: () => void }) {
  const { t, lang } = useI18n()
  const ref = useRef<HTMLDialogElement>(null)
  const [lines, setLines] = useState<JobLogLine[] | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [onlyFlagged, setOnlyFlagged] = useState(false)

  useEffect(() => { if (!ref.current?.open) ref.current?.showModal() }, [])
  useEffect(() => {
    api.adminJobLog(code).then(setLines)
      .catch((e) => setErr(e instanceof ApiError ? e.message : t('adm.error')))
  }, [code, t])

  const flagged = useMemo(() => (lines ?? []).filter((l) => l.flag).length, [lines])
  const clock = (iso: string) => new Date(iso).toLocaleTimeString(lang === 'de' ? 'de-DE' : 'en-GB')
  return (
    <dialog ref={ref} className="job-log" aria-labelledby="job-log-h" onClose={onClose}
            onClick={(e) => { if (e.target === ref.current) ref.current?.close() }}>
      <div className="job-log-in">
        <header>
          <div>
            <h2 id="job-log-h">{t(`adm.job.${code}`)}</h2>
            <div className="surface-note">{sub}</div>
          </div>
          <button onClick={() => ref.current?.close()}>{t('Close')}</button>
        </header>
        {flagged > 0 && (
          <label className="job-log-filter">
            <input type="checkbox" checked={onlyFlagged}
                   onChange={(e) => setOnlyFlagged(e.target.checked)} />
            {t('adm.joblog.flagged', { n: flagged })}
          </label>
        )}
        <div className="job-log-lines" tabIndex={0}>
          {!lines && <p className="surface-note">{err ?? t('Loading…')}</p>}
          {lines?.length === 0 && <p className="surface-note">{t('adm.joblog.none')}</p>}
          {lines?.map((l, i) => (!onlyFlagged || l.flag) && (
            <div className={l.flag ? 'line hit' : 'line'} key={i}>
              <time>{l.at && clock(l.at)}</time><span>{l.text}</span>
            </div>
          ))}
        </div>
      </div>
    </dialog>
  )
}
