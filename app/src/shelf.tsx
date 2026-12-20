// The winter shelf (December to February; App shows it while snowSeason()):
// a row of its own under the tabs that opens into a horizontal strip of the
// season's titles, best for the viewer first (api.shelf, malrec.seasonal).
// Whether it is open is kept in this browser.
import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type TagTitle } from './api'
import { useI18n } from './i18n'
import { track } from './usage'

const KEY = 'malrec.shelf.winter'

function storedOpen(): boolean {
  try { return localStorage.getItem(KEY) === 'open' } catch { return false }
}

export function WinterShelf({ user, onOpen }: { user: string; onOpen: (mal_id: number) => void }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(storedOpen)
  const [items, setItems] = useState<TagTitle[] | null | undefined>(undefined)
  const strip = useRef<HTMLDivElement>(null)
  const [ends, setEnds] = useState({ start: true, end: true })

  useEffect(() => {
    if (!open) return
    let alive = true
    setItems(undefined)
    api.shelf('winter', user).then((d) => {
      if (!alive) return
      setItems(d.titles)
      track({ kind: 'tab_view', surface: 'winter' })
    }).catch(() => alive && setItems(null))
    return () => { alive = false }
  }, [open, user])

  // which arrows make sense: none at the start, none at the end
  const measure = useCallback(() => {
    const el = strip.current
    if (!el) return
    setEnds({ start: el.scrollLeft < 4, end: el.scrollLeft + el.clientWidth > el.scrollWidth - 4 })
  }, [])
  useEffect(() => {
    measure()
    window.addEventListener('resize', measure)
    return () => window.removeEventListener('resize', measure)
  }, [items, measure])

  const toggle = () => {
    const next = !open
    setOpen(next)
    try { localStorage.setItem(KEY, next ? 'open' : 'closed') } catch { /* storage blocked */ }
  }
  const page = (dir: 1 | -1) => {
    const el = strip.current
    if (!el) return
    const calm = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    el.scrollBy({ left: dir * el.clientWidth * 0.85, behavior: calm ? 'auto' : 'smooth' })
  }

  return (
    <div className="shelf-row">
      <button className="shelf-chip" aria-expanded={open} aria-controls="winter-shelf" onClick={toggle}>
        <span aria-hidden="true">❄️</span> {t('shelf.winter.chip')}
      </button>
      {open && (
        <section className="shelf" id="winter-shelf" aria-label={t('shelf.winter.chip')}>
          <p className="surface-note">{t('shelf.winter.note')}</p>
          {items === null || (items && items.length === 0) ? (
            <p className="surface-note">{t('tag.none')}</p>
          ) : (
            <div className="shelf-strip-wrap">
              {!ends.start && (
                <button className="shelf-arrow prev" aria-label={t('shelf.prev')} onClick={() => page(-1)}>‹</button>
              )}
              <div className="shelf-strip" ref={strip} onScroll={measure}>
                {items === undefined
                  ? Array.from({ length: 8 }, (_, i) => <span key={i} className="shelf-item skeleton" />)
                  : items.map((r) => (
                    <button key={r.mal_id} className="shelf-item" onClick={() => onOpen(r.mal_id)}>
                      {r.picture_medium
                        ? <img src={r.picture_medium} alt="" loading="lazy" />
                        : <span className="shelf-noimg" />}
                      <span className="shelf-title">{r.title_en || r.title}</span>
                      <span className="shelf-sub">
                        {r.predicted_score != null && (
                          <><b>{r.predicted_score.toFixed(1)}</b> {t('card.for_you')} · </>
                        )}
                        {r.season_year ?? ''}
                      </span>
                    </button>
                  ))}
              </div>
              {!ends.end && (
                <button className="shelf-arrow next" aria-label={t('shelf.next')} onClick={() => page(1)}>›</button>
              )}
            </div>
          )}
        </section>
      )}
    </div>
  )
}
