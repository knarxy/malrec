// The panel that slides over the page from the right: a title's details, a
// tag's titles, the rating round, Watch together.
import { useLayoutEffect, useRef, type ReactNode } from 'react'
import { useI18n } from './i18n'

const calm = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** The panel in from its edge, or out again, and the page behind it dimmed
 *  along with it. */
function slide(d: HTMLDialogElement, out = false) {
  const opts: KeyframeAnimationOptions = {
    duration: out ? 180 : 240, fill: out ? 'forwards' : 'none',
    easing: out ? 'cubic-bezier(.4, 0, 1, 1)' : 'cubic-bezier(.2, 0, 0, 1)',
  }
  const frames = (away: Keyframe) => (out ? [{}, away] : [away, {}])
  d.animate(frames({ backgroundColor: 'transparent' }), opts)
  return d.firstElementChild!.animate(frames({ transform: 'translateX(100%)' }), opts).finished
}

/** A native modal dialog, so Escape, the focus inside it and its way back to
 *  what opened it are the browser's. The cross and a click beside the panel
 *  close it; Escape goes one title back where there is one. */
export function Drawer({ label, className, closeText, onClose, onBack, children }: {
  label: string
  className?: string
  /** a word instead of the cross, where closing means "I am done" */
  closeText?: string
  onClose: () => void
  /** opened from another title's details, which are still underneath */
  onBack?: () => void
  children: ReactNode
}) {
  const { t } = useI18n()
  const ref = useRef<HTMLDialogElement>(null)
  const panel = useRef<HTMLDivElement>(null)

  useLayoutEffect(() => {
    const d = ref.current
    if (!d) return
    const opener = document.activeElement
    if (!d.open) d.showModal()
    if (!calm()) slide(d).catch(() => { /* closed on its way in */ })
    panel.current?.focus({ preventScroll: true })
    return () => {
      d.close()
      // several closed at once: the first one's opener is still behind the
      // others when it closes, and theirs are gone with it
      queueMicrotask(() => {
        if (document.activeElement === document.body && opener instanceof HTMLElement && opener.isConnected) {
          opener.focus({ preventScroll: true })
        }
      })
    }
  }, [])

  // out the way it came, then gone. Closing a title takes the ones it was
  // opened from along (.over), not a tag's panel under them: that one stays
  const leaving = useRef(false)
  const leave = (then: () => void, all = false) => {
    if (leaving.current) return
    if (calm() || !ref.current) { then(); return }
    leaving.current = true
    const every = [...document.querySelectorAll<HTMLDialogElement>('.drawer-bg')]
    const going = [ref.current]
    for (let i = every.indexOf(ref.current); all && every[i]?.classList.contains('over'); i--) going.push(every[i - 1])
    Promise.all(going.map((d) => slide(d, true))).then(then, then)
  }
  const close = () => leave(onClose, true)
  const back = onBack && (() => leave(onBack))

  return (
    <dialog ref={ref} className={`drawer-bg${onBack ? ' over' : ''}`} aria-label={label}
            onCancel={(e) => { e.preventDefault(); (back ?? close)() }}
            // closed by the browser itself; not the close() when it unmounts, nor
            // one that is over (the event comes late: React's development mode
            // closes each new dialog once and opens it again)
            onClose={() => { if (ref.current && !ref.current.open) onClose() }}
            onClick={(e) => { if (e.target === ref.current) close() }}>
      <div ref={panel} className={`drawer${className ? ` ${className}` : ''}`} tabIndex={-1}>
        <div className="drawer-close">
          {closeText ? <button onClick={close}>{closeText}</button> : (
            <button className="icon" onClick={close} aria-label={t('Close')} title={t('Close')}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                   strokeWidth="2.2" strokeLinecap="round" aria-hidden="true">
                <path d="M6 6l12 12M18 6L6 18" />
              </svg>
            </button>
          )}
        </div>
        {back && (
          <button className="link drawer-back" onClick={back}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                 strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M15 5l-7 7 7 7" />
            </svg>
            {t('d.back')}
          </button>
        )}
        {children}
      </div>
    </dialog>
  )
}
