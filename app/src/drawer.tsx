// The panel that slides over the page from the right: a title's details, a
// tag's titles, the rating round, Watch together.
import { useLayoutEffect, useRef, type ReactNode } from 'react'
import { useI18n } from './i18n'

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

  return (
    <dialog ref={ref} className={`drawer-bg${onBack ? ' over' : ''}`} aria-label={label}
            onCancel={(e) => { e.preventDefault(); (onBack ?? onClose)() }}
            // closed by the browser itself; not the close() when it unmounts
            onClose={() => { if (ref.current) onClose() }}
            onClick={(e) => { if (e.target === ref.current) onClose() }}>
      <div ref={panel} className={`drawer${className ? ` ${className}` : ''}`} tabIndex={-1}>
        <div className="drawer-close">
          {closeText ? <button onClick={onClose}>{closeText}</button> : (
            <button className="icon" onClick={onClose} aria-label={t('Close')} title={t('Close')}>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                   strokeWidth="2.2" strokeLinecap="round" aria-hidden="true">
                <path d="M6 6l12 12M18 6L6 18" />
              </svg>
            </button>
          )}
        </div>
        {onBack && (
          <button className="link drawer-back" onClick={onBack}>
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
