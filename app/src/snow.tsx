import type { CSSProperties } from 'react'

/** A few snowflakes drifting through the top bar from December to February: a
 *  seasonal touch, nothing more. Decoration only (aria-hidden, no pointer
 *  events, behind the bar's content), animated in CSS, half of them on a
 *  phone, none for anyone whose system asks for reduced motion (styles.css,
 *  "winter"). */

const COUNT = 18

/** The same pseudo-random value for a flake and a property on every render,
 *  so the flakes do not jump when the bar re-renders. */
function rand(i: number, k: number): number {
  const x = Math.sin(i * 12.9898 + k * 78.233) * 43758.5453
  return x - Math.floor(x)
}

const FLAKES: CSSProperties[] = Array.from({ length: COUNT }, (_, i) => {
  const size = 3 + Math.round(rand(i, 1) * 3)                 // 3-6 px
  return {
    left: `${((i + rand(i, 2)) / COUNT) * 100}%`,             // spread over the width
    width: size,
    height: size,
    animationDuration: `${(7 + rand(i, 3) * 6).toFixed(1)}s`,
    animationDelay: `${(-rand(i, 4) * 13).toFixed(1)}s`,       // already falling at first paint
    '--sway': `${Math.round((rand(i, 5) - 0.5) * 24)}px`,
    '--o': (0.6 + rand(i, 6) * 0.4).toFixed(2),
  } as CSSProperties
})

/** December, January and February, by the viewer's own clock. */
export function snowSeason(d: Date = new Date()): boolean {
  const m = d.getMonth()
  return m === 11 || m <= 1
}

export function Snow() {
  if (!snowSeason()) return null
  return (
    <div className="snow" aria-hidden="true">
      {FLAKES.map((style, i) => <i key={i} style={style} />)}
    </div>
  )
}

/** Christmas proper: the 1st to the 26th of December. */
export function hatSeason(d: Date = new Date()): boolean {
  return d.getMonth() === 11 && d.getDate() <= 26
}

/** A small Santa hat on the brand's first letter (or its mark): put it first
 *  inside .brand. It takes no room; styles.css places it. */
export function SantaHat() {
  if (!hatSeason()) return null
  return (
    <span className="santa-hat" aria-hidden="true">
      <svg viewBox="0 0 32 26">
        <path d="M3 19C4 9 10 2 17 2c5 0 9 4 10 11l-2.5.5c-1-3.5-3.5-5.5-6-4.5C17 10 17 14 17 19z"
              fill="var(--hat)" />
        <circle cx="26.5" cy="15" r="3.4" fill="var(--hat-fur)" stroke="var(--hat-line)" strokeWidth="1" />
        <rect x="1" y="17.5" width="18.5" height="6.5" rx="3.25" fill="var(--hat-fur)"
              stroke="var(--hat-line)" strokeWidth="1" />
      </svg>
    </span>
  )
}
