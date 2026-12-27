// Every call to the backend lives here, so the rest of the app never builds
// a URL by hand. In the container nginx proxies /api to the api service; the
// Vite dev server does the same via its proxy config.
const BASE = import.meta.env.VITE_API_BASE ?? '/api'

export type Reason =
  | { kind: 'because_you_liked'; title: string; title_en?: string | null; your_score: number }
  | { kind: 'continues'; title: string; title_en?: string | null; your_score: number }
  | { kind: 'coming'; date: string | null }
  | { kind: 'tags'; tags: string[] }
  | { kind: 'same_franchise' }
  | { kind: 'deep_cut' }
  /** This Season: a later season of a series the user has not reached, scored as
   *  where the series starts for them (mal_id, title), or goes on if they are
   *  already into it (begun) */
  | { kind: 'starts_with'; mal_id: number; title: string; title_en?: string | null; begun?: boolean }
  /** what the user's own ratings clearly say about the title's attributes */
  | { kind: 'evidence'; items: Evidence[] }
  | {
      kind: 'drivers'
      items: { label: string; weight: number; personal: boolean }[]
      personal_share: number
      has_affinity: boolean
    }

/** lift = the user's series-level mean for the attribute minus their own */
export interface Evidence { kind: string; name: string; label: string; lift: number; series: number }

export interface Recommendation {
  rank: number
  mal_id: number
  title: string
  title_en: string | null
  media_type: string | null
  num_episodes: number | null
  season_year: number | null
  season: string | null
  mal_mean: number | null
  mal_popularity: number | null
  /** MAL members with the title on their list */
  mal_num_list_users?: number | null
  picture_medium: string | null
  picture_large: string | null
  synopsis: string | null
  mal_genres: string[]
  mal_studios: string[]
  predicted_score: number
  final_score: number
  novelty: number
  reasons: Reason[]
  /** the viewer's own MAL list status for this title, if any */
  list_status: string | null
  list_score?: number | null
  /** Safe Bets also lists this title (shown on the other tabs' cards) */
  also_in?: string
  /** the likeliest whole ratings (half of past errors fall in), and the chance of a 9+ */
  likely?: { low: number; high: number; p9: number } | null
}

export interface Filters {
  media_types?: string[]
  exclude_genres?: string[]
  eps_min?: number
  eps_max?: number
  year_min?: number
  year_max?: number
}

export interface Prefs {
  lang?: 'en' | 'de'
  filters?: Filters
  /** the first-visit hint was dismissed */
  intro_seen?: boolean
  /** light or dark; unset follows the system */
  theme?: 'light' | 'dark'
}

export interface Pair { id: number; status: string; outgoing: boolean; other: string }

export interface TogetherItem {
  rank: number
  mal_id: number
  title: string
  title_en: string | null
  media_type: string | null
  num_episodes: number | null
  season_year: number | null
  picture_large: string | null
  picture_medium: string | null
  mal_genres: string[] | null
  you: number
  partner: number
  together: number
}

export interface QuizCard {
  mal_id: number
  title: string
  title_en: string | null
  picture_large: string | null
  picture_medium: string | null
  season_year: number | null
  media_type: string | null
  num_episodes: number | null
  mal_genres: string[] | null
}

export interface Learning {
  status: string
  events: number
  positive: number
  negative: number
  users?: number
  users_both?: number
  since?: string | null
  min_events?: number
  min_users?: number
  relevance_points_per_sd?: number
  relevance_ci90?: [number, number]
  novelty_points?: number
  novelty_ci90?: [number, number]
  current?: { relevance_weight: number; relevance_weight_personal: number; novelty_weight: number }
}

/** A section's headline: a sentence key (i18n `taste.<key>`) and its arguments. */
export type Headline = { key: string } & Record<string, string | number>

export interface TasteGroup {
  name: string
  series: number
  mean: number
  lift: number
  z: number
  clear: boolean
}

export interface TasteTitle {
  mal_id: number
  title: string
  picture: string | null
  you: number
  mal: number
  diff: number
}

/** GET /profile/taste (malrec.taste): every section only says what the list supports. */
export interface TasteProfile {
  stats: {
    entries: number; series: number; rated: number; mean: number | null; completed: number
    watching: number; dropped: number; on_hold: number; plan_to_watch: number; hours: number
  }
  scale: { headline?: Headline; hist: number[]; compared: number; diff?: number; above?: number; below?: number }
  taste: { rated_series: number; series_mean: number; enough: boolean; min_series: number }
  genres: { headline?: Headline; clear: TasteGroup[]; listed: { name: string; n: number }[] }
  themes: { headline?: Headline; clear: TasteGroup[] }
  disagree: { headline?: Headline; above: TasteTitle[]; below: TasteTitle[]; compared: number }
  eras: {
    headline?: Headline; rows: (TasteGroup & { from: number; to: number })[]
    ages?: number[]; age_edges?: number[]; new?: number; old?: number
  }
  studios: { headline?: Headline; clear: TasteGroup[] }
  predictions: {
    headline: Headline; rmse: number; spearman: number | null
    holdout_min: number | null; holdout_max: number | null
  } | null
}

export interface SyncState {
  last_sync_at: string | null
  next_allowed_in: number
  refresh: 'idle' | 'syncing' | 'rebuilding' | 'failed' | 'timeout'
  refresh_error: string | null
  refreshed_at: number | null
}

export interface Breakdown {
  your_mean: number
  population: number
  personal: number | null
  personal_share: number
  /** tested on the newest ratings (long lists), not set from list size */
  share_measured?: boolean
  raw: number
  calibration: { slope: number; intercept: number; source?: 'own' | 'population' }
  shown: number
  because_you_liked: { mal_id: number; title: string; title_en?: string | null; your_score: number; weight: number }[]
  /** what the user's own ratings clearly say about the title's attributes
      (lift = series-level mean minus their own), best evidenced first */
  evidence?: Evidence[]
  /** the part before it, if the user has scored it (lift = score minus their mean) */
  previous?: {
    mal_id: number; title: string; title_en: string | null; your_score: number; lift: number
    relation: 'sequel' | 'side_story'
  } | null
  /** Up Next: that score counted in for half, plus how raters of both move (delta) */
  anchor?: { delta: number; shown: number } | null
  /** each side's own reasons, in that side's points */
  sides?: {
    population: { up: { label: string; value: number }[]; down: { label: string; value: number }[] }
    personal: { up: { label: string; value: number }[]; down: { label: string; value: number }[] } | null
  }
  ranking?: {
    relevance_z: number; relevance_bonus: number; novelty: number; novelty_bonus: number
    memory_bonus?: number; popularity_bonus?: number; risk_penalty?: number; passed_over?: number
    learned_bonus?: number; liked_bonus?: number
    predicted?: number; order_score?: number
    /** the risk penalty by reason (negative), when there is one */
    risk_parts?: Partial<Record<'long' | 'disagree' | 'unfamiliar' | 'acclaim', number>>
  }
}

export interface TagTitle {
  mal_id: number; title: string; title_en: string | null; media_type: string | null
  season_year: number | null; mal_mean: number | null; picture_medium: string | null
  predicted_score?: number | null
  likely?: { low: number; high: number; p9: number } | null
  list_status?: string; list_score?: number
}

export interface TagTitles {
  tag: string
  unlisted: number
  titles: TagTitle[]
  yours: TagTitle[]
  yours_total: number
}

export interface AuthState {
  signed_in: boolean
  username?: string
  mal_user_id?: number
  status?: 'pending' | 'approved' | 'rejected' | 'blocked'
  is_admin?: boolean
  picture?: string | null
}

export interface PendingUser {
  id: number
  mal_username: string
  requested_at: string | null
}

export interface AdminUser {
  id: number
  mal_username: string
  status: string
  requested_at: string | null
  approved_at: string | null
  last_login_at: string | null
  last_sync_at: string | null
  entries: number
  scored: number
  recs: number
  sessions: number
  onboarding: string | null
  is_admin: boolean
  /** any request from a signed-in session */
  last_active: string | null
  last_action: { kind: string; at: string; title: string | null; score: number | null } | null
  /** actions per kind over the last 7 days */
  week: Record<string, number>
}

/** A scheduled job's last run (malrec.joblog.status). */
export interface JobRun {
  state: 'ok' | 'partial' | 'failed' | 'overdue' | 'running' | 'never'
  at?: string
  seconds?: number | null
  did?: Record<string, number>
  problems?: { code: string; who?: string; n?: number; detail?: string }[]
}
export interface JobLogLine { at: string | null; text: string; flag: boolean }

export interface AdminSystem {
  population_model: { id: number; created_at: string; users: number } | null
  counts: Record<string, number>
  sample: { lists: number; used: number; min_scored: number; entries: number; scored: number }
  jobs: Record<string, JobRun>
  auto_approve?: { limit: number; approved: number; left: number | null }
  worker?: {
    state: 'ok' | 'stalled' | 'stuck' | 'never'
    started_at: string | null; last_seen: string | null; threads: number | null
    queued: number; running: number; failed_24h: number; done_24h: number
    oldest_queued_s: number | null; longest_running_s: number | null
    recent_failures: { kind: string; username: string; error: string | null; finished_at: string | null }[]
  }
}

export interface Surface {
  name: string
  description: string
}

export interface OnboardStatus {
  state: 'absent' | 'running' | 'done' | 'failed'
  step?: string
  step_index?: number
  step_total?: number
  error?: string | null
  ready: boolean
  username: string
}

export interface Profile {
  user: string
  entries: number
  scored: number
  completed: number
  mean_score: number | null
  top_genres: { genre: string; n: number; lift: number }[]
}

export interface ModelInfo {
  run_id: number
  algo: string
  params: Record<string, unknown>
  metrics: { spearman?: number; rmse?: number; 'ndcg@10'?: number; n_rated?: number }
  baseline: number
  top_features: [string, number][]
}

export interface SearchHit {
  mal_id: number
  title: string
  title_en: string | null
  media_type: string | null
  season_year: number | null
  mal_mean: number | null
  picture_medium: string | null
}

export interface SimilarHit {
  mal_id: number
  title: string
  title_en: string | null
  mal_mean: number | null
  picture_medium: string | null
  similarity: number
}

class ApiError extends Error {
  constructor(public status: number, message: string, public detail?: Record<string, unknown>) {
    super(message)
  }
}

// The ranges GET /recommendations accepts (api.py). A value outside them -
// "95" on its way to "1995" - is left out instead of failing the list with 422.
const FILTER_RANGE = { eps_min: [0, 10000], eps_max: [0, 10000],
                       year_min: [1900, 2100], year_max: [1900, 2100] } as const

function recQuery(user: string, limit: number, f?: Filters): string {
  const q = new URLSearchParams({ user, limit: String(limit) })
  if (f?.media_types?.length) q.set('types', f.media_types.join(','))
  if (f?.exclude_genres?.length) q.set('exclude_genres', f.exclude_genres.join(','))
  for (const k of ['eps_min', 'eps_max', 'year_min', 'year_max'] as const) {
    const v = f?.[k]
    if (v !== undefined && v !== null && v >= FILTER_RANGE[k][0] && v <= FILTER_RANGE[k][1]) {
      q.set(k, String(v))
    }
  }
  return q.toString()
}

// Fired when the API answers 401: the session ended (signed out elsewhere,
// expired, the account blocked). The app returns to its sign-in page instead
// of showing every later action's error on a page that looks signed in
// (audit 2026-10-23, FE-3).
export const SIGNED_OUT = 'malrec:signed-out'

// Sent on every state-changing call. A cross-site form cannot set it and a
// cross-origin fetch cannot send it without a CORS preflight the API refuses,
// so the server can reject forged requests that ride on the session cookie.
const CSRF = { 'X-Requested-With': 'malrec' }

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    credentials: 'same-origin',
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  if (!res.ok) {
    if (res.status === 401 && !path.startsWith('/auth/')) {
      window.dispatchEvent(new Event(SIGNED_OUT))
    }
    let msg = `${res.status} ${res.statusText}`
    let detail: Record<string, unknown> | undefined
    try {
      const body = await res.json()
      const d = body?.detail
      if (typeof d === 'string') msg = d
      else if (d && typeof d.message === 'string') { msg = d.message; detail = d }
    } catch {
      /* response had no JSON body */
    }
    throw new ApiError(res.status, msg, detail)
  }
  return res.json() as Promise<T>
}

export type UsageKind = 'app_open' | 'tab_view' | 'card_seen' | 'details_open'
export interface UsageEvent { kind: UsageKind; surface?: string; mal_id?: number; rank?: number }

export interface UsageFunnel {
  since: string | null
  steps: { step: string; users: number }[]
  users: {
    id: number; mal_username: string; status: string; signed_up: string | null
    entries: number; recs: number; first_visit: string | null; last_visit: string | null
    first_action: string | null; days_7: number; cards_7: number; details_7: number
    actions_7: number; steps: Record<string, boolean>
  }[]
}

export const api = {
  /** keepalive so a batch still goes out while the tab is being closed */
  events: (events: UsageEvent[]) =>
    req<{ recorded: number }>('/me/events', {
      method: 'POST', headers: CSRF, body: JSON.stringify({ events }), keepalive: true,
    }),
  adminUsage: () => req<UsageFunnel>('/admin/usage'),
  authMe: () => req<AuthState>('/auth/me'),

  authConfig: () => req<{ redirect_uri: string | null; register_at: string;
    operator_contact?: string | null; open_signup?: boolean }>('/auth/config'),
  deleteMe: (confirm: string) =>
    req<{ deleted: boolean }>('/me', { method: 'DELETE', headers: CSRF, body: JSON.stringify({ confirm }) }),

  /** Full-page navigation: the OAuth dance has to leave the app. */
  loginUrl: (returnTo = '/') => `${BASE}/auth/login?return_to=${encodeURIComponent(returnTo)}`,

  logout: () => req<AuthState>('/auth/logout', { method: 'POST', headers: CSRF }),

  queue: (mal_id: number, surface?: string) =>
    req<{ mal_id: number; list_status: string | null }>(
      `/me/queue/${mal_id}${surface ? `?surface=${encodeURIComponent(surface)}` : ''}`,
      { method: 'POST', headers: CSRF }),

  unqueue: (mal_id: number, surface?: string) =>
    req<{ mal_id: number; list_status: string | null }>(
      `/me/queue/${mal_id}${surface ? `?surface=${encodeURIComponent(surface)}` : ''}`,
      { method: 'DELETE', headers: CSRF }),


  onboardStatus: (username: string) =>
    req<OnboardStatus>(`/onboard/${encodeURIComponent(username)}`),

  surfaces: () => req<Surface[]>('/surfaces'),

  profile: (user: string) => req<Profile>(`/profile?user=${encodeURIComponent(user)}`),

  model: (user: string) => req<ModelInfo>(`/model?user=${encodeURIComponent(user)}`),

  recommendations: (user: string, surface: string, limit = 40, filters?: Filters) =>
    req<{ surface: string; description: string; count: number; items: Recommendation[] }>(
      `/recommendations/${surface}?${recQuery(user, limit, filters)}`,
    ),

  explain: (user: string, mal_id: number, surface: string, onList = true) =>
    req<Breakdown>(`/explain/${mal_id}?user=${encodeURIComponent(user)}&surface=${surface}`
      + (onList ? '' : '&list=false')),

  genres: () => req<string[]>('/genres'),

  tag: (tag: string, user: string) =>
    req<TagTitles>(`/tag/${encodeURIComponent(tag)}?user=${encodeURIComponent(user)}`),
  /** a seasonal shelf (malrec.seasonal), in a tag's shape */
  shelf: (name: string, user: string, limit = 24) =>
    req<TagTitles>(`/shelf/${encodeURIComponent(name)}?user=${encodeURIComponent(user)}&limit=${limit}`),

  learning: () => req<Learning>('/model/learning'),
  taste: (user: string) => req<TasteProfile>(`/profile/taste?user=${encodeURIComponent(user)}`),

  getPrefs: () => req<Prefs>('/me/prefs'),

  putPrefs: (p: Prefs) =>
    req<Prefs>('/me/prefs', { method: 'PUT', headers: CSRF, body: JSON.stringify(p) }),

  rate: (mal_id: number, score: number, source?: 'quiz') =>
    req<{ mal_id: number; list_status: string | null; list_score: number }>(
      `/me/rate/${mal_id}${source ? `?source=${source}` : ''}`,
      { method: 'POST', headers: CSRF, body: JSON.stringify({ score }) }),

  quiz: (n = 3) => req<{ cards: QuizCard[]; rated_in_round: number }>(`/me/quiz?n=${n}`),

  quizAnswer: (mal_id: number, answer: 'unseen' | 'skip') =>
    req<unknown>(`/me/quiz/${mal_id}/${answer}`, { method: 'POST', headers: CSRF }),

  sync: () => req<{ status: string; next_allowed_in: number }>('/me/sync',
    { method: 'POST', headers: CSRF }),

  syncStatus: () => req<SyncState>('/me/sync'),

  feedback: (_user: string, mal_id: number, action: string, surface?: string) =>
    req<unknown>('/feedback', {
      method: 'POST', headers: CSRF,
      body: JSON.stringify({ mal_id, action, surface }),
    }),

  undoFeedback: (_user: string, mal_id: number) =>
    req<unknown>(`/feedback/${mal_id}`, { method: 'DELETE', headers: CSRF }),

  // ---- watch together
  together: () => req<{ partners: Pair[]; incoming: Pair[]; outgoing: Pair[];
    links: { id: number; created_at: string; expires_at: string }[] }>('/together'),
  togetherLink: () =>
    req<{ url: string; expires_at: string }>('/together/link', { method: 'POST', headers: CSRF }),
  togetherPeek: (token: string) =>
    req<{ inviter: string; own: boolean }>(`/together/link/${encodeURIComponent(token)}`),
  togetherJoin: (token: string) =>
    req<{ id: number; other: string }>(`/together/link/${encodeURIComponent(token)}/accept`,
      { method: 'POST', headers: CSRF }),
  togetherWithdrawLink: (id: number) =>
    req<unknown>(`/together/link/${id}`, { method: 'DELETE', headers: CSRF }),
  togetherInvite: (username: string) =>
    req<{ status: string }>('/together/invite',
      { method: 'POST', headers: CSRF, body: JSON.stringify({ username }) }),
  togetherAccept: (id: number) =>
    req<unknown>(`/together/${id}/accept`, { method: 'POST', headers: CSRF }),
  togetherEnd: (id: number) => req<unknown>(`/together/${id}`, { method: 'DELETE', headers: CSRF }),
  togetherList: (id: number) =>
    req<{ partner: string | null; items: TogetherItem[] }>(`/together/${id}/list`),

  // ---- admin panel
  adminUsers: () => req<AdminUser[]>('/admin/users'),
  adminPending: () => req<PendingUser[]>('/admin/pending'),
  adminAction: (id: number, action: 'approve' | 'reject' | 'block' | 'unblock' | 'logout'
    | 'sync' | 'rebuild') =>
    req<unknown>(`/admin/users/${id}/${action}`, { method: 'POST', headers: CSRF }),
  adminDelete: (id: number) =>
    req<unknown>(`/admin/users/${id}`, { method: 'DELETE', headers: CSRF }),
  adminSystem: () => req<AdminSystem>('/admin/system'),
  adminJobLog: (job: string) => req<JobLogLine[]>(`/admin/system/log/${encodeURIComponent(job)}`),
  adminLog: () => req<{ admin: string; action: string; target: string | null; at: string }[]>(
    '/admin/log'),
  adminReport: () => req<{ at: string | null; running: boolean; value: unknown }>('/admin/report'),
  adminRunReport: () => req<unknown>('/admin/report', { method: 'POST', headers: CSRF }),

  /** Any title as a Recommendation-shaped item, e.g. opened from search. */
  animeFor: async (mal_id: number, user: string): Promise<Recommendation> => {
    const a = await req<Record<string, unknown>>(
      `/anime/${mal_id}?user=${encodeURIComponent(user)}`)
    return {
      rank: 0, final_score: 0, novelty: 0, reasons: [],
      mal_genres: [], mal_studios: [], ...a,
      predicted_score: (a.predicted_score as number | null) ?? NaN,
    } as unknown as Recommendation
  },

  search: (q: string) => req<SearchHit[]>(`/search?q=${encodeURIComponent(q)}&limit=12`),

  similar: (mal_id: number) => req<SimilarHit[]>(`/similar/${mal_id}?limit=5`),
}

export { ApiError }
