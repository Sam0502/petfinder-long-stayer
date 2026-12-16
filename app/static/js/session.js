import { api } from './api.js';

/** In-memory session + metadata shared across views. */
export const session = { user: null, meta: null };

export async function loadSession() {
  try {
    const r = await api('/api/auth/me');
    session.user = r.user || null;
  } catch (e) {
    session.user = null;
  }
  return session.user;
}

export async function loadMeta() {
  if (!session.meta) session.meta = await api('/api/meta');
  return session.meta;
}

export async function signOut() {
  try {
    await api('/api/auth/logout', { method: 'POST', body: {} });
  } catch (e) {
    // Even if the request fails, drop the local session state.
  }
  session.user = null;
}
