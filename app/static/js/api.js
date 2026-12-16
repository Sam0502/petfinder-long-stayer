/** Shared API client. All errors are normalised to ApiError. */
export class ApiError extends Error {
  constructor(status, code, message, fields = null, extra = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.fields = fields || null;
    this.extra = extra || {};
    this.retryAfter = 0;
  }
}

export async function api(path, { method = 'GET', body, form, headers = {}, signal } = {}) {
  const opts = { method, credentials: 'same-origin', headers: { Accept: 'application/json', ...headers }, signal };
  if (form) {
    opts.body = form;
  } else if (body !== undefined) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, opts);
  } catch (cause) {
    if (cause && cause.name === 'AbortError') throw cause;
    throw new ApiError(0, 'network_error', 'We couldn’t reach the server. Check your connection and try again.');
  }
  let data = null;
  try {
    data = await res.json();
  } catch (e) {
    data = null;
  }
  if (!res.ok) {
    const e = (data && data.error) || {};
    const err = new ApiError(res.status, e.code || 'error',
      e.message || 'Something went wrong on our side. Please try again.', e.fields || null, e);
    const retry = Number(res.headers.get('Retry-After') || e.retry_after_seconds || 0);
    err.retryAfter = Number.isFinite(retry) ? retry : 0;
    throw err;
  }
  return data;
}
