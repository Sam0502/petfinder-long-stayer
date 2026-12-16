import { api, ApiError } from '../api.js';
import { session, loadSession, signOut } from '../session.js';
import {
  el, mount, loadingBlock, errorState, fmtRM, fmtDateTime, toast, field,
} from '../dom.js';
import { statusPill, exampleBadge } from '../components.js';

const STATUSES = [
  ['all', 'All statuses'],
  ['allocated', 'Allocated (refundable)'],
  ['paid', 'Paid'],
  ['released', 'Released'],
  ['refunded', 'Refunded'],
  ['failed', 'Failed'],
];
const STATUS_KEYS = new Set(STATUSES.map(([k]) => k));
const SPECIES = { dog: 'Dog', cat: 'Cat' };

function readParams() {
  const p = new URLSearchParams(window.location.search);
  const status = (p.get('status') || 'all').toLowerCase();
  return {
    status: STATUS_KEYS.has(status) ? status : 'all',
    q: (p.get('q') || '').trim().slice(0, 80),
  };
}

function flagPill(flag) {
  if (flag.status === 'open') return statusPill('open', 'Open');
  if (flag.status === 'dismissed') return statusPill('dismissed', 'Dismissed');
  const resolution = flag.resolution || 'resolved';
  if (resolution === 'refunded') return statusPill('refunded', 'Resolved · refunded (simulated)');
  if (resolution === 'approved') return statusPill('approved', 'Approved');
  if (resolution === 'dismissed') return statusPill('dismissed', 'Dismissed');
  return statusPill('resolved', 'Resolved');
}

function forbiddenPanel(root, ctx) {
  const user = session.user;
  const signOutAndSwitch = el('button', { type: 'button', class: 'btn btn--secondary' }, 'Sign out and use the admin demo account');
  signOutAndSwitch.addEventListener('click', async () => {
    signOutAndSwitch.disabled = true;
    await signOut();
    ctx.setUser(null);
    ctx.navigate('/rescuer/login?next=/admin', { replace: true });
  });
  mount(root, el('div', { class: 'container' },
    el('div', { class: 'notfound' },
      el('p', { class: 'notfound__code' }, '403 · admin only'),
      el('h1', null, 'Admin access required'),
      el('p', { class: 'lead' },
        `You’re signed in as ${user.display_name} (${user.email}), which is a rescuer account. The full pledge ledger, ` +
        'simulated refunds and the review queue are limited to the platform admin demo account.'),
      el('div', { class: 'form-actions' },
        el('a', { class: 'btn btn--primary', href: '/rescuer' }, 'Go to your triage queue'),
        signOutAndSwitch))));
}

export async function renderAdmin(root, ctx) {
  if (!session.user) await loadSession();
  if (ctx.signal.aborted) return;
  if (!session.user) {
    ctx.navigate('/rescuer/login?next=/admin', { replace: true });
    return;
  }
  if (session.user.role !== 'admin') {
    forbiddenPanel(root, ctx);
    return;
  }

  const params = readParams();
  const view = {
    status: params.status,
    q: params.q,
    data: null,
    pendingRefund: null,
    actionBusy: false,
  };

  mount(root, el('div', { class: 'container' }, loadingBlock('Loading the demo ledger…')));

  /* ------------------------------------------------------------------ shell */
  const signOutBtn = el('button', { type: 'button', class: 'btn btn--secondary btn--small', id: 'admin-signout' }, 'Sign out');
  signOutBtn.addEventListener('click', async () => {
    signOutBtn.disabled = true;
    await signOut();
    ctx.setUser(null);
    toast('Signed out.');
    ctx.navigate('/', { replace: true });
  });

  const tilesEl = el('div', { class: 'tiles', role: 'list', 'aria-label': 'Ledger summary' });
  const tableEl = el('div', { class: 'table-wrap', role: 'region', 'aria-label': 'Pledge ledger table', tabindex: '0' });
  const flagsEl = el('div', { class: 'flags-list' });
  const auditEl = el('ul', { class: 'audit-list' });
  const rateEl = el('div', { class: 'rate-cols' });
  const matchesEl = el('ul', { class: 'rate-list' });
  const flagsCountEl = el('span', { class: 'tag tag--example' });

  const statusSel = el('select', { id: 'ledger-status' }, ...STATUSES.map(([v, label]) => el('option', { value: v }, label)));
  statusSel.value = view.status;
  const searchInput = el('input', {
    type: 'search', id: 'ledger-q', placeholder: 'Ref, pet, donor, email or rescuer', maxlength: '80', autocomplete: 'off',
  });
  searchInput.value = view.q;
  const applyBtn = el('button', { type: 'submit', class: 'btn btn--secondary btn--small' }, 'Apply');
  const resetBtn = el('button', { type: 'button', class: 'link-button', id: 'ledger-reset', hidden: true }, 'Reset filters');

  const toolbar = el('form', { class: 'toolbar', id: 'ledger-toolbar', role: 'search', 'aria-label': 'Filter the pledge ledger', novalidate: true },
    field({ id: 'ledger-status', label: 'Status', control: statusSel }),
    field({ id: 'ledger-q', label: 'Search ledger', control: searchInput }),
    applyBtn,
    resetBtn);

  function syncUrl() {
    const p = new URLSearchParams();
    if (view.status !== 'all') p.set('status', view.status);
    if (view.q.trim()) p.set('q', view.q.trim());
    const qs = p.toString();
    window.history.replaceState(window.history.state, '', qs ? `/admin?${qs}` : '/admin');
  }

  function syncReset() {
    resetBtn.hidden = !(view.status !== 'all' || view.q.trim() !== '');
  }

  statusSel.addEventListener('change', () => { view.status = statusSel.value; syncUrl(); syncReset(); load({ focusId: 'ledger-status' }); });
  toolbar.addEventListener('submit', (ev) => {
    ev.preventDefault();
    view.q = searchInput.value.trim().slice(0, 80);
    searchInput.value = view.q;
    syncUrl(); syncReset();
    load({ focusId: 'ledger-title' });
  });
  resetBtn.addEventListener('click', () => {
    view.status = 'all'; view.q = ''; view.pendingRefund = null;
    statusSel.value = 'all'; searchInput.value = '';
    syncUrl(); syncReset();
    load({ focusId: 'ledger-status' });
  });

  const user = session.user;
  const head = el('header', { class: 'dash-head' },
    el('div', null,
      el('p', { class: 'eyebrow' }, 'Demo operations · admin'),
      el('h1', null, 'Platform ledger'),
      el('p', { class: 'dash-head__meta' },
        el('span', null, 'Platform team'),
        el('span', { class: 'dot', 'aria-hidden': 'true' }, '·'),
        el('span', null, user.email),
        el('span', { class: 'tag tag--sim' }, 'Demo account'))),
    el('div', { class: 'dash-head__actions' },
      el('a', { class: 'btn btn--secondary btn--small', href: '/sponsors' }, 'Mock sponsors'),
      el('a', { class: 'btn btn--secondary btn--small', href: '/' }, 'Public feed'),
      signOutBtn));

  const ledgerSection = el('section', { class: 'card panel', 'aria-labelledby': 'ledger-title' },
    el('div', { class: 'panel__head' },
      el('div', null,
        el('h2', { id: 'ledger-title', tabindex: '-1' }, 'Pledge ledger'),
        el('p', { class: 'panel__sub' }, 'Newest first · up to 500 rows · example (EX-) and live (PL-/SM-) rows share one ledger')),
      el('p', { class: 'panel__sub' }, 'Scroll sideways for older columns on narrow screens')),
    toolbar,
    tableEl);
  const auditSection = el('section', { class: 'card panel', 'aria-labelledby': 'audit-title' },
    el('div', { class: 'panel__head' },
      el('div', null,
        el('h2', { id: 'audit-title' }, 'Recent audit log'),
        el('p', { class: 'panel__sub' }, 'Latest 40 entries: pledges, releases, refunds, flags, status changes and sign-ins.'))),
    auditEl);
  const flagsSection = el('section', { class: 'card panel', 'aria-labelledby': 'flags-title' },
    el('div', { class: 'panel__head' },
      el('div', null,
        el('h2', { id: 'flags-title', tabindex: '-1' }, 'Review queue'),
        el('p', { class: 'panel__sub' }, 'Open items first. Refund is offered only when the linked pledge is still allocated.')),
      flagsCountEl),
    flagsEl);
  const rateSection = el('section', { class: 'card panel', 'aria-labelledby': 'rate-title' },
    el('div', { class: 'panel__head' },
      el('div', null,
        el('h2', { id: 'rate-title' }, 'Rate limits'),
        el('p', { class: 'panel__sub' }, 'Hashed buckets in the last 24 hours and the most recent events.'))),
    rateEl);
  const matchesSection = el('section', { class: 'card panel', 'aria-labelledby': 'matches-title' },
    el('div', { class: 'panel__head' },
      el('div', null,
        el('h2', { id: 'matches-title' }, 'Mock sponsor matches'),
        el('p', { class: 'panel__sub' }, 'Simulated brand pool matches land in the same ledger as SM- pledges.'))),
    matchesEl);

  const page = el('div', { class: 'container' },
    head,
    el('div', { class: 'notice notice--sim', role: 'note' },
      el('p', null, el('strong', null, 'Simulated ledger — no real money moves. '),
        'Pledges arrive allocated to the rescuer and become released when the rescuer posts an update. Refunds are simulated ' +
        'and only allowed while a pledge is allocated; released pledges cannot be refunded in the demo. Flags open automatically ' +
        'on pledges over RM 400 and on bursts of declined cards.')),
    tilesEl,
    el('div', { class: 'admin-ledger' }, ledgerSection),
    el('div', { class: 'admin-grid admin-grid--even' },
      el('div', null, flagsSection, rateSection),
      el('div', null, auditSection, matchesSection)));

  mount(root, page);
  syncReset();

  /* ------------------------------------------------------------------ renderers */
  function renderTiles() {
    const s = (view.data && view.data.summary) || {};
    const tile = (value, label, accent = false) => el('div', { class: `tile${accent ? ' tile--accent' : ''}`, role: 'listitem' },
      el('span', { class: 'tile__value' }, value),
      el('span', { class: 'tile__label' }, label));
    const open = Number(s.open_flags) || 0;
    mount(tilesEl,
      tile(fmtRM(s.total_pledged_cents || 0), `${s.pledges_count || 0} pledges in the ledger · ${fmtRM(s.month_pledged_cents || 0)} this month`),
      tile(fmtRM(s.allocated_cents || 0), 'Allocated, waiting on rescuer updates'),
      tile(fmtRM(s.released_cents || 0), 'Released to rescuers (simulated payouts)'),
      tile(fmtRM(s.refunded_cents || 0), 'Refunded (simulated)'),
      tile(String(open), open ? 'Open review items need a decision' : 'Open review items — all clear', open > 0));
  }

  function refundCell(p) {
    const td = el('td', { class: 'data-table__actions' });
    if (!p.refundable) {
      td.append(el('span', { class: 'small muted' }, p.status === 'released' ? 'Released — not refundable' : '—'));
      return td;
    }
    if (view.pendingRefund === p.reference) {
      const confirmBtn = el('button', { type: 'button', class: 'btn btn--danger btn--small', 'aria-label': `Confirm simulated refund of ${p.reference}` }, 'Confirm refund');
      const cancelBtn = el('button', { type: 'button', class: 'btn btn--ghost btn--small' }, 'Cancel');
      confirmBtn.addEventListener('click', () => doRefund(p, confirmBtn, cancelBtn));
      cancelBtn.addEventListener('click', () => {
        view.pendingRefund = null;
        renderTable();
        const again = document.getElementById(`refund-${p.reference}`);
        if (again) again.focus();
      });
      td.append(confirmBtn, cancelBtn);
    } else {
      const btn = el('button', {
        type: 'button', class: 'btn btn--secondary btn--small', id: `refund-${p.reference}`,
        'aria-label': `Refund ${p.reference} (simulated), ${fmtRM(p.amount_cents)}`,
      }, 'Refund…');
      btn.addEventListener('click', () => {
        view.pendingRefund = p.reference;
        renderTable();
        const first = tableEl.querySelector('.btn--danger');
        if (first) first.focus();
      });
      td.append(btn);
    }
    return td;
  }

  function renderTable() {
    const pledges = (view.data && view.data.pledges) || [];
    tableEl.setAttribute('aria-busy', 'false');
    const caption = document.createElement('caption');
    caption.textContent = pledges.length
      ? `Showing ${pledges.length} pledge${pledges.length === 1 ? '' : 's'}${pledges.length >= 500 ? ' (capped at 500)' : ''}`
      : 'No pledges to show';
    const thead = el('thead', null,
      el('tr', null,
        el('th', { scope: 'col' }, 'Reference'),
        el('th', { scope: 'col' }, 'Pet'),
        el('th', { scope: 'col' }, 'Donor'),
        el('th', { scope: 'col', class: 'num' }, 'Amount'),
        el('th', { scope: 'col' }, 'Status'),
        el('th', { scope: 'col' }, 'Recorded'),
        el('th', { scope: 'col' }, 'Action')));
    const tbody = el('tbody');
    if (!pledges.length) {
      tbody.append(el('tr', null,
        el('td', { colspan: '7', class: 'table-empty' },
          'No pledges match these filters. Try “All statuses” or clear the search.')));
    }
    for (const p of pledges) {
      const refCell = el('td', null,
        el('span', { class: 'ref' }, p.reference),
        p.is_example ? el('div', null, exampleBadge(true)) : null,
        p.brand_match ? el('div', null, el('span', { class: 'tag tag--brand' }, `${p.brand_match.name} (mock)`)) : null);
      const petCell = el('td', null,
        el('a', { href: `/pet/${encodeURIComponent(p.pet_id)}` }, p.pet_display_name),
        el('span', { class: 'sub' }, `${SPECIES[p.pet_species] || p.pet_species}${p.pet_state ? ` · ${p.pet_state}` : ''} · ${p.rescuer_name}`));
      const donorCell = el('td', null, p.donor_name, el('span', { class: 'sub' }, p.donor_email_masked));
      const amountCell = el('td', { class: 'num' },
        el('strong', null, fmtRM(p.amount_cents)),
        el('span', { class: 'sub' }, p.cadence === 'monthly' ? 'Monthly (simulated)' : 'One-time'));
      const statusCell = el('td', null, statusPill(p.status, p.status_label),
        el('span', { class: 'sub' }, p.status === 'allocated' ? 'Refundable (simulated)' : p.status === 'released' ? 'Payout simulated' : ''));
      const createdCell = el('td', null,
        el('time', { datetime: p.created_at }, fmtDateTime(p.created_at)),
        p.released_at ? el('span', { class: 'sub' }, `Released ${fmtDateTime(p.released_at)}`) : null,
        p.closed_at ? el('span', { class: 'sub' }, `Closed ${fmtDateTime(p.closed_at)}`) : null);
      tbody.append(el('tr', null, refCell, petCell, donorCell, amountCell, statusCell, createdCell, refundCell(p)));
    }
    mount(tableEl, el('table', { class: 'data-table' }, caption, thead, tbody));
  }

  function renderFlags() {
    const flags = (view.data && view.data.flags) || [];
    const open = flags.filter((f) => f.status === 'open').length;
    flagsCountEl.textContent = open ? `${open} open` : 'None open';
    if (!flags.length) {
      mount(flagsEl, el('p', { class: 'small muted' },
        'No review items. A flag opens on any pledge over RM 400 or after a burst of declined cards.'));
      return;
    }
    mount(flagsEl, flags.map(flagCard));
  }

  function flagCard(flag) {
    const open = flag.status === 'open';
    const card = el('article', { class: `flag-card${open ? ' flag-card--open' : ''}`, 'aria-label': `${flag.kind_label} review item` },
      el('div', { class: 'flag-card__head' },
        flagPill(flag),
        el('span', { class: 'flag-card__title' }, flag.kind_label),
        el('span', { class: 'flag-card__ref' }, flag.entity_display)),
      el('p', { class: 'flag-card__detail' }, flag.detail),
      el('p', { class: 'flag-card__meta' },
        `Raised ${fmtDateTime(flag.created_at)}`,
        flag.pledge_status ? ` · linked pledge is ${flag.pledge_status}` : ''));
    if (open) {
      const actions = el('div', { class: 'flag-card__actions' });
      const approve = el('button', { type: 'button', class: 'btn btn--secondary btn--small' }, 'Approve');
      const dismiss = el('button', { type: 'button', class: 'btn btn--ghost btn--small' }, 'Dismiss');
      approve.addEventListener('click', () => doFlagAction(flag, 'approve', card, approve));
      dismiss.addEventListener('click', () => doFlagAction(flag, 'dismiss', card, dismiss));
      actions.append(approve, dismiss);
      if (flag.refundable) {
        const refund = el('button', { type: 'button', class: 'btn btn--danger btn--small' }, 'Refund pledge (simulated)');
        refund.addEventListener('click', () => doFlagAction(flag, 'refund', card, refund));
        actions.append(refund);
      } else {
        actions.append(el('span', { class: 'small muted' }, 'No refund available for this item.'));
      }
      card.append(actions);
    } else {
      card.append(el('p', { class: 'flag-card__meta' },
        `Closed ${fmtDateTime(flag.resolved_at)}${flag.resolved_by ? ` by ${flag.resolved_by}` : ''}`));
    }
    return card;
  }

  function renderAudit() {
    const rows = (view.data && view.data.audit) || [];
    if (!rows.length) {
      mount(auditEl, el('li', { class: 'audit-item' }, el('span', { class: 'muted small' }, 'No audit entries yet.')));
      return;
    }
    mount(auditEl, rows.map((a) => {
      let detail = '';
      try { detail = JSON.stringify(a.detail); } catch (e) { detail = ''; }
      if (detail && detail.length > 160) detail = `${detail.slice(0, 157)}…`;
      return el('li', { class: 'audit-item' },
        el('div', { class: 'audit-item__top' },
          el('span', { class: 'audit-item__action' }, a.action),
          el('span', { class: 'audit-item__meta' }, `${a.entity} ${a.entity_id} · ${fmtDateTime(a.created_at)}`)),
        el('span', { class: 'audit-item__meta' }, `by ${a.actor}`),
        detail ? el('span', { class: 'audit-item__detail' }, detail) : null);
    }));
  }

  function renderRate() {
    const r = (view.data && view.data.rate_limits) || { summary_24h: [], recent: [] };
    const summary = r.summary_24h || [];
    const recent = r.recent || [];
    const left = el('div', null,
      el('h3', { class: 'small' }, 'Counts by action (24 h)'),
      summary.length
        ? el('ul', { class: 'rate-list' }, summary.map((s) => el('li', null,
          el('span', { class: 'rate-list__label' }, s.action), el('span', { class: 'mono' }, String(s.count)))))
        : el('p', { class: 'small muted' }, 'No rate-limited events in the last 24 hours.'));
    const right = el('div', null,
      el('h3', { class: 'small' }, 'Recent events'),
      recent.length
        ? el('ul', { class: 'rate-list' }, recent.map((ev) => el('li', null,
          el('span', { class: 'rate-list__label' }, ev.action),
          el('span', { class: 'mono', title: ev.bucket }, fmtDateTime(ev.created_at)))))
        : el('p', { class: 'small muted' }, 'No events recorded yet.'));
    mount(rateEl, left, right);
  }

  function renderMatches() {
    const rows = (view.data && view.data.sponsor_matches) || [];
    if (!rows.length) {
      mount(matchesEl, el('li', { class: 'small muted' }, 'No sponsor matches yet. Open Mock sponsors to simulate one.'));
      return;
    }
    mount(matchesEl, rows.map((m) => el('li', null,
      el('span', { class: 'rate-list__label' },
        `${m.brand_name} matched ${fmtRM(m.amount_cents)}`,
        el('br'),
        m.pet_id ? el('a', { href: `/pet/${encodeURIComponent(m.pet_id)}` }, m.pet_display_name || m.pet_id) : 'pet removed',
        ' ',
        exampleBadge(m.is_example)),
      el('span', { class: 'mono' },
        el('a', { href: `/receipt/${encodeURIComponent(m.pledge_ref)}` }, m.pledge_ref),
        el('br'),
        fmtDateTime(m.created_at)))));
  }

  function applyData() {
    renderTiles();
    renderTable();
    renderFlags();
    renderAudit();
    renderRate();
    renderMatches();
  }

  /* ------------------------------------------------------------------ actions */
  async function doRefund(p, confirmBtn, cancelBtn) {
    if (view.actionBusy) return;
    view.actionBusy = true;
    confirmBtn.disabled = true; cancelBtn.disabled = true;
    confirmBtn.textContent = 'Refunding…';
    try {
      const res = await api(`/api/admin/pledges/${encodeURIComponent(p.reference)}/refund`, {
        method: 'POST', body: {}, signal: ctx.signal,
      });
      toast(res.message || 'Simulated refund recorded.');
      view.pendingRefund = null;
      view.actionBusy = false;
      await load({ focusId: 'ledger-title' });
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      view.actionBusy = false;
      view.pendingRefund = null;
      if (e instanceof ApiError && e.status === 401) { handleAuth(e); return; }
      toast((e && e.message) || 'The simulated refund could not be recorded.', 'error');
      await load({ focusId: 'ledger-title' });
    }
  }

  async function doFlagAction(flag, action, card, button) {
    if (view.actionBusy) return;
    view.actionBusy = true;
    const buttons = card.querySelectorAll('button');
    buttons.forEach((b) => { b.disabled = true; });
    button.textContent = 'Saving…';
    try {
      const res = await api(`/api/admin/flags/${flag.id}`, {
        method: 'POST', body: { action }, signal: ctx.signal,
      });
      toast(res.message || 'Review item updated.');
      view.actionBusy = false;
      await load({ focusId: 'flags-title' });
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      view.actionBusy = false;
      if (e instanceof ApiError && e.status === 401) { handleAuth(e); return; }
      toast((e && e.message) || 'That review action could not be saved.', 'error');
      await load({ focusId: 'flags-title' });
    }
  }

  function handleAuth(e) {
    session.user = null;
    ctx.setUser(null);
    ctx.navigate('/rescuer/login?next=/admin', { replace: true });
    void e;
  }

  async function load({ focusId = null } = {}) {
    const p = new URLSearchParams();
    if (view.status !== 'all') p.set('status', view.status);
    if (view.q.trim()) p.set('q', view.q.trim());
    const qs = p.toString();
    tableEl.setAttribute('aria-busy', 'true');
    try {
      const data = await api(`/api/admin/ledger${qs ? `?${qs}` : ''}`, { signal: ctx.signal });
      if (ctx.signal.aborted) return;
      view.data = data;
      applyData();
      syncReset();
      if (focusId) {
        const node = document.getElementById(focusId);
        if (node) node.focus();
      }
    } catch (e) {
      if (e && (e.name === 'AbortError' || ctx.signal.aborted)) return;
      if (e instanceof ApiError && e.status === 401) { handleAuth(e); return; }
      if (e instanceof ApiError && e.status === 403) {
        session.user = null;
        await loadSession();
        if (ctx.signal.aborted) return;
        if (session.user && session.user.role !== 'admin') { ctx.setUser(session.user); forbiddenPanel(root, ctx); return; }
      }
      tableEl.setAttribute('aria-busy', 'false');
      if (!view.data) {
        mount(tableEl, errorState((e && e.message) || 'We couldn’t load the ledger right now.', () => load()));
        mount(flagsEl, el('p', { class: 'small muted' }, 'Review queue unavailable while the ledger cannot be loaded.'));
        mount(auditEl, el('li', { class: 'audit-item' }, el('span', { class: 'muted small' }, 'Audit log unavailable.')));
        mount(rateEl, el('p', { class: 'small muted' }, 'Rate limit data unavailable.'));
        mount(matchesEl, el('li', { class: 'small muted' }, 'Sponsor matches unavailable.'));
        mount(tilesEl, el('p', { class: 'small muted' }, 'Summary unavailable.'));
      } else {
        toast((e && e.message) || 'We couldn’t refresh the ledger.', 'error');
        applyData();
        if (focusId) { const node = document.getElementById(focusId); if (node) node.focus(); }
      }
    }
  }

  await load();
}
