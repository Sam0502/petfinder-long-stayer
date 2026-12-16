import { api, ApiError } from '../api.js';
import { session, loadSession, signOut } from '../session.js';
import { BANDS, BAND_ORDER, AVAILABILITY, CADENCE_LABEL } from '../constants.js';
import {
  el, mount, loadingBlock, errorState, bandPill, photoBox, reasonChip, availabilityTag, fmtRM,
  fmtDateTime, toast, field, setFieldError,
} from '../dom.js';
import { ageText, statusPill, exampleBadge } from '../components.js';

const SPECIES = { dog: 'Dog', cat: 'Cat' };

function pledgeRow(p) {
  return el('li', { class: 'pledge-row' },
    el('div', { class: 'pledge-row__main' },
      el('span', { class: 'pledge-row__ref' }, p.reference),
      el('strong', null, fmtRM(p.amount_cents)),
      el('span', { class: 'small muted' }, CADENCE_LABEL[p.cadence] || p.cadence),
      statusPill(p.status, p.status_label),
      p.brand_match ? el('span', { class: 'tag tag--brand' }, `${p.brand_match} (mock)`) : null,
      exampleBadge(p.is_example)),
    el('span', { class: 'small muted' },
      p.donor_message ? `“${p.donor_message}” — ${p.donor_name}` : p.donor_name));
}

function updateItem(u) {
  return el('li', { class: 'update-item' },
    el('div', { class: 'update-item__meta' },
      el('time', { datetime: u.created_at }, fmtDateTime(u.created_at)),
      exampleBadge(u.is_example)),
    el('p', { class: 'update-item__note' }, u.note));
}

export async function renderRescuer(root, ctx) {
  if (!session.user) await loadSession();
  if (ctx.signal.aborted) return;
  if (!session.user) {
    ctx.navigate('/rescuer/login?next=/rescuer', { replace: true });
    return;
  }
  if (session.user.role !== 'rescuer') {
    ctx.navigate('/admin', { replace: true });
    return;
  }

  mount(root, el('div', { class: 'container' }, loadingBlock('Loading your triage queue…')));

  let data;
  try {
    data = await api('/api/rescuer/queue', { signal: ctx.signal });
  } catch (e) {
    if (e && (e.name === 'AbortError' || ctx.signal.aborted)) return;
    if (e instanceof ApiError && e.status === 401) {
      session.user = null;
      ctx.setUser(null);
      ctx.navigate('/rescuer/login?next=/rescuer', { replace: true });
      return;
    }
    mount(root, el('div', { class: 'container' },
      el('h1', { class: 'sr-only' }, 'Triage queue'),
      errorState((e && e.message) || 'We couldn’t load your triage queue right now.',
        () => { renderRescuer(root, ctx); })));
    return;
  }
  if (ctx.signal.aborted) return;

  const filterState = { band: 'all', availability: 'all', q: '' };
  const expanded = new Set();

  /* ------------------------------------------------------------------ shell */
  const signOutBtn = el('button', { type: 'button', class: 'btn btn--secondary btn--small', id: 'rescuer-signout' }, 'Sign out');
  signOutBtn.addEventListener('click', async () => {
    signOutBtn.disabled = true;
    await signOut();
    ctx.setUser(null);
    toast('Signed out.');
    ctx.navigate('/', { replace: true });
  });

  const tilesEl = el('div', { class: 'tiles', role: 'list', 'aria-label': 'Triage summary' });
  const listEl = el('div', { class: 'triage-list', id: 'triage-list' });
  const countEl = el('p', { class: 'small muted', id: 'triage-count', role: 'status', 'aria-live': 'polite' });

  const bandSel = el('select', { id: 'triage-band' },
    el('option', { value: 'all' }, 'All bands'),
    ...BAND_ORDER.map((k) => el('option', { value: k }, `${BANDS[k].name} — ${BANDS[k].range.toLowerCase()}`)));
  const availSel = el('select', { id: 'triage-avail' },
    el('option', { value: 'all' }, 'Any availability'),
    el('option', { value: 'available' }, 'Available'),
    el('option', { value: 'reserved' }, 'Reserved (paused)'),
    el('option', { value: 'medical_hold' }, 'Medical hold (paused)'));
  const searchInput = el('input', {
    type: 'search', id: 'triage-search', placeholder: 'Name, breed, state or pet ID', autocomplete: 'off', maxlength: '80',
  });
  const resetBtn = el('button', { type: 'button', class: 'link-button', id: 'triage-reset', hidden: true }, 'Reset filters');

  bandSel.addEventListener('change', () => { filterState.band = bandSel.value; renderList(); syncReset(); });
  availSel.addEventListener('change', () => { filterState.availability = availSel.value; renderList(); syncReset(); });
  searchInput.addEventListener('input', () => { filterState.q = searchInput.value; renderList(); syncReset(); });
  resetBtn.addEventListener('click', () => {
    filterState.band = 'all'; filterState.availability = 'all'; filterState.q = '';
    bandSel.value = 'all'; availSel.value = 'all'; searchInput.value = '';
    renderList(); syncReset(); searchInput.focus();
  });

  function syncReset() {
    const active = filterState.band !== 'all' || filterState.availability !== 'all' || filterState.q.trim() !== '';
    resetBtn.hidden = !active;
  }

  const toolbar = el('form', {
    class: 'card toolbar', id: 'triage-toolbar', role: 'search', 'aria-label': 'Filter your triage queue', novalidate: true,
  },
    field({ id: 'triage-band', label: 'Risk band', control: bandSel }),
    field({ id: 'triage-avail', label: 'Availability', control: availSel }),
    field({ id: 'triage-search', label: 'Search your listings', control: searchInput }),
    resetBtn);
  toolbar.addEventListener('submit', (ev) => { ev.preventDefault(); renderList(); });

  const user = data.rescuer || session.user;
  const head = el('header', { class: 'dash-head' },
    el('div', null,
      el('p', { class: 'eyebrow' }, 'Rescuer triage queue'),
      el('h1', null, `${user.display_name}’s queue`),
      el('p', { class: 'dash-head__meta' },
        el('span', null, `${user.org_type || 'Rescuer'}${user.state_name ? ` · ${user.state_name}` : ''}`),
        el('span', { class: 'dot', 'aria-hidden': 'true' }, '·'),
        el('span', null, user.email),
        el('span', { class: 'tag tag--sim' }, 'Demo account'))),
    el('div', { class: 'dash-head__actions' },
      el('a', { class: 'btn btn--secondary btn--small', href: '/' }, 'View public feed'),
      signOutBtn));

  const page = el('div', { class: 'container' },
    head,
    el('div', { class: 'notice notice--sim', role: 'note' },
      el('p', null, el('strong', null, 'Simulated payouts. '),
        'Reserved and medical-hold pets are paused and hidden from the donor feed. Posting an update on a pet marks every allocated pledge on it as released (simulated payout) — the donor receipt updates too.')),
    tilesEl,
    toolbar,
    countEl,
    listEl);

  mount(root, page);

  function renderTiles() {
    const s = data.summary || {};
    const tile = (value, label, accent = false) => el('div', { class: `tile${accent ? ' tile--accent' : ''}`, role: 'listitem' },
      el('span', { class: 'tile__value' }, value),
      el('span', { class: 'tile__label' }, label));
    const nAlloc = Number(s.allocated_count) || 0;
    const nRel = Number(s.released_count) || 0;
    mount(tilesEl,
      tile(String(s.pets ?? 0), 'Listings in your queue'),
      tile(String(s.critical ?? 0), 'In the critical band (riskiest 10%)', true),
      tile(fmtRM(s.allocated_cents || 0), `${nAlloc} allocated pledge${nAlloc === 1 ? '' : 's'} waiting on an update`),
      tile(fmtRM(s.released_cents || 0), `${nRel} pledge${nRel === 1 ? '' : 's'} released via updates (simulated)`),
      tile(String(s.updates ?? 0), 'Updates posted on your pets'));
  }

  function matches(pet) {
    if (filterState.band !== 'all' && pet.band !== filterState.band) return false;
    if (filterState.availability !== 'all' && pet.availability !== filterState.availability) return false;
    const q = filterState.q.trim().toLowerCase();
    if (q) {
      const hay = [pet.display_name, pet.name, pet.breed, pet.state_name, pet.id, pet.species].filter(Boolean).join(' ').toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  }

  function renderList() {
    const pets = data.pets || [];
    const visible = pets.filter(matches);
    countEl.textContent = pets.length
      ? `Showing ${visible.length} of ${pets.length} listing${pets.length === 1 ? '' : 's'} · highest modelled risk first`
      : 'No listings are assigned to this demo account.';
    if (!visible.length) {
      mount(listEl, el('div', { class: 'state-panel state-panel--empty' },
        el('h3', { class: 'state-panel__title' }, pets.length ? 'No listings match these filters' : 'Nothing in your queue'),
        el('p', null, pets.length
          ? 'Try a different band, availability or search term.'
          : 'This demo account has no listings in the snapshot.'),
        pets.length ? el('button', { type: 'button', class: 'btn btn--secondary', onclick: () => resetBtn.click() }, 'Reset filters') : null));
      return;
    }
    mount(listEl, visible.map((pet) => triageCard(pet)));
  }

  function triageCard(pet) {
    const name = pet.display_name || pet.name || (pet.species === 'cat' ? 'Unnamed cat' : 'Unnamed dog');
    const detailsId = `triage-details-${pet.id}`;
    const isOpen = expanded.has(pet.id);
    const pledgeCount = (pet.pledges || []).length;

    const meta = el('p', { class: 'triage-card__meta' },
      el('span', null, SPECIES[pet.species] || pet.species),
      pet.breed ? el('span', { class: 'dot', 'aria-hidden': 'true' }, '·') : null,
      pet.breed ? el('span', null, pet.breed) : null,
      el('span', { class: 'dot', 'aria-hidden': 'true' }, '·'),
      el('span', null, ageText(pet.age_months)),
      pet.state_name ? el('span', { class: 'dot', 'aria-hidden': 'true' }, '·') : null,
      pet.state_name ? el('span', null, pet.state_name) : null,
      pet.rank_test ? el('span', { class: 'dot', 'aria-hidden': 'true' }, '·') : null,
      pet.rank_test ? el('span', null, `#${pet.rank_test} of ${Number(pet.rank_total || 3972).toLocaleString('en-US')} scored`) : null);

    const chips = (pet.top_reasons || []).length
      ? el('div', { class: 'triage-card__chips' }, (pet.top_reasons || []).map((r) => reasonChip(r, { compact: true })))
      : null;

    const statusSelect = el('select', { id: `status-${pet.id}`, name: 'status' },
      el('option', { value: 'available' }, 'Available'),
      el('option', { value: 'reserved' }, 'Reserved (pause)'),
      el('option', { value: 'medical_hold' }, 'Medical hold (pause)'));
    statusSelect.value = pet.availability;
    const statusLabel = el('label', { class: 'field__label', for: `status-${pet.id}` }, 'Availability');
    const statusSave = el('button', { type: 'submit', class: 'btn btn--secondary btn--small' }, 'Save status');
    const statusForm = el('form', { class: 'triage-card__controls', novalidate: true },
      el('div', { class: 'field' }, statusLabel, statusSelect), statusSave);
    statusForm.addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const next = statusSelect.value;
      if (next === pet.availability) {
        toast(`Availability is already set to ${AVAILABILITY[next]}.`);
        return;
      }
      statusSave.disabled = true;
      statusSave.textContent = 'Saving…';
      try {
        const res = await api(`/api/rescuer/pets/${encodeURIComponent(pet.id)}/status`, {
          method: 'POST', body: { status: next }, signal: ctx.signal,
        });
        toast(res.message || 'Status saved.');
        await refreshQueue({ focusId: `status-${pet.id}` });
      } catch (e) {
        if (e && e.name === 'AbortError') return;
        statusSave.disabled = false;
        statusSave.textContent = 'Save status';
        handleAuthOrError(e);
      }
    });

    const toggleBtn = el('button', {
      type: 'button', class: 'btn btn--ghost btn--small', 'aria-expanded': isOpen ? 'true' : 'false',
      'aria-controls': detailsId, id: `toggle-${pet.id}`,
    }, isOpen ? 'Hide details' : `Details, pledges & update${pledgeCount ? ` (${pledgeCount})` : ''}`);
    toggleBtn.addEventListener('click', () => {
      if (expanded.has(pet.id)) expanded.delete(pet.id); else expanded.add(pet.id);
      const nowOpen = expanded.has(pet.id);
      toggleBtn.setAttribute('aria-expanded', nowOpen ? 'true' : 'false');
      toggleBtn.textContent = nowOpen ? 'Hide details' : `Details, pledges & update${pledgeCount ? ` (${pledgeCount})` : ''}`;
      details.hidden = !nowOpen;
    });

    const money = el('p', { class: 'triage-card__money' },
      el('strong', null, fmtRM(pet.allocated_cents || 0)),
      ` allocated · ${(pet.pledges || []).filter((p) => p.status === 'allocated').length} waiting`,
      el('br'),
      el('strong', null, fmtRM(pet.released_cents || 0)),
      ' released via updates (simulated)');

    /* details */
    const pledges = pet.pledges || [];
    const pledgeBlock = el('div', null,
      el('h4', null, `Pledges on this pet (${pledges.length})`),
      pledges.length
        ? el('ul', { class: 'pledge-list' }, pledges.map(pledgeRow))
        : el('p', { class: 'small muted' }, 'No pledges yet. When a donor sponsors this pet, the allocated amount appears here.'));
    const updates = pet.updates || [];
    const updateBlock = el('div', null,
      el('h4', null, `Updates (${updates.length})`),
      updates.length
        ? el('ul', { class: 'update-list' }, updates.map(updateItem))
        : el('p', { class: 'small muted' }, 'No updates yet. The first update releases any allocated pledges (simulated payout).'));

    const noteInput = el('textarea', {
      id: `update-${pet.id}`, name: 'note', rows: '3', maxlength: '500',
      'aria-describedby': `update-${pet.id}-hint update-${pet.id}-error`,
    });
    const updateBtn = el('button', { type: 'submit', class: 'btn btn--primary btn--small' }, 'Post update');
    const updateHint = el('p', { class: 'field__hint', id: `update-${pet.id}-hint` },
      'At least 5 characters, up to 500. Shown on the pet page and receipt. Posting releases allocated pledges on this pet (simulated payout).');
    const updateForm = el('form', { class: 'update-form', novalidate: true },
      el('div', { class: 'field' },
        el('label', { class: 'field__label', for: `update-${pet.id}` }, 'Post an update'),
        updateHint,
        el('p', { class: 'field__error', id: `update-${pet.id}-error`, hidden: true }),
        noteInput),
      el('div', { class: 'inline-actions' }, updateBtn,
        el('span', { class: 'small muted' }, 'Photo upload is not part of this demo; a written note is enough.')));
    updateForm.addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const note = noteInput.value.trim();
      let problem = '';
      if (note.length < 5) problem = 'Write an update of at least 5 characters.';
      else if (note.length > 500) problem = 'Keep the update under 500 characters.';
      setFieldError(noteInput, problem);
      if (problem) { noteInput.focus(); return; }
      updateBtn.disabled = true;
      updateBtn.textContent = 'Posting…';
      try {
        const res = await api(`/api/rescuer/pets/${encodeURIComponent(pet.id)}/updates`, {
          method: 'POST', body: { note }, signal: ctx.signal,
        });
        toast(res.message || 'Update posted.');
        expanded.add(pet.id);
        await refreshQueue({ focusId: `update-${pet.id}` });
      } catch (e) {
        if (e && e.name === 'AbortError') return;
        updateBtn.disabled = false;
        updateBtn.textContent = 'Post update';
        if (e instanceof ApiError && e.fields && e.fields.note) {
          setFieldError(noteInput, e.fields.note);
          noteInput.focus();
        } else {
          handleAuthOrError(e);
        }
      }
    });

    const details = el('div', { class: 'triage-details', id: detailsId, hidden: !isOpen },
      el('div', { class: 'form-grid form-grid--two' }, pledgeBlock, updateBlock),
      updateForm);

    return el('article', { class: 'card triage-card', 'data-pet-id': pet.id },
      el('div', { class: 'triage-card__main' },
        el('div', { class: 'triage-card__thumb' }, photoBox(pet, { kind: 'thumb' })),
        el('div', null,
          el('h3', { class: 'triage-card__title' }, el('a', { href: `/pet/${encodeURIComponent(pet.id)}` }, name)),
          meta,
          el('div', { class: 'triage-card__pills' },
            bandPill(pet.band, pet.risk_pct),
            availabilityTag(pet.availability),
            pet.band_info && pet.band_info.oof_rate_pct !== undefined
              ? el('span', { class: 'tag tag--example' }, `${pet.band_info.oof_rate_pct}% long-stay in this band`)
              : null),
          chips),
        el('div', { class: 'triage-card__side' }, money, statusForm, toggleBtn)),
      details);
  }

  function handleAuthOrError(e) {
    if (e instanceof ApiError && e.status === 401) {
      session.user = null;
      ctx.setUser(null);
      ctx.navigate('/rescuer/login?next=/rescuer', { replace: true });
      return;
    }
    toast((e && e.message) || 'Something went wrong. Please try again.', 'error');
    if (e instanceof ApiError && e.status === 409) refreshQueue({});
  }

  async function refreshQueue({ focusId = null } = {}) {
    try {
      const fresh = await api('/api/rescuer/queue', { signal: ctx.signal });
      if (ctx.signal.aborted) return;
      data = fresh;
      renderTiles();
      renderList();
      if (focusId) {
        const node = document.getElementById(focusId);
        if (node) node.focus();
      }
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      if (e instanceof ApiError && e.status === 401) {
        handleAuthOrError(e);
        return;
      }
      toast((e && e.message) || 'We couldn’t refresh your queue.', 'error');
      renderList();
    }
  }

  renderTiles();
  renderList();
  syncReset();
}
