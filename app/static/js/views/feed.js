import { api } from '../api.js';
import { loadMeta } from '../session.js';
import { BANDS, BAND_ORDER } from '../constants.js';
import {
  el, fmtPct, mount, skeletonCards, loadingBlock, emptyState, errorState, progressBar,
} from '../dom.js';
import { petCard } from '../components.js';

const PAGE_SIZE = 12;
const VALID_SPECIES = new Set(['dog', 'cat']);
const VALID_PHOTO = new Set(['1', '0']);

function readFilters() {
  const p = new URLSearchParams(window.location.search);
  const species = (p.get('species') || '').toLowerCase();
  const band = (p.get('band') || '').toLowerCase();
  const state = (p.get('state') || '').trim();
  const photo = p.get('photo') || '';
  const q = (p.get('q') || '').slice(0, 80);
  return {
    species: VALID_SPECIES.has(species) ? species : '',
    band: BAND_ORDER.includes(band) ? band : '',
    state: /^\d{1,5}$/.test(state) ? state : '',
    photo: VALID_PHOTO.has(photo) ? photo : '',
    q,
  };
}

function filterQuery(filters, page) {
  const p = new URLSearchParams();
  if (filters.species) p.set('species', filters.species);
  if (filters.band) p.set('band', filters.band);
  if (filters.state) p.set('state', filters.state);
  if (filters.photo) p.set('has_photo', filters.photo === '1' ? 'true' : 'false');
  if (filters.q.trim()) p.set('q', filters.q.trim());
  p.set('sort', 'risk');
  p.set('page', String(page));
  p.set('limit', String(PAGE_SIZE));
  return p.toString();
}

function syncUrl(filters) {
  const p = new URLSearchParams();
  if (filters.species) p.set('species', filters.species);
  if (filters.band) p.set('band', filters.band);
  if (filters.state) p.set('state', filters.state);
  if (filters.photo) p.set('photo', filters.photo);
  if (filters.q.trim()) p.set('q', filters.q.trim());
  const query = p.toString();
  const url = query ? `/?${query}` : '/';
  window.history.replaceState(window.history.state, '', url);
}

function heroSection(meta) {
  const m = meta.metrics || {};
  const v = m.validation || {};
  const deciles = m.calibration_deciles || [];
  const bottom = deciles.length ? deciles[0].actual_pct : null;
  const top = deciles.length ? deciles[deciles.length - 1].actual_pct : null;
  const bands = (meta.bands && meta.bands.bands) || {};

  const ladderRows = BAND_ORDER.map((key) => {
    const b = bands[key] || {};
    const info = BANDS[key];
    const rate = Number(b.oof_rate_pct) || 0;
    const fill = el('span', { class: 'ladder__bar-fill' });
    fill.style.width = `${Math.max(2, Math.min(100, rate))}%`;
    return el('li', { class: `ladder__row ladder__row--${key}` },
      el('div', { class: 'ladder__head' },
        el('span', { class: `pill pill--${key}` }, el('span', { class: 'pill__dot', 'aria-hidden': 'true' }),
          info ? info.name : key),
        el('span', { class: 'ladder__range' }, `${b.range || ''}${b.share_pct ? ` · ${b.share_pct}% of listings` : ''}`)),
      el('span', { class: 'ladder__rate' }, fmtPct(rate, 1)),
      el('div', { class: 'ladder__bar', 'aria-hidden': 'true' }, fill));
  });

  const ladder = el('aside', { class: 'ladder', 'aria-labelledby': 'ladder-title' },
    el('p', { class: 'eyebrow' }, 'Out-of-fold history'),
    el('h2', { class: 'ladder__title', id: 'ladder-title' }, 'What the risk bands mean'),
    el('p', { class: 'ladder__sub' }, 'Share of historical listings in each band that waited 100+ days'),
    el('ul', { class: 'ladder__list' }, ladderRows),
    el('p', { class: 'ladder__note' },
      'Bands are score cutoffs from out-of-fold predictions on the 14,993 training listings, grouped by rescuer. ' +
      'They describe the past, not a promise about any pet.'));

  const hero = el('section', { class: 'hero', 'aria-labelledby': 'hero-title' },
    el('div', { class: 'container' },
      el('div', { class: 'hero__grid' },
        el('div', null,
          el('p', { class: 'eyebrow' }, 'PetFinder.my · AI Fur Good hackathon demo'),
          el('h1', { class: 'hero__title', id: 'hero-title' }, 'Some pets wait ', el('em', null, 'longer'), ' than they should.'),
          el('p', { class: 'lead hero__lead' },
            'Sponsor a Long-Stayer ranks this demo catalog by how likely each pet is to still be waiting after 100 days — ' +
            'using listing facts, rescuer snapshot context, description text and photos — and shows you why. Put a simulated RM 10–500 ' +
            'behind the long-stayers at the top.'),
          el('div', { class: 'hero__actions' },
            el('a', { class: 'btn btn--primary btn--large', href: '#feed' }, 'Browse the ranked feed',
              el('span', { class: 'btn__arrow', 'aria-hidden': 'true' }, '↓')),
            el('a', { class: 'btn btn--secondary', href: '/about' }, 'How the ranking works')),
          el('p', { class: 'hero__fineprint' },
            'A ranking and triage aid — not a verdict on any pet or rescuer, and not a guarantee of adoption. ' +
            'Payments, payouts and brand matches in this demo are simulated.')),
        ladder),
      el('div', { class: 'stats', role: 'list', 'aria-label': 'Model and program at a glance' },
        stat(m.data && m.data.base_rate_pct !== undefined ? fmtPct(m.data.base_rate_pct, 1) : '28%',
          'of historical listings in training waited 100+ days (base rate)', 'base rate'),
        stat(top !== null ? `${fmtPct(top, 1)} vs ${fmtPct(bottom, 1)}` : '—',
          'observed long-stay rate, top vs bottom risk decile', 'top vs bottom decile'),
        stat(v.grouped_auc !== undefined ? Number(v.grouped_auc).toFixed(4) : '—',
          'rescuer-grouped AUC (5-fold × 3 seeds)', v.grouped_auc_sd !== undefined ? `± ${Number(v.grouped_auc_sd).toFixed(4)}` : ''),
        stat('RM 500', 'monthly community cap per pet — no pet can be over-funded', 'per pet, per month'))));
  return hero;
}

function stat(value, label, sub) {
  const valueEl = el('span', { class: 'stat__value' }, value);
  if (sub) valueEl.append(el('small', null, ` ${sub}`));
  return el('div', { class: 'stat', role: 'listitem' },
    valueEl,
    el('span', { class: 'stat__label' }, label));
}

function fieldWrap(labelText, control, cls = '') {
  const field = el('div', { class: `filters__field${cls ? ' ' + cls : ''}` });
  const label = el('label', { for: control.id }, labelText);
  field.append(label, control);
  return field;
}

function option(value, labelText) {
  return el('option', { value }, labelText);
}

export async function renderFeed(root, ctx) {
  const signal = ctx.signal;
  const filters = readFilters();
  let items = [];
  let total = 0;
  let page = 1;
  let hasMore = false;
  let loading = false;
  let meta = null;
  let reqSeq = 0;
  let searchTimer = null;
  let grid, countEl, moreEl, resetBtn, formEl;

  mount(root, el('div', { class: 'container' },
    loadingBlock('Ranking the long-stayers…'),
    skeletonCards(6)));

  async function initialLoad() {
    const query = filterQuery(filters, 1);
    try {
      const [metaRes, first] = await Promise.all([
        loadMeta(),
        api(`/api/pets?${query}`, { signal }),
      ]);
      meta = metaRes;
      items = first.items;
      total = first.total;
      page = 1;
      hasMore = Boolean(first.has_more);
      buildPage();
    } catch (e) {
      if (e && (e.name === 'AbortError' || signal.aborted)) return;
      mount(root, el('div', { class: 'container section' },
        el('h1', { class: 'sr-only' }, 'Sponsor feed'),
        errorState(e && e.message ? e.message : 'We couldn’t load the sponsor feed.',
          () => { renderFeed(root, ctx); })));
    }
  }

  function buildPage() {
    const toolbar = el('form', {
      class: 'card filters', id: 'feed-filters', role: 'search', 'aria-label': 'Filter the sponsor feed', novalidate: true,
    });
    const search = el('input', {
      type: 'search', id: 'f-q', name: 'q', value: filters.q, maxlength: '80', placeholder: 'Name, breed, rescuer, state…',
      autocomplete: 'off', 'aria-label': null,
    });
    search.value = filters.q;
    const speciesSel = el('select', { id: 'f-species', name: 'species' },
      option('', 'All species'), option('dog', 'Dogs'), option('cat', 'Cats'));
    speciesSel.value = filters.species;
    const bandSel = el('select', { id: 'f-band', name: 'band' },
      option('', 'All bands'), ...BAND_ORDER.map((k) => option(k, `${BANDS[k].name} — ${BANDS[k].range.toLowerCase()}`)));
    bandSel.value = filters.band;
    const stateSel = el('select', { id: 'f-state', name: 'state' }, option('', 'All states'));
    for (const s of meta.states || []) stateSel.append(option(String(s.code), s.name));
    stateSel.value = filters.state;
    const photoSel = el('select', { id: 'f-photo', name: 'photo' },
      option('', 'Any photo'), option('1', 'With a photo'), option('0', 'No photo yet'));
    photoSel.value = filters.photo;

    const gridWrap = el('div', { class: 'filters__grid' },
      fieldWrap('Search', search, 'filters__field--search'),
      fieldWrap('Species', speciesSel),
      fieldWrap('Risk band', bandSel),
      fieldWrap('State', stateSel),
      fieldWrap('Photo', photoSel));
    countEl = el('p', { class: 'filters__count', id: 'feed-count', role: 'status', 'aria-live': 'polite' }, 'Loading pets…');
    resetBtn = el('button', { type: 'button', class: 'link-button filters__reset', id: 'feed-reset' }, 'Reset filters');
    resetBtn.hidden = !hasActiveFilters();
    toolbar.append(gridWrap, el('div', { class: 'filters__foot' }, countEl, resetBtn));
    formEl = toolbar;

    grid = el('div', { class: 'pet-grid', id: 'feed-grid' });
    moreEl = el('div', { class: 'feed-more', id: 'feed-more' });

    const hero = heroSection(meta);
    const feed = el('section', { class: 'feed container', id: 'feed', 'aria-labelledby': 'feed-title' },
      el('div', { class: 'section__head' },
        el('div', null,
          el('p', { class: 'eyebrow' }, 'Sponsor feed'),
          el('h2', { id: 'feed-title' }, 'Ranked by risk of a long stay'),
          el('p', { class: 'section__sub' },
            'Highest modelled risk first. Filter by species, band, state or photo, or search a name, breed, rescuer or state. ',
            'Every score carries its reasons — a ranking signal, not a verdict.'))),
      toolbar, grid, moreEl);

    mount(root, hero, feed);
    renderGrid(false);

    search.addEventListener('input', () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => applyFilterChange({ q: search.value }), 280);
    });
    for (const [sel, key] of [[speciesSel, 'species'], [bandSel, 'band'], [stateSel, 'state'], [photoSel, 'photo']]) {
      sel.addEventListener('change', () => applyFilterChange({ [key]: sel.value }));
    }
    toolbar.addEventListener('submit', (ev) => {
      ev.preventDefault();
      clearTimeout(searchTimer);
      applyFilterChange({ q: search.value });
    });
    resetBtn.addEventListener('click', resetFilters);
  }

  function hasActiveFilters() {
    return Boolean(filters.species || filters.band || filters.state || filters.photo || filters.q.trim());
  }

  function updateControls() {
    if (!formEl) return;
    const map = { 'f-species': filters.species, 'f-band': filters.band, 'f-state': filters.state, 'f-photo': filters.photo };
    for (const [id, val] of Object.entries(map)) {
      const node = document.getElementById(id);
      if (node && node.value !== val) node.value = val;
    }
    const qNode = document.getElementById('f-q');
    if (qNode && qNode.value !== filters.q) qNode.value = filters.q;
    if (resetBtn) resetBtn.hidden = !hasActiveFilters();
  }

  function applyFilterChange(patch) {
    Object.assign(filters, patch);
    if (patch.q !== undefined) filters.q = String(patch.q || '').slice(0, 80);
    syncUrl(filters);
    if (resetBtn) resetBtn.hidden = !hasActiveFilters();
    loadFirstPage();
    if (patch.band !== undefined || patch.species !== undefined || patch.state !== undefined || patch.photo !== undefined) {
      // keep the select the user just changed focused; no extra focus moves
    }
  }

  function resetFilters({ focus = false } = {}) {
    filters.species = '';
    filters.band = '';
    filters.state = '';
    filters.photo = '';
    filters.q = '';
    clearTimeout(searchTimer);
    updateControls();
    syncUrl(filters);
    loadFirstPage();
    if (focus) {
      const target = document.getElementById('f-species');
      if (target) target.focus();
    }
  }

  async function loadFirstPage() {
    const seq = ++reqSeq;
    loading = true;
    if (grid) mount(grid, skeletonCards(6));
    if (countEl) countEl.textContent = 'Loading pets…';
    mount(moreEl);
    try {
      const data = await api(`/api/pets?${filterQuery(filters, 1)}`, { signal });
      if (seq !== reqSeq || signal.aborted) return;
      items = data.items;
      total = data.total;
      page = 1;
      hasMore = Boolean(data.has_more);
      loading = false;
      renderGrid(false);
    } catch (e) {
      if (e && (e.name === 'AbortError' || signal.aborted)) return;
      if (seq !== reqSeq) return;
      loading = false;
      mount(grid, errorState(e && e.message ? e.message : 'We couldn’t load these pets.', () => loadFirstPage()));
      if (countEl) countEl.textContent = 'Couldn’t load pets.';
      mount(moreEl);
    }
  }

  async function loadMore() {
    if (loading || !hasMore) return;
    loading = true;
    renderMore(true);
    try {
      const data = await api(`/api/pets?${filterQuery(filters, page + 1)}`, { signal });
      if (signal.aborted) return;
      items = items.concat(data.items);
      total = data.total;
      page += 1;
      hasMore = Boolean(data.has_more);
      loading = false;
      renderGrid(true);
    } catch (e) {
      if (e && (e.name === 'AbortError' || signal.aborted)) return;
      loading = false;
      renderMore(false);
      if (countEl) countEl.textContent = `Showing ${items.length} of ${total} pets — could not load more.`;
    }
  }

  function renderGrid(append) {
    if (!grid) return;
    if (!items.length) {
      mount(grid, emptyState({
        title: 'No long-stayers match these filters',
        text: 'Try a different band, state, species or search term — or reset to see the full ranked feed.',
        action: el('button', { type: 'button', class: 'btn btn--secondary', onclick: () => resetFilters({ focus: true }) },
          'Reset filters'),
      }));
    } else if (append) {
      const start = grid.querySelectorAll('.pet-card').length;
      for (const pet of items.slice(start)) grid.append(petCard(pet));
    } else {
      mount(grid, items.map(petCard));
    }
    if (countEl) {
      const noun = total === 1 ? 'pet' : 'pets';
      countEl.textContent = total === 0
        ? 'No pets match these filters.'
        : `Showing ${items.length} of ${total} ${noun} · highest modelled risk first`;
    }
    renderMore(false);
  }

  function renderMore(busy) {
    if (!moreEl) return;
    if (!items.length) { mount(moreEl); return; }
    const children = [];
    if (hasMore) {
      const remaining = Math.max(0, total - items.length);
      const btn = el('button', {
        type: 'button', class: 'btn btn--secondary', id: 'feed-load-more', 'aria-disabled': busy ? 'true' : null,
        onclick: () => { if (!busy) loadMore(); },
      }, busy ? 'Loading more…' : 'Load more long-stayers');
      if (busy) btn.disabled = true;
      children.push(btn,
        el('p', { class: 'feed-more__count' }, `${remaining} more ${remaining === 1 ? 'pet' : 'pets'} in this view`));
    } else {
      children.push(el('p', { class: 'feed-more__count' },
        `You’ve reached the end — all ${total} matching ${total === 1 ? 'pet is' : 'pets are'} shown.`));
    }
    mount(moreEl, children);
  }

  ctx.onCleanup(() => {
    clearTimeout(searchTimer);
  });

  await initialLoad();
}
