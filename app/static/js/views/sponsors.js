import { api, ApiError } from '../api.js';
import { loadMeta } from '../session.js';
import {
  el, mount, loadingBlock, errorState, fmtRM, fmtDateTime, progressBar, toast, field, setFieldError, exampleTag,
} from '../dom.js';

const AMOUNT_STEPS = [1000, 2500, 5000, 10000, 20000, 40000];

function amountOptions(remaining, maxAmount) {
  const cap = Math.min(remaining, maxAmount);
  return AMOUNT_STEPS.filter((c) => c <= cap);
}

export async function renderSponsors(root, ctx) {
  const signal = ctx.signal;
  mount(root, el('div', { class: 'container' }, loadingBlock('Loading mock sponsor pools…')));

  let data;
  let meta;
  try {
    [data, meta] = await Promise.all([api('/api/sponsors', { signal }), loadMeta()]);
  } catch (e) {
    if (e && (e.name === 'AbortError' || signal.aborted)) return;
    mount(root, el('div', { class: 'container' },
      el('h1', { class: 'sr-only' }, 'Mock sponsors'),
      errorState((e && e.message) || 'We couldn’t load the mock sponsor pools right now.',
        () => { renderSponsors(root, ctx); })));
    return;
  }
  if (signal.aborted) return;

  const view = {
    data,
    meta,
    result: null,
    errors: {},
    busyBrand: null,
  };

  const resultEl = el('div', { id: 'match-result', 'aria-live': 'polite' });
  const gridEl = el('div', { class: 'brand-grid' });
  const matchesEl = el('div', { id: 'recent-matches' });

  const page = el('div', { class: 'container' },
    el('header', { class: 'page-head' },
      el('p', { class: 'eyebrow' }, 'Mock corporate sponsors'),
      el('h1', null, 'Brand matching pools'),
      el('p', { class: 'lead' },
        'In production, local businesses could pledge a monthly match pool and have it credited automatically to the ' +
        'highest-risk pets with room under the cap. In this demo the brands are invented and every match is simulated.')),
    el('div', { class: 'notice notice--sim', role: 'note' },
      el('p', null, el('strong', null, 'Simulated money, invented brands. '),
        'No real logos, sponsors or payments are involved. A simulated match credits the highest-risk available pet that still has ' +
        'room under the RM 500 monthly community cap, and records a normal allocated pledge (SM- reference) in the same ledger ' +
        'as donor pledges — so rescuers and the admin see it alongside the rest.')),
    resultEl,
    gridEl,
    el('section', { class: 'card panel match-result', 'aria-labelledby': 'recent-matches-title' },
      el('div', { class: 'panel__head' },
        el('div', null,
          el('h2', { id: 'recent-matches-title' }, 'Recent simulated matches'),
          el('p', { class: 'panel__sub' }, 'Newest first. Example rows were seeded on first boot; the rest were triggered on this page.'))),
      matchesEl));

  mount(root, page);

  function brandById(id) {
    return (view.data.brands || []).find((b) => b.id === id) || null;
  }

  function renderResult() {
    if (view.result) {
      const r = view.result;
      const m = r.match;
      const box = el('div', { class: 'notice notice--ok', role: 'status' },
        el('div', null,
          el('p', null, el('strong', null, 'Simulated match recorded. '), r.message),
          el('p', { class: 'small' },
            `Reference ${m.reference} · `,
            el('a', { href: m.receipt_url || `/receipt/${encodeURIComponent(m.reference)}` }, 'Open the simulated receipt'),
            ' · ',
            el('a', { href: `/pet/${encodeURIComponent(m.pet_id)}` }, `View ${m.pet_display_name}`),
            ' · Pool left: ',
            el('strong', null, fmtRM(r.pool.remaining_cents)))));
      mount(resultEl, box);
    } else {
      mount(resultEl);
    }
  }

  function renderBrands() {
    const brands = view.data.brands || [];
    mount(gridEl, brands.map(brandCard));
  }

  function brandCard(brand) {
    const remaining = Number(brand.remaining_cents) || 0;
    const used = Number(brand.used_cents) || 0;
    const cap = Number(brand.pool_cap_cents) || 0;
    const maxAmount = Number(view.meta.max_amount_cents) || 50000;
    const minAmount = Number(view.meta.min_amount_cents) || 1000;
    const options = amountOptions(remaining, maxAmount);
    const busy = view.busyBrand === brand.id;

    const head = el('div', { class: 'brand-card__head' },
      el('span', { class: `brand-mark brand-mark--${brand.tone || 'forest'}`, 'aria-hidden': 'true' }, brand.monogram || brand.name.charAt(0)),
      el('div', null,
        el('h2', { class: 'brand-card__name' }, brand.name),
        el('p', { class: 'brand-card__kind' }, brand.kind || 'Mock brand')));

    const pool = el('div', { class: 'pool' },
      el('div', { class: 'pool__numbers' },
        el('span', null, 'Pool used ', el('strong', null, `${fmtRM(used)} of ${fmtRM(cap)}`)),
        el('span', null, `${fmtRM(remaining)} left`)),
      progressBar(used, cap, `${brand.name} simulated match pool: ${fmtRM(used)} of ${fmtRM(cap)} used, ${fmtRM(remaining)} remaining`));

    const children = [
      head,
      el('p', { class: 'brand-card__rule' }, `Rule: ${brand.rule}`),
      brand.blurb ? el('p', { class: 'brand-card__blurb' }, brand.blurb) : null,
      pool,
    ];

    if (remaining < minAmount || !options.length) {
      children.push(el('p', { class: 'brand-card__done' },
        `Pool fully matched for now — ${brand.name} has no room left for the ${fmtRM(minAmount)} minimum match.`));
      children.push(el('p', { class: 'small muted' },
        `${brand.match_count || 0} simulated match${Number(brand.match_count) === 1 ? '' : 'es'} so far. `,
        el('a', { href: '/admin' }, 'Admin can refund allocated matches (simulated).')));
      return el('article', { class: 'card brand-card', 'aria-label': `${brand.name} mock sponsor` }, children);
    }

    const select = el('select', {
      id: `match-amount-${brand.id}`, name: 'amount_cents', disabled: busy ? true : null,
      'aria-describedby': `match-amount-${brand.id}-hint match-amount-${brand.id}-error`,
    }, ...options.map((c) => el('option', { value: String(c) }, fmtRM(c))));
    const preferred = options.includes(2500) ? 2500 : options[0];
    select.value = String(preferred);

    const submit = el('button', { type: 'submit', class: 'btn btn--primary btn--small', disabled: busy ? true : null },
      busy ? 'Simulating…' : 'Simulate match');
    const generalErr = el('p', { class: 'field__error', id: `match-msg-${brand.id}`, role: 'alert', hidden: true });
    const form = el('form', { class: 'match-form', novalidate: true, 'aria-label': `Simulate a ${brand.name} match` },
      field({
        id: `match-amount-${brand.id}`, label: 'Match amount', control: select,
        hint: 'Limited by the pool remaining and the RM 500 cap room.',
      }),
      submit);
    // The helper writes the hint/error ids on the select; keep the ids unique and predictable.
    const errEl = form.querySelector(`#match-amount-${brand.id}-error`);
    if (errEl) errEl.id = `match-amount-${brand.id}-error`;
    form.append(generalErr);

    if (view.errors[brand.id]) {
      generalErr.textContent = view.errors[brand.id];
      generalErr.hidden = false;
    }

    form.addEventListener('submit', async (ev) => {
      ev.preventDefault();
      if (view.busyBrand) return;
      const amount = Number(select.value);
      setFieldError(select, '');
      generalErr.hidden = true; generalErr.textContent = '';
      delete view.errors[brand.id];
      view.busyBrand = brand.id;
      view.result = null;
      renderResult();
      renderBrands();
      try {
        const res = await api(`/api/sponsors/${encodeURIComponent(brand.id)}/match`, {
          method: 'POST', body: { amount_cents: amount }, signal,
        });
        if (signal.aborted) return;
        view.busyBrand = null;
        view.result = res;
        toast(res.message || 'Simulated match recorded.');
        await reloadSponsors();
        if (signal.aborted) return;
        renderResult();
        renderBrands();
        renderMatches();
        const heading = resultEl.querySelector('.notice');
        if (heading) {
          heading.setAttribute('tabindex', '-1');
          heading.focus();
        }
      } catch (e) {
        if (e && e.name === 'AbortError') return;
        view.busyBrand = null;
        if (e instanceof ApiError && e.fields && e.fields.amount_cents) {
          view.errors[brand.id] = e.fields.amount_cents;
        } else {
          view.errors[brand.id] = (e && e.message) || 'The simulated match could not be recorded.';
        }
        toast(view.errors[brand.id], 'error');
        if (e instanceof ApiError && e.status === 409) {
          await reloadSponsors();
          if (signal.aborted) return;
        }
        renderBrands();
        const freshSelect = document.getElementById(`match-amount-${brand.id}`);
        if (freshSelect) freshSelect.focus();
      }
    });

    children.push(form);
    return el('article', { class: 'card brand-card', 'aria-label': `${brand.name} mock sponsor` }, children);
  }

  function renderMatches() {
    const rows = view.data.matches || [];
    if (!rows.length) {
      mount(matchesEl, el('p', { class: 'small muted' }, 'No simulated matches yet.'));
      return;
    }
    mount(matchesEl, el('ul', { class: 'rate-list' },
      rows.map((m) => {
        const brand = brandById(m.brand_id);
        return el('li', null,
          el('span', { class: 'rate-list__label' },
            `${brand ? brand.name : m.brand_id} matched ${fmtRM(m.amount_cents)}`,
            m.pet_id ? el('span', null, ' → ', el('a', { href: `/pet/${encodeURIComponent(m.pet_id)}` }, m.pet_display_name || m.pet_id)) : null,
            ' ',
            exampleTag(Boolean(m.is_example))),
          el('span', { class: 'mono' },
            el('a', { href: `/receipt/${encodeURIComponent(m.pledge_ref)}` }, m.pledge_ref),
            ` · ${fmtDateTime(m.created_at)}`));
      })));
  }

  async function reloadSponsors() {
    try {
      const fresh = await api('/api/sponsors', { signal });
      if (signal.aborted) return;
      view.data = fresh;
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      toast((e && e.message) || 'We couldn’t refresh the sponsor pools.', 'error');
    }
  }

  renderResult();
  renderBrands();
  renderMatches();
}
