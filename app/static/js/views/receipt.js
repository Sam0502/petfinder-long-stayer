import { api, ApiError } from '../api.js';
import {
  el, mount, loadingBlock, errorState, bandPill, photoBox, fmtRM, fmtDateTime, exampleTag,
} from '../dom.js';
import { statusPill, exampleBadge } from '../components.js';

const CADENCE = { one_time: 'One-time', monthly: 'Monthly (simulated recurring)' };

function fact(label, value) {
  return el('div', { class: 'fact' }, el('dt', null, label), el('dd', null, value));
}

function receiptNotFound(root, reference) {
  mount(root, el('div', { class: 'container' },
    el('div', { class: 'notfound' },
      el('p', { class: 'notfound__code' }, '404 · receipt not found'),
      el('h1', null, 'We couldn’t find that receipt'),
      el('p', { class: 'lead' },
        `No sponsorship receipt matches the reference “${reference}”. Check the link from your confirmation, or return to the feed.`),
      el('p', null, el('a', { class: 'btn btn--primary', href: '/' }, 'Back to the ranked feed')))));
}

function stepItem(step) {
  const done = Boolean(step.done);
  return el('li', { class: `timeline__item timeline__item--${done ? 'done' : 'pending'}` },
    el('span', { class: 'timeline__dot', 'aria-hidden': 'true' }, done ? '✓' : ''),
    el('p', { class: 'timeline__title' },
      el('span', { class: 'sr-only' }, done ? 'Done: ' : 'Upcoming: '),
      step.label),
    el('span', { class: 'timeline__meta' }, step.at ? fmtDateTime(step.at) : 'Waiting on the rescuer'),
    el('p', { class: 'timeline__detail' }, step.detail));
}

export async function renderReceipt(root, ctx, reference) {
  const signal = ctx.signal;
  const ref = decodeURIComponent(reference || '').trim();
  mount(root, el('div', { class: 'container' }, loadingBlock('Loading your receipt…')));
  let data;
  try {
    data = await api(`/api/receipts/${encodeURIComponent(ref)}`, { signal });
  } catch (e) {
    if (e && (e.name === 'AbortError' || signal.aborted)) return;
    if (e instanceof ApiError && (e.status === 404 || e.code === 'receipt_not_found')) {
      receiptNotFound(root, ref);
      return;
    }
    mount(root, el('div', { class: 'container' },
      el('h1', { class: 'sr-only' }, 'Could not load this receipt'),
      errorState(e && e.message ? e.message : 'We couldn’t load this receipt right now.',
        () => { renderReceipt(root, ctx, reference); })));
    return;
  }
  if (signal.aborted) return;

  const pet = data.pet;
  const petName = pet.display_name || pet.name || (pet.species === 'cat' ? 'Unnamed cat' : 'Unnamed dog');
  const rescuer = data.rescuer || {};
  const justPaid = Boolean(ctx.state && ctx.state.justPaid);
  const petForPhoto = { ...pet, display_name: petName, has_photo: Boolean(pet.thumb) };

  const headerBits = [
    el('span', { class: 'receipt__ref' }, `Ref ${data.reference}`),
    statusPill(data.status, data.status_label),
    exampleBadge(data.is_example),
    data.brand_match ? el('span', { class: 'tag tag--brand' }, `Matched by ${data.brand_match.name} (mock)`) : null,
  ];

  const receipt = el('article', { class: 'card receipt', 'aria-labelledby': 'receipt-title' },
    el('div', { class: 'receipt__head' },
      el('div', null,
        el('p', { class: 'eyebrow' }, 'Simulated sponsorship receipt'),
        el('h1', { id: 'receipt-title' }, `You sponsored ${petName}`),
        el('div', { class: 'receipt__statusrow' }, headerBits)),
      el('div', { class: 'receipt__amount' },
        el('span', { class: 'receipt__amount-value' }, fmtRM(data.amount_cents)),
        el('span', { class: 'receipt__amount-label' },
          data.cadence === 'monthly' ? 'per month · simulated' : 'one-time · simulated'))),
    el('div', { class: 'receipt-grid' },
      el('a', { class: 'receipt-pet', href: `/pet/${encodeURIComponent(pet.id)}` },
        photoBox(petForPhoto, { kind: 'thumb' }),
        el('div', null,
          el('p', { class: 'receipt-pet__name' }, petName),
          el('p', { class: 'receipt-pet__meta' },
            `${pet.species === 'cat' ? 'Cat' : 'Dog'}${pet.state_name ? ` · ${pet.state_name}` : ''} · ${rescuer.display_name || 'Verified rescuer'}`),
          el('div', { class: 'receipt__statusrow' },
            bandPill(pet.band, pet.risk_pct),
            el('span', { class: 'muted small' }, 'View the pet & its reasons →')))),
      fact('Donor', data.donor_name),
      fact('Email', data.donor_email_masked),
      fact('Simulated card', data.last4 ? `Test card ending ${data.last4}` : 'Test card'),
      fact('Cadence', CADENCE[data.cadence] || data.cadence),
      fact('Rescuer', `${rescuer.display_name || 'Verified rescuer'}${rescuer.org_type ? ` · ${rescuer.org_type}` : ''}`),
      fact('Recorded', fmtDateTime(data.created_at)),
      data.donor_message ? fact('Your message to the rescuer', data.donor_message) : null),
    el('div', { class: 'prose-card', style: null }),
    el('h2', { class: 'updates-title-reset', id: 'timeline-title' }, 'What happens to this money (simulated)'),
    el('ol', { class: 'timeline', 'aria-labelledby': 'timeline-title' },
      (data.timeline || []).map(stepItem)),
    el('p', { class: 'summary-note' },
      'A pledge stays allocated until the rescuer posts an update on the pet, which marks it released (a simulated payout). ' +
      'The demo admin can refund an allocated pledge (simulated) — it then leaves the ledger and the pet’s monthly cap. ' +
      'In production this ledger would hand off to PetFinder.my’s existing disbursement process.'));

  // Remove the placeholder spacing node (kept out of the a11y tree).
  const placeholder = receipt.querySelector('.prose-card');
  if (placeholder) placeholder.remove();

  const updates = data.updates || [];
  const updatesSection = (updates.length || data.status === 'allocated')
    ? el('section', { class: 'receipt-updates', 'aria-labelledby': 'receipt-updates-title' },
      el('h2', { id: 'receipt-updates-title' }, `Updates from ${rescuer.display_name || 'the rescuer'}`),
      updates.length
        ? el('ul', { class: 'updates-list' },
          updates.map((u) => el('li', { class: 'update-item' },
            el('div', { class: 'update-item__meta' },
              el('time', { datetime: u.created_at }, fmtDateTime(u.created_at)), exampleBadge(u.is_example)),
            el('p', { class: 'update-item__note' }, u.note))))
        : el('p', { class: 'muted' },
          'No updates yet. When the rescuer posts one, allocated pledges are marked released and a simulated payout is recorded.'))
    : null;

  let statusNotice = null;
  if (data.status === 'allocated') {
    statusNotice = el('div', { class: 'notice notice--sim', role: 'note' },
      el('p', null, el('strong', null, 'Allocated to the rescuer. '),
        `This simulated pledge is earmarked for ${petName}. It is released when ${rescuer.display_name || 'the rescuer'} posts an update on the pet — or refunded (simulated) by the demo admin before then.`));
  } else if (data.status === 'released') {
    statusNotice = el('div', { class: 'notice notice--ok', role: 'note' },
      el('p', null, el('strong', null, 'Released to the rescuer (simulated payout). '),
        `A rescuer update moved this pledge from allocated to released${data.released_at ? ` on ${fmtDateTime(data.released_at)}` : ''}. No real money moved.`));
  } else if (data.status === 'refunded') {
    statusNotice = el('div', { class: 'notice notice--info', role: 'note' },
      el('p', null, el('strong', null, 'Refunded (simulated). '),
        `The demo admin returned this pledge${data.closed_at ? ` on ${fmtDateTime(data.closed_at)}` : ''}. It no longer counts toward ${petName}’s monthly cap and will not be released to the rescuer.`));
  }

  const actions = el('div', { class: 'receipt-actions' },
    el('a', { class: 'btn btn--primary', href: `/pet/${encodeURIComponent(pet.id)}` }, `View ${petName}’s page`,
      el('span', { class: 'btn__arrow', 'aria-hidden': 'true' }, '→')),
    el('a', { class: 'btn btn--secondary', href: '/' }, 'Sponsor another long-stayer'),
    el('button', { type: 'button', class: 'btn btn--secondary', onclick: () => window.print() }, 'Print or save as PDF'));

  const wrap = el('div', { class: 'receipt-wrap' },
    el('nav', { class: 'breadcrumbs', 'aria-label': 'Breadcrumb' },
      el('a', { href: '/' }, 'Sponsor feed'),
      el('span', { 'aria-hidden': 'true' }, '/'),
      el('span', { 'aria-current': 'page' }, `Receipt ${data.reference}`)),
    justPaid ? el('div', { class: 'notice notice--ok', role: 'status' },
      el('p', null, el('strong', null, 'Simulated payment approved. '),
        'No real money moved. Keep this page as your receipt — allocated pledges stay with the rescuer until they post an update on the pet.')) : null,
    statusNotice,
    receipt,
    updatesSection,
    actions,
    el('p', { class: 'summary-note receipt-foot' },
      `Demo receipt ${data.reference} · Gateway: ${(data.gateway && data.gateway.name) || 'simulated'} (${(data.gateway && data.gateway.mode) || 'simulated'}) · ` +
      'No real charge or payout was made.'));

  mount(root, el('div', { class: 'container' }, wrap));
  void exampleTag;
}
