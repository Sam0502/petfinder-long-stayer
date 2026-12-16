import { AVAILABILITY, GROUPS } from './constants.js';
import {
  bandPill, el, fmtDateTime, fmtPct, fmtRM, groupedBars, photoBox, progressBar, reasonChip,
  availabilityTag, exampleTag,
} from './dom.js';

export function petCard(pet) {
  const name = pet.display_name || pet.name || (pet.species === 'cat' ? 'Unnamed cat' : 'Unnamed dog');
  const pledged = Number(pet.pledged_cents) || 0;
  const cap = Number(pet.cap_cents) || 0;
  const remaining = Math.max(0, cap - pledged);
  const capReached = cap > 0 && remaining <= 0;
  const reasons = (pet.reasons || []).slice(0, 2);
  const metaBits = [pet.species === 'cat' ? 'Cat' : 'Dog'];
  if (pet.breed) metaBits.push(pet.breed);
  if (pet.state_name) metaBits.push(pet.state_name);
  if (pet.age_months !== undefined && pet.age_months !== null) metaBits.push(ageText(pet.age_months));
  const eyebrow = el('p', { class: 'pet-card__eyebrow' });
  metaBits.forEach((text, i) => {
    if (i) eyebrow.append(el('span', { class: 'sep', 'aria-hidden': 'true' }, '·'));
    eyebrow.append(el('span', null, text));
  });
  const href = `/pet/${encodeURIComponent(pet.id)}`;
  const photoLink = el('a', { class: 'pet-card__photo', href, tabindex: '-1' },
    photoBox(pet, { kind: 'thumb', eager: false }));
  const pillRow = el('div', { class: 'pet-card__pillrow' },
    bandPill(pet.band, pet.risk_pct),
    availabilityTag(pet.availability),
    pet.rank_test ? el('span', { class: 'rank' }, `#${pet.rank_test} most at-risk`) : null);
  const countLine = el('div', { class: 'pet-card__progress-text' },
    el('span', null, 'Community cap this month'),
    el('span', null, el('strong', null, fmtRM(pledged)), ` of ${fmtRM(cap)}`));
  const foot = el('div', { class: 'pet-card__foot' },
    capReached
      ? el('span', { class: 'tag tag--hold' }, 'Cap reached')
      : el('span', { class: 'muted small' }, `${fmtRM(remaining)} still open`),
    el('a', { class: 'pet-card__link', href }, 'See why & sponsor ',
      el('span', { class: 'btn__arrow', 'aria-hidden': 'true' }, '→')));
  return el('article', { class: 'card pet-card' },
    photoLink,
    el('div', { class: 'pet-card__body' },
      eyebrow,
      el('h3', { class: 'pet-card__title' }, el('a', { href }, name)),
      pillRow,
      reasons.length ? el('div', { class: 'pet-card__reasons' }, reasons.map((r) => reasonChip(r, { compact: true }))) : null,
      el('div', { class: 'pet-card__progress' },
        countLine,
        progressBar(pledged, cap, `${fmtRM(pledged)} of ${fmtRM(cap)} community cap pledged this month`)),
      foot));
}

export function ageText(months) {
  const m = Number(months);
  if (!Number.isFinite(m)) return '';
  if (m < 12) return `${m} mo`;
  const years = Math.floor(m / 12);
  const rest = m % 12;
  return rest ? `${years} yr ${rest} mo` : `${years} yr`;
}

export function statusPill(status, label) {
  return el('span', { class: `status status--${status}` }, label || status);
}

export function groupLabel(key) {
  const g = GROUPS.find((x) => x.key === key);
  return g ? g.label : key;
}

export function formatContribution(value) {
  const n = Number(value) || 0;
  const sign = n > 0 ? '+' : n < 0 ? '−' : '';
  return `${sign}${Math.abs(n).toFixed(2)}`;
}

export function whyPanel(reasons = [], grouped = {}, { heading = 'Why this pet ranks here', headingId = 'why-title', sub = null } = {}) {
  const barItems = GROUPS.map((g) => ({ ...g, value: Number((grouped || {})[g.key] || 0) }));
  const hasAnyBar = barItems.some((b) => Math.abs(b.value) > 1e-6);
  const barsCard = el('div', { class: 'card why-bars' },
    el('h3', null, 'Where the signal comes from'),
    el('p', { class: 'why-bars__sub' }, 'TreeSHAP contribution by feature group (log-odds scale).'),
    groupedBars(grouped || {}),
    el('div', { class: 'bars__legend', 'aria-hidden': 'true' },
      el('span', null, el('span', { class: 'legend-dot legend-dot--up' }), 'Raises modelled risk'),
      el('span', null, el('span', { class: 'legend-dot legend-dot--down' }), 'Lowers modelled risk')),
    hasAnyBar ? null : el('p', { class: 'muted small' }, 'No grouped contributions were returned for this listing.'));

  const list = el('ol', { class: 'reasons-list' });
  if (!reasons.length) {
    list.append(el('li', { class: 'muted small' }, 'No individual reasons cleared the contribution threshold for this listing.'));
  }
  for (const r of reasons) {
    const up = r.direction === 'up';
    list.append(el('li', { class: `reason-row reason-row--${up ? 'up' : 'down'}` },
      el('div', { class: 'reason-row__main' },
        el('span', { class: 'reason-row__arrow', 'aria-hidden': 'true' }, up ? '↑' : '↓'),
        el('span', { class: 'reason-row__text' },
          el('span', { class: 'sr-only' }, up ? 'Risk-raising factor: ' : 'Risk-lowering factor: '),
          r.text,
          el('span', { class: 'reason-row__group' }, groupLabel(r.group)))),
      el('span', { class: 'reason-row__value', 'aria-hidden': 'true' }, formatContribution(r.contribution))));
  }
  const reasonsCard = el('div', { class: 'card why-reasons' },
    el('h3', null, 'What moved this listing'),
    list,
    el('p', { class: 'why-footnote' },
      'Compared with similar listings in the historical data. A ranking signal, not a prediction of this pet’s fate.'));

  return el('section', { class: 'why-section', 'aria-labelledby': headingId },
    el('div', { class: 'section__head' },
      el('div', null,
        el('h2', { id: headingId }, heading),
        sub ? el('p', { class: 'section__sub' }, sub) : null)),
    el('div', { class: 'why-grid' }, barsCard, reasonsCard));
}

export function availabilityText(value) {
  return AVAILABILITY[value] || value;
}

export function exampleBadge(isExample) {
  return exampleTag(Boolean(isExample));
}

export function dateLine(iso, prefix = '') {
  const text = fmtDateTime(iso);
  return prefix ? `${prefix} ${text}` : text;
}

export function pctText(value, digits = 1) {
  return fmtPct(value, digits);
}
