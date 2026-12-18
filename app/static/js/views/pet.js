import { api, ApiError } from '../api.js';
import { loadMeta } from '../session.js';
import { BANDS } from '../constants.js';
import {
  el, svg, mount, loadingBlock, errorState, bandPill, photoBox, progressBar, fmtRM, fmtDateTime,
  fmtPct, exampleTag, chipLink,
} from '../dom.js';
import { petCard, whyPanel, ageText, exampleBadge } from '../components.js';

const SPECIES = { dog: 'Dog', cat: 'Cat' };

function notFoundPet(root, ctx) {
  mount(root, el('div', { class: 'container' },
    el('div', { class: 'notfound' },
      el('p', { class: 'notfound__code' }, '404 · pet not found'),
      el('h1', null, 'We couldn’t find that pet'),
      el('p', { class: 'lead' }, 'That listing isn’t in the 600-pet demo catalog. It may have been mistyped or removed.'),
      el('p', null, chipLink('Back to the ranked feed', '/', { variant: 'primary' })))));
  void ctx;
}

function pausedPanel(titleText, body, linkHref, linkText) {
  return el('div', { class: 'paused-panel', role: 'status' },
    el('h3', null, titleText),
    el('p', null, body),
    linkHref ? el('p', null, el('a', { class: 'text-link', href: linkHref }, linkText)) : null);
}

function verifiedBadge() {
  return el('span', { class: 'verified' },
    svg('svg', { viewBox: '0 0 16 16', 'aria-hidden': 'true', focusable: 'false' },
      svg('path', { d: 'M3 8.5 6.5 12 13 4.5', fill: 'none', stroke: 'currentColor', 'stroke-width': '2.4', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' })),
    'Verified rescuer');
}

function factsCard(pet) {
  const facts = [
    ['Species', SPECIES[pet.species] || pet.species],
    ['Breed', pet.breed || 'Not stated'],
    ['Age', ageText(pet.age_months)],
    ['State', pet.state_name || 'Not stated'],
    ['Adoption fee', Number(pet.fee) > 0 ? fmtRM(pet.fee) : 'No fee stated'],
    ['Animals in listing', String(pet.quantity ?? 1)],
    ['Photos · videos', `${pet.photo_amt ?? 0} · ${pet.video_amt ?? 0}`],
    ['Rescuer load when scored', `${pet.rescuer_listings} ${Number(pet.rescuer_listings) === 1 ? 'listing' : 'listings'}`],
  ];
  return el('div', { class: 'card facts-card' },
    el('dl', { class: 'facts-list' },
      facts.map(([k, v]) => el('div', { class: 'fact' }, el('dt', null, k), el('dd', null, v)))));
}

function descriptionCard(pet, name) {
  const text = (pet.description || '').trim();
  const body = text
    ? el('div', { class: 'prose' }, text.split(/\n+/).map((p) => el('p', null, p)))
    : el('p', { class: 'prose prose--empty' }, 'The rescuer hasn’t added a description to this listing. The model treats the wording as missing.');
  return el('div', { class: 'card prose-card' },
    el('h2', null, `About ${name}`),
    body);
}

function scoreCard(pet) {
  const b = pet.band_info || {};
  const bandName = b.label || (BANDS[pet.band] ? BANDS[pet.band].name : pet.band);
  const segments = ['critical', 'high', 'watch', 'lower'].map((k) =>
    el('span', { class: `score-scale__seg score-scale__seg--${k}${k === pet.band ? ' is-active' : ''}` }));
  const rateLine = el('div', { class: 'score-card__rate' },
    el('strong', null, fmtPct(pet.risk_pct, 1)),
    el('span', null, 'modelled chance of a long stay'));
  return el('div', { class: 'card score-card' },
    el('div', { class: 'score-card__top' },
      el('span', { class: 'score-card__label' }, 'Risk of a long stay'),
      bandPill(pet.band, pet.risk_pct, 'pill--lg')),
    rateLine,
    el('p', { class: 'score-card__text' },
      `This pet scores ${fmtPct(pet.risk_pct, 1)}: the model’s estimate that a listing like this would still be waiting after 100 days (`,
      el('span', { class: 'nowrap' }, 'AdoptionSpeed 4'),
      ').'),
    el('p', { class: 'score-card__text' },
      `In the ${bandName} band (${b.range || BANDS[pet.band].range}), `,
      el('strong', null, `${fmtPct(b.oof_rate_pct, 1)}`),
      ' of historical listings actually waited 100+ days.'),
    el('div', { class: 'score-scale', 'aria-hidden': 'true' }, segments),
    el('p', { class: 'score-card__meta' },
      el('span', null, `Re-scored ${fmtDateTime(pet.rescored_at)}`),
      pet.rank_test ? el('span', null, `· Ranked #${pet.rank_test} of ${Number(pet.rank_total || 3972).toLocaleString('en-US')} scored test listings`) : null),
    el('p', { class: 'score-card__meta' },
      el('span', null, 'A ranking signal, not a verdict. ',
        el('a', { href: '/about' }, 'How it works'))));
}

function sponsorBlock(pet, meta) {
  const pledged = Number(pet.pledged_cents) || 0;
  const cap = Number(pet.cap_cents) || 0;
  const remaining = Math.max(0, cap - pledged);
  const minAmount = Number(meta.min_amount_cents) || 1000;

  if (pet.availability !== 'available') {
    const label = pet.availability === 'reserved' ? 'marked reserved' : 'on medical hold';
    return pausedPanel('Sponsorship paused',
      `This pet is ${label} at ${pet.rescuer.display_name}, so new sponsorships are paused. You can still read the score, ` +
      'the reasons and any updates — the rescuer will reopen the listing when the pet is ready.',
      '/?band=critical', 'See other long-stayers');
  }
  if (remaining < minAmount) {
    return pausedPanel(remaining <= 0 ? 'Monthly cap reached' : 'Almost at this month’s cap',
      remaining <= 0
        ? `This pet has reached its ${fmtRM(cap)} community cap for ${pet.month_label}. Sponsorship reopens next month — ` +
          'until then, your support does the most good on another long-stayer.'
        : `Only ${fmtRM(remaining)} of this month’s ${fmtRM(cap)} cap is still open, below the ${fmtRM(minAmount)} minimum. ` +
          'Pick another long-stayer or come back next month.',
      '/?band=critical', 'See other long-stayers');
  }

  const tiers = meta.tiers || { one_time: [1000, 2500, 5000], monthly: [1000, 2500] };
  const grid = el('div', { class: 'tier-grid' });
  const tierLink = (cents, cadence, label, available) => {
    const cadenceLabel = cadence === 'monthly' ? 'per month' : 'one-time';
    if (!available) {
      return el('span', { class: 'tier-link', 'aria-disabled': 'true' },
        el('span', { class: 'tier-link__amount' }, label),
        el('span', { class: 'tier-link__cadence' }, `${cadenceLabel} · over cap left`));
    }
    return el('a', {
      class: 'tier-link',
      href: `/checkout/${encodeURIComponent(pet.id)}?amount=${cents}&cadence=${cadence}`,
    },
      el('span', { class: 'tier-link__amount' }, label),
      el('span', { class: 'tier-link__cadence' }, cadenceLabel));
  };
  for (const cents of tiers.one_time || []) {
    if (cents <= Number(meta.max_amount_cents)) grid.append(tierLink(cents, 'one_time', fmtRM(cents), cents <= remaining));
  }
  for (const cents of tiers.monthly || []) {
    if (cents <= Number(meta.max_amount_cents)) grid.append(tierLink(cents, 'monthly', fmtRM(cents), cents <= remaining));
  }
  grid.append(el('a', {
    class: 'tier-link tier-link--custom',
    href: `/checkout/${encodeURIComponent(pet.id)}?custom=1`,
  },
    el('span', null,
      el('span', { class: 'tier-link__amount' }, 'Choose another amount'),
      el('span', { class: 'tier-link__cadence' }, `RM ${minAmount / 100} to ${fmtRM(Math.min(Number(meta.max_amount_cents), remaining))}`)),
    el('span', { class: 'tier-link__arrow', 'aria-hidden': 'true' }, '→')));

  const progressTextTop = el('span', null, el('strong', null, fmtRM(pledged)), ` of ${fmtRM(cap)} pledged`);
  const progressTextLeft = el('span', null, `${fmtRM(remaining)} still open this month`);

  return el('div', { class: 'card sponsor-card', id: 'sponsor' },
    el('div', { class: 'sponsor-card__head' },
      el('h2', null, `Sponsor ${pet.display_name}`),
      el('span', { class: 'tag tag--sim' }, 'Simulated payment')),
    el('div', { class: 'sponsor-card__progress' },
      el('div', { class: 'sponsor-card__progress-text' },
        el('span', null, `Community cap · ${pet.month_label}`),
        progressTextTop),
      progressBar(pledged, cap, `${fmtRM(pledged)} of ${fmtRM(cap)} community cap pledged in ${pet.month_label}`),
      el('div', { class: 'sponsor-card__progress-text' }, progressTextLeft,
        el('span', null, 'Pledges are simulated'))),
    grid,
    el('p', { class: 'sponsor-card__foot' },
      `Simulated checkout with a test card — no real charge, no card details stored. An allocated pledge stays with `,
      `${pet.rescuer.display_name} until they post an update on this pet, which marks it released (simulated payout). `,
      el('a', { href: '/about' }, 'How the money moves')));
}

function rescuerCard(pet) {
  const r = pet.rescuer || {};
  const initial = (r.display_name || '?').trim().charAt(0).toUpperCase();
  return el('div', { class: 'card rescuer-card' },
    el('div', { class: 'rescuer-card__head' },
      el('span', { class: 'avatar', 'aria-hidden': 'true' }, initial),
      el('div', null,
        el('p', { class: 'rescuer-card__name' }, r.display_name || 'Verified rescuer'),
        el('p', { class: 'rescuer-card__org' }, `${r.org_type || 'Rescuer'}${r.state_name ? ` · ${r.state_name}` : ''}`))),
    r.blurb ? el('p', { class: 'rescuer-card__blurb' }, r.blurb) : null,
    el('div', null,
      verifiedBadge(),
      el('span', { class: 'muted small' }, ` · ${pet.rescuer_listings} listing${Number(pet.rescuer_listings) === 1 ? '' : 's'} in the scored snapshot`)),
    r.is_demo ? el('p', { class: 'tiny muted' }, 'One of eight demo rescuer accounts — sign in from the footer to see their triage queue.') : null);
}

function updatesCard(pet) {
  const updates = pet.updates || [];
  const list = el('ul', { class: 'updates-list' });
  if (updates.length) {
    for (const u of updates) {
      list.append(el('li', { class: 'update-item' },
        el('div', { class: 'update-item__meta' },
          el('time', { datetime: u.created_at }, fmtDateTime(u.created_at)),
          exampleBadge(u.is_example)),
        el('p', { class: 'update-item__note' }, u.note)));
    }
  } else {
    list.append(el('li', { class: 'muted' },
      'No updates yet. A rescuer update is what marks allocated pledges as released (a simulated payout) — check back after the first one.'));
  }
  return el('section', { class: 'card updates-card', 'aria-labelledby': 'updates-title' },
    el('h2', { id: 'updates-title' }, `Updates from ${pet.rescuer.display_name}`),
    list);
}

function similarSection(pet) {
  const similar = pet.similar || [];
  if (!similar.length) return null;
  const plural = pet.species === 'cat' ? 'cats' : 'dogs';
  return el('section', { class: 'similar', 'aria-labelledby': 'similar-title' },
    el('div', { class: 'section__head' },
      el('div', null,
        el('h2', { id: 'similar-title' }, `Other ${plural} still waiting`),
        el('p', { class: 'section__sub' }, 'Available listings of the same species, highest modelled risk first.'))),
    el('div', { class: 'similar__grid' }, similar.map(petCard)));
}

function notThis(pet) {
  return el('div', { class: 'isnot-grid' },
    el('div', { class: 'isnot isnot--is' },
      el('h4', null, 'What this score is'),
      el('ul', null,
        el('li', null, 'A ranking signal: how similar historical listings turned out after 100 days.'),
        el('li', null, 'A triage aid for rescuers, and a guide for donors on where to look first.'),
        el('li', null, 'Built only from listing facts, description text, photos and a label-free rescuer snapshot profile — never from live PetFinder.my queries.'))),
    el('div', { class: 'isnot isnot--isnot' },
      el('h4', null, 'What it is not'),
      el('ul', null,
        el('li', null, 'A guarantee that this pet will or won’t be adopted — the riskiest decile is 71.1% long-stay, so about three in ten are adopted within 100 days.'),
        el('li', null, 'A causal claim: sponsorship has not been shown to speed up adoption; that needs an A/B test.'),
        el('li', null, 'A verdict on this pet’s worth or on the rescuer’s effort.'))));
}

export async function renderPet(root, ctx, petId) {
  const signal = ctx.signal;
  mount(root, el('div', { class: 'container' }, loadingBlock('Loading this long-stayer…')));
  let pet;
  let meta;
  try {
    [pet, meta] = await Promise.all([
      api(`/api/pets/${encodeURIComponent(petId)}`, { signal }),
      loadMeta(),
    ]);
  } catch (e) {
    if (e && (e.name === 'AbortError' || signal.aborted)) return;
    if (e instanceof ApiError && (e.status === 404 || e.code === 'pet_not_found')) {
      notFoundPet(root, ctx);
      return;
    }
    mount(root, el('div', { class: 'container' },
      el('h1', { class: 'sr-only' }, 'Could not load this pet'),
      errorState(e && e.message ? e.message : 'We couldn’t load this pet right now.',
        () => { renderPet(root, ctx, petId); })));
    return;
  }
  if (signal.aborted) return;

  const name = pet.display_name || pet.name || (pet.species === 'cat' ? 'Unnamed cat' : 'Unnamed dog');
  const headerBits = [
    SPECIES[pet.species] || pet.species,
    pet.breed || null,
    ageText(pet.age_months),
    pet.state_name || null,
  ].filter(Boolean);
  const metaLine = el('div', { class: 'pet-header__meta' });
  headerBits.forEach((text, i) => {
    if (i) metaLine.append(el('span', { class: 'dot', 'aria-hidden': 'true' }, '·'));
    metaLine.append(el('span', null, text));
  });
  if (pet.rank_test) {
    metaLine.append(el('span', { class: 'dot', 'aria-hidden': 'true' }, '·'));
    metaLine.append(el('span', null,
      `Ranked #${pet.rank_test} of ${Number(pet.rank_total || 3972).toLocaleString('en-US')} scored test listings`));
  }

  const page = el('div', { class: 'container pet-page' },
    el('nav', { class: 'breadcrumbs', 'aria-label': 'Breadcrumb' },
      el('a', { href: '/' }, 'Sponsor feed'),
      el('span', { 'aria-hidden': 'true' }, '/'),
      el('span', { 'aria-current': 'page' }, name)),
    el('header', { class: 'pet-header' },
      el('p', { class: 'eyebrow' }, pet.band === 'critical' ? 'Critical long-stayer' : 'Ranked long-stayer'),
      el('h1', null, name),
      metaLine),
    el('div', { class: 'pet-layout' },
      el('div', { class: 'pet-media' },
        photoBox(pet, { kind: 'hero', eager: true }),
        factsCard(pet),
        descriptionCard(pet, name)),
      el('aside', { class: 'pet-side', 'aria-label': 'Score, sponsorship and rescuer' },
        scoreCard(pet),
        sponsorBlock(pet, meta),
        rescuerCard(pet))),
    whyPanel(pet.reasons || [], pet.grouped || {}, {
      heading: 'Why this pet ranks here',
      headingId: 'why-title',
      sub: 'The strongest risk-raising and risk-lowering factors for this listing, compared with similar pets in the historical data.',
    }),
    notThis(pet),
    updatesCard(pet),
    similarSection(pet));

  mount(root, page);
}
