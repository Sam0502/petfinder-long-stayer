import { api } from '../api.js';
import { loadMeta } from '../session.js';
import {
  el, svg, mount, loadingBlock, errorState, fmtRM, fmtPct,
} from '../dom.js';

function keyfig(dt, value, small) {
  return el('div', { class: 'keyfig' },
    el('dt', null, dt),
    el('dd', null, value, small ? el('small', null, small) : null));
}

function dataTable({ caption, headers, rows, highlightLast = false, highlightIndex = -1, className = '' }) {
  const thead = el('thead', null,
    el('tr', null, headers.map((h, i) => el('th', { scope: 'col', class: i === 0 ? null : 'num' }, h))));
  const tbody = el('tbody', null,
    rows.map((cells, ri) => {
      const hot = highlightLast ? ri === rows.length - 1 : ri === highlightIndex;
      return el('tr', { class: hot ? 'highlight' : null },
        cells.map((c, ci) => el(ci === 0 ? 'th' : 'td', { scope: ci === 0 ? 'row' : null, class: ci === 0 ? null : 'num' }, c)));
    }));
  return el('div', { class: 'table-wrap' },
    el('table', { class: `data-table about-table${className ? ' ' + className : ''}` },
      el('caption', null, caption), thead, tbody));
}

function calibrationChart(deciles) {
  const W = 640, H = 300, left = 48, right = 14, top = 26, bottom = 46;
  const plotW = W - left - right;
  const plotH = H - top - bottom;
  const maxVal = Math.max(1, ...deciles.map((d) => Math.max(Number(d.actual_pct) || 0, Number(d.predicted_pct) || 0)));
  const maxY = Math.max(20, Math.ceil(maxVal / 20) * 20);
  const tickStep = maxY <= 100 ? 20 : 25;
  const yOf = (v) => top + plotH - (Math.max(0, v) / maxY) * plotH;

  const first = deciles[0] || {};
  const last = deciles[deciles.length - 1] || {};
  const chart = svg('svg', {
    viewBox: `0 0 ${W} ${H}`, class: 'cal-chart', role: 'img',
    'aria-label':
      `Grouped bar chart of calibration by risk decile. Actual long-stay rate rises from ${fmtPct(first.actual_pct, 1)} ` +
      `in the lowest-risk decile to ${fmtPct(last.actual_pct, 1)} in the highest, against mean predictions of ` +
      `${fmtPct(first.predicted_pct, 1)} and ${fmtPct(last.predicted_pct, 1)}. The numbers are in the table below.`,
  });
  chart.append(svg('title', null, 'Calibration by risk decile: actual vs predicted long-stay rate'));

  for (let t = 0; t <= maxY; t += tickStep) {
    const y = yOf(t);
    chart.append(svg('line', {
      x1: left, x2: left + plotW, y1: y, y2: y,
      stroke: t === 0 ? '#b9a985' : '#e4d9c5', 'stroke-width': t === 0 ? 1.5 : 1,
    }));
    chart.append(svg('text', {
      x: left - 8, y: y + 4, 'text-anchor': 'end', 'font-size': '11', fill: '#6b6354',
    }, `${t}%`));
  }
  chart.append(svg('text', { x: left, y: 13, 'font-size': '11', fill: '#6b6354' }, 'Share of listings that waited 100+ days'));

  const groupW = plotW / Math.max(1, deciles.length);
  const barW = Math.max(7, Math.min(18, Math.floor(groupW * 0.3)));
  deciles.forEach((d, i) => {
    const cx = left + groupW * i + groupW / 2;
    const actual = Number(d.actual_pct) || 0;
    const predicted = Number(d.predicted_pct) || 0;
    const aRect = svg('rect', {
      x: cx - barW - 1, y: yOf(actual), width: barW, height: Math.max(0, top + plotH - yOf(actual)),
      fill: '#1e4d3b', rx: 2,
    });
    aRect.append(svg('title', null, `Decile ${d.decile}: actual ${fmtPct(actual, 1)}, predicted ${fmtPct(predicted, 1)}`));
    const pRect = svg('rect', {
      x: cx + 1, y: yOf(predicted), width: barW, height: Math.max(0, top + plotH - yOf(predicted)),
      fill: '#d9b05c', rx: 2,
    });
    pRect.append(svg('title', null, `Decile ${d.decile}: actual ${fmtPct(actual, 1)}, predicted ${fmtPct(predicted, 1)}`));
    chart.append(aRect, pRect);
    chart.append(svg('text', {
      x: cx, y: top + plotH + 18, 'text-anchor': 'middle', 'font-size': '11', fill: '#6b6354',
    }, String(d.decile)));
  });
  chart.append(svg('text', {
    x: left + plotW / 2, y: H - 8, 'text-anchor': 'middle', 'font-size': '11', fill: '#6b6354',
  }, 'Risk decile — 1 = lowest predicted risk, 10 = highest'));
  return chart;
}

function linkItem(label, url) {
  return el('li', null, url
    ? el('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, label, ' ↗')
    : el('span', { class: 'link-pending' }, `${label} — not published yet`));
}

export async function renderAbout(root, ctx) {
  const signal = ctx.signal;
  mount(root, el('div', { class: 'container' }, loadingBlock('Loading the model card…')));

  let meta;
  try {
    meta = await loadMeta();
  } catch (e) {
    if (e && (e.name === 'AbortError' || signal.aborted)) return;
    mount(root, el('div', { class: 'container' },
      el('h1', { class: 'sr-only' }, 'How Sponsor a Long-Stayer works'),
      errorState((e && e.message) || 'We couldn’t load the model card right now.',
        () => { renderAbout(root, ctx); })));
    return;
  }
  if (signal.aborted) return;

  const m = meta.metrics || {};
  const data = m.data || {};
  const v = m.validation || {};
  const dep = m.deployment || {};
  const cost = m.cost || {};
  const sc = cost.scenario || {};
  const paw = m.pawpularity || {};
  const rt = m.runtime || {};
  const ablation = m.ablation || [];
  const deciles = m.calibration_deciles || [];
  const slices = m.slices || [];
  const limitations = m.limitations || [];
  const topFeatures = m.top_features_gain_pct || [];
  const links = meta.links || {};
  const imageOnly = m.image_only_logistic_auc || {};
  const ex = m.reason_example || {};

  const hero = el('header', { class: 'about-hero' },
    el('p', { class: 'eyebrow' }, 'About the model & the money'),
    el('h1', null, 'How Sponsor a Long-Stayer works'),
    el('p', { class: 'lead' },
      'A ranked sponsor feed for pets most likely to wait 100+ days, a plain-language “why this pet” panel built from the model’s ' +
      'own explanations, and a triage queue for rescuers. Donors can put a simulated RM 10–500 behind a long-stayer, and the ledger ' +
      'shows exactly where that pledge sits until it is released.'),
    el('dl', { class: 'keyfigs' },
      keyfig('Rescuer-grouped AUC', Number(v.grouped_auc || 0).toFixed(4),
        `± ${Number(v.grouped_auc_sd || 0).toFixed(4)} sd · 5-fold × seeds ${(v.repeats || []).join('/')}`),
      keyfig('Lift over base', `+${Number(ablation.length ? ablation[ablation.length - 1].gain : 0).toFixed(4)}`,
        'shipped XGBoost vs base listing + rescuer'),
      keyfig('Top vs bottom decile',
        `${fmtPct(deciles.length ? deciles[deciles.length - 1].actual_pct : 0, 1)} vs ${fmtPct(deciles.length ? deciles[0].actual_pct : 0, 1)}`,
        'actual share that waited 100+ days'),
      keyfig('Serving footprint', `${dep.size_kb || 0} KB`,
        `${dep.n_trees || 0} trees · ${dep.latency_ms_per_1000 || 0} ms / 1,000 listings on CPU`)));

  /* ---------------------------------------------------------------- target */
  const topFeatureList = el('ol', { class: 'small' },
    topFeatures.slice(0, 6).map(([name, gain]) => el('li', null, el('code', null, name), ` — ${gain}% of gain`)));

  const sectionTarget = el('section', { class: 'about-section', 'aria-labelledby': 'about-target' },
    el('h2', { id: 'about-target' }, 'What the model predicts'),
    el('p', { class: 'section__sub' }, 'One target, four feature families, and a deliberately narrow claim.'),
    el('div', { class: 'about-grid about-grid--3' },
      el('div', { class: 'card info-card' },
        el('h3', null, 'Target: a long stay'),
        el('p', null,
          `A listing is a long-stayer when AdoptionSpeed = 4 — not adopted within 100 days of posting. In the `,
          `${Number(data.train_listings || 0).toLocaleString('en-US')} training listings from `,
          `${Number(data.train_rescuers || 0).toLocaleString('en-US')} rescuers, `,
          `${Number(data.n_long_stay || 0).toLocaleString('en-US')} (${Number(data.base_rate_pct || 0).toFixed(1)}%) are long-stayers.`),
        el('p', { class: 'small muted' },
          'Scores are ranked into four bands at out-of-fold quantile cutoffs: Critical (riskiest 10%), High (80th–90th percentile), ',
          'Watch (50th–80th) and Lower (safest half). The feed shows the riskiest first.')),
      el('div', { class: 'card info-card' },
        el('h3', null, `${data.features || 195} features, four families`),
        el('ul', null,
          el('li', null, el('strong', null, 'Listing facts'), ' — species, breed, age, size, health, fee, state, photos, plus engineered ratios and care-flag counts.'),
          el('li', null, el('strong', null, 'Rescuer profile'), ' — how many listings the rescuer has in the snapshot, their averages (age, fee, photo count, care flags), and this listing vs those averages.'),
          el('li', null, el('strong', null, 'Description text'), ' — length, Google NLP sentiment, TF-IDF SVD components, punctuation and keyword flags.'),
          el('li', null, el('strong', null, 'Photos'), ' — Vision scene labels, colours, EfficientNet-B0 first-photo embedding (PCA 32) and mean-of-up-to-4-photos embedding (PCA 32).')),
        el('p', { class: 'small muted' }, 'Largest contributors by total gain:'),
        topFeatureList),
      el('div', { class: 'card info-card' },
        el('h3', null, 'Serving & data boundary'),
        el('p', null,
          'The model is trained only on the competition’s historical training set. The feed ranks the ',
          `${Number(data.test_listings || 0).toLocaleString('en-US')} test listings, which are re-scored offline when the bundle is built — nothing is queried from the live PetFinder.my site or API.`),
        el('p', null,
          `At serving time the same XGBoost booster (${dep.n_trees || 0} trees, ${((Number(dep.size_kb) || 0) / 1024).toFixed(1)} MB) scores all ${data.features || 195} features from the frozen pipeline; fresh listings on `,
          el('a', { href: '/score' }, 'Try the model'),
          ' run an ONNX EfficientNet-B0 encoder on CPU for an uploaded photo (then discard it) and treat missing sentiment / Vision metadata as missing, exactly like training rows without JSON files. Per-score reasons are exact TreeSHAP contributions grouped into the four families.'),
        el('p', { class: 'small muted' },
          `Bundle ${m.bundle_version || ''} · ${data.photo_coverage_pct || 0}% of training listings have a photo.`))));

  /* ---------------------------------------------------------------- validation */
  const ablateRows = ablation.map((a) => [
    a.model,
    Number(a.auc).toFixed(4),
    Number(a.std).toFixed(4),
    a.gain === 0 ? '—' : `${a.gain > 0 ? '+' : '−'}${Math.abs(Number(a.gain)).toFixed(4)}`,
  ]);
  const ablationTable = dataTable({
    caption: 'Ablation — 5-fold cv grouped by RescuerID, 3 seeds (mean AUC)',
    headers: ['Model', 'Grouped AUC', 'sd', 'Gain vs base'],
    rows: ablateRows,
    highlightLast: true,
  });

  const sectionValidation = el('section', { class: 'about-section', 'aria-labelledby': 'about-validation' },
    el('h2', { id: 'about-validation' }, 'Honest validation: grouped by rescuer'),
    el('p', { class: 'section__sub' },
      'Listings from the same rescuer share outcomes and habits, so every fold holds out whole rescuers. A random split would leak them.'),
    el('div', { class: 'split' },
      ablationTable,
      el('div', { class: 'card info-card' },
        el('h3', null, 'Why the grouping matters'),
        el('ul', null,
          el('li', null,
            `Random-fold baseline: AUC ${Number(v.random_folds_base_auc || 0).toFixed(4)} — leaky, shown only as a reference.`),
          el('li', null,
            `Rescuer-grouped base: AUC ${Number(v.base_grouped_auc || 0).toFixed(4)} ± ${Number(v.base_grouped_auc_sd || 0).toFixed(4)}.`),
          el('li', null,
            `Same protocol, final model: AUC ${Number(v.grouped_auc || 0).toFixed(4)} ± ${Number(v.grouped_auc_sd || 0).toFixed(4)}.`),
          el('li', null,
            `Single grouped split reference: ${Number(v.single_split_grouped_ref_auc || 0).toFixed(4)}; local recompute of the shipped XGBoost OOF: ${Number(v.local_oof_recompute_auc || 0).toFixed(4)} (Kaggle notebook reference: ${Number(v.notebook_grouped_auc || 0).toFixed(4)} ± ${Number(v.notebook_grouped_auc_sd || 0).toFixed(4)}).`),
          el('li', null,
            `Baselines: age only ${Number(v.age_only_auc || 0).toFixed(4)}; photos features only ${Number(v.photos_only_auc || 0).toFixed(4)}; image-only logistic regression ${Number(imageOnly.auc || 0).toFixed(4)}.`)),
        el('p', { class: 'small muted' },
          'Not every idea helped: description sentiment (gain −0.0001) and TF-IDF text features (gain −0.0042) were within noise, ' +
          'so the shipped model keeps them as weak auxiliary features. The headline lift comes from the first-photo embedding (+0.0160), ' +
          'rescuer profile + engineered features + mean4 photo embedding + XGBoost (+0.0181).'))));

  /* ---------------------------------------------------------------- calibration */
  const calibrationTable = dataTable({
    caption: 'Calibration by risk decile (out-of-fold, 14,993 training listings)',
    headers: ['Decile', 'Listings', 'Actual long-stay %', 'Mean predicted %'],
    rows: deciles.map((d) => [
      String(d.decile),
      Number(d.listings || 0).toLocaleString('en-US'),
      fmtPct(d.actual_pct, 1),
      fmtPct(d.predicted_pct, 1),
    ]),
  });

  const sectionCalibration = el('section', { class: 'about-section', 'aria-labelledby': 'about-calibration' },
    el('h2', { id: 'about-calibration' }, 'Calibration: do the percentages mean anything?'),
    el('p', { class: 'section__sub' },
      'Each bar compares the share of listings that really waited 100+ days with the model’s average predicted probability in that decile.'),
    el('div', { class: 'split' },
      el('div', { class: 'card cal-card' },
        el('h3', null, 'Actual vs predicted long-stay rate'),
        el('div', { class: 'cal-legend' },
          el('span', null, el('span', { class: 'cal-swatch cal-swatch--actual', 'aria-hidden': 'true' }), 'Actual share'),
          el('span', null, el('span', { class: 'cal-swatch cal-swatch--pred', 'aria-hidden': 'true' }), 'Mean predicted')),
        calibrationChart(deciles),
        el('details', null,
          el('summary', null, 'Show the calibration numbers as a table'),
          calibrationTable)),
      el('div', { class: 'card info-card' },
        el('h3', null, 'Reading the deciles'),
        el('p', null,
          `The ordering is strong: the bottom decile actually had a ${fmtPct(deciles[0] && deciles[0].actual_pct, 1)} long-stay rate `,
          `while the top decile reached ${fmtPct(deciles[deciles.length - 1] && deciles[deciles.length - 1].actual_pct, 1)}.`),
        el('p', null,
          'The middle of the scale is close to honest. Lower deciles are slightly over-predicted ',
          '(for example 2.6% predicted vs 1.5% actual in decile 1), while the higher deciles are a little under-predicted ',
          '(40.1% vs 43.0% in decile 8, 52.7% vs 55.4% in decile 9).'),
        el('p', null,
          'That is why the product talks about a ranking and a band rather than treating the percentage as a promise. ',
          'A band rate is the historical out-of-fold rate for that band — useful context, not a guarantee.'))));

  /* ---------------------------------------------------------------- slices */
  const sectionSlices = el('section', { class: 'about-section', 'aria-labelledby': 'about-slices' },
    el('h2', { id: 'about-slices' }, 'Slices: where the model is weaker'),
    el('p', { class: 'section__sub' },
      'Out-of-fold AUC and long-stay rate for groups we checked. No slice is used to deny a pet visibility or to set a different price.'),
    dataTable({
      caption: 'Performance by slice (rescuer-grouped out-of-fold)',
      headers: ['Group', 'Listings', 'Long-stay rate', 'AUC'],
      rows: slices.map((s) => [
        s.group,
        Number(s.listings || 0).toLocaleString('en-US'),
        fmtPct(s.long_stay_rate_pct, 1),
        Number(s.auc).toFixed(3),
      ]),
    }),
    el('p', { class: 'small muted' },
      'The weakest slices are single-listing rescuers (AUC ',
      `${Number((slices.find((s) => /single|1 listing/i.test(s.group)) || {}).auc || 0.752).toFixed(3)}) and listings without a photo (`,
      `${Number((slices.find((s) => /no photo/i.test(s.group)) || {}).auc || 0.716).toFixed(3)}). `,
      'Listing age and rescuer load are the strongest signals, so a rescuer with one listing has less context to lean on.'));

  /* ---------------------------------------------------------------- pawpularity */
  const sectionPaw = el('section', { class: 'about-section', 'aria-labelledby': 'about-pawpularity' },
    el('h2', { id: 'about-pawpularity' }, 'A second dataset: Pawpularity'),
    el('p', { class: 'section__sub' },
      `We also checked what the photo embeddings know about photo appeal on the ${Number(data.pawpularity_photos || 0).toLocaleString('en-US')} Pawpularity photos.`),
    el('div', { class: 'about-grid' },
      el('div', { class: 'card info-card' },
        el('h3', null, 'Photo appeal is only partly in the pixels'),
        el('dl', { class: 'keyfigs' },
          keyfig('Predict-the-mean RMSE', Number(paw.predict_mean_rmse || 0).toFixed(2), 'baseline on the 0–100 Pawpularity score'),
          keyfig('Flags-only ridge', Number(paw.flags_ridge_rmse || 0).toFixed(2), `RMSE · correlation ${Number(paw.flags_ridge_corr || 0).toFixed(2)}`),
          keyfig('Embedding ridge', Number(paw.embedding_ridge_rmse || 0).toFixed(2), `RMSE · correlation ${Number(paw.embedding_ridge_corr || 0).toFixed(2)}`),
          keyfig('Best single flag', `|r| ${Number(paw.flags_best_abs_r || 0).toFixed(3)}`, 'none of the metadata flags predicts appeal alone'))),
      el('div', { class: 'card info-card' },
        el('h3', null, 'What we took from it, and what we did not'),
        el('p', null,
          `The EfficientNet embedding carries a real but modest signal for photo appeal: ridge regression on the embedding beats predicting the mean ` +
          `(${Number(paw.embedding_ridge_rmse || 0).toFixed(2)} vs ${Number(paw.predict_mean_rmse || 0).toFixed(2)} RMSE, r = ${Number(paw.embedding_ridge_corr || 0).toFixed(2)}).`),
        el('p', null,
          'The hand-crafted flags were no better than noise on their own, and image-only logistic regression for long-stay reaches only ',
          `AUC ${Number(imageOnly.auc || 0).toFixed(4)}. So the photo is a useful addition to listing and rescuer facts — not a standalone score.`),
        el('p', { class: 'small muted' },
          'We do not show a “pawpularity” score in the product: the sponsor feed ranks long-stay risk, which is what the data actually lets us validate.'))));

  /* ---------------------------------------------------------------- money & cost */
  const hostUsd = (cost.hosting_usd_month || [0, 0]);
  const totalUsd = (cost.total_usd_month || [0, 0]);
  const scenario = sc || {};
  const sectionMoney = el('section', { class: 'about-section', 'aria-labelledby': 'about-money' },
    el('h2', { id: 'about-money' }, 'Operating cost & where the money goes'),
    el('p', { class: 'section__sub' },
      'Illustrative planning numbers from the shipped bundle, not audited financials. USD is converted at roughly RM 4.70 for comparison.'),
    el('div', { class: 'about-grid about-grid--3' },
      el('div', { class: 'card info-card' },
        el('h3', null, 'Who pays, and how money reaches rescues'),
        el('ul', null,
          el('li', null, el('strong', null, 'Donors'), ' sponsor one pet: one-time or monthly, RM 10–500 per payment under a RM 500 monthly cap per pet (quick tiers RM 10/25/50 one-time, RM 10/25 monthly; monthly records the first payment only).'),
          el('li', null, el('strong', null, 'Mock corporate sponsors'), ' — three invented brands with capped monthly pools — match pledges into the same ledger.'),
          el('li', null, el('strong', null, 'Money flow in this demo'), ': simulated checkout → pledge recorded as allocated → rescuer sees it in the triage queue → the rescuer posts an update → allocated pledges become released (simulated payout, and the receipt timeline updates). The admin can refund only while a pledge is allocated.'),
          el('li', null, el('strong', null, 'What is simulated'), ': a Stripe-style test-mode gateway (test card 4242…, declines and insufficient-funds cases supported), brand pools, payouts and refunds. No real keys, charges or payouts. In production the ledger would hand off to PetFinder.my’s existing disbursement process.')),
        el('p', { class: 'small muted' },
          `Hosting USD ${hostUsd[0]}–${hostUsd[1]}/month (≈ RM ${Math.round(hostUsd[0] * 4.7)}–${Math.round(hostUsd[1] * 4.7)}).`)),
      el('div', { class: 'card info-card' },
        el('h3', null, 'Cost at 1,000 active users'),
        el('dl', { class: 'keyfigs' },
          keyfig('Monthly hosting', `USD ${hostUsd[0]}–${hostUsd[1]}`, 'one small container + domain'),
          keyfig('Monthly inference', `USD ${Number(cost.inference_usd_month || 0).toFixed(2)}`, 'runs on the same CPU container'),
          keyfig('Total', `USD ${totalUsd[0]}–${totalUsd[1]}`, 'about USD 0.01 per active user per month'),
          keyfig('Compute per 1,000 users', `${Number(dep.monthly_cpu_sec_per_1000_users || 0)} s CPU/month`, `${dep.monthly_scorings_per_1000_users || 20000} scorings at ${dep.latency_ms_per_1000 || 17.6} ms / 1,000`)),
        el('p', { class: 'small muted' },
          `The XGBoost booster is ${dep.size_kb || 2036} KB; the ONNX photo encoder adds about 16 MB and only runs when a fresh listing includes a photo. The feed itself already has cached scores, so it costs a SQLite query.`)),
      el('div', { class: 'card info-card' },
        el('h3', null, `Raised at 1,000 active users`),
        el('p', null,
          `Assumptions: ${Number(scenario.active_users || 1000).toLocaleString('en-US')} active users, `,
          `${scenario.conversion_pct || 5}% monthly conversion, average pledge RM ${scenario.avg_pledge_rm || 25}.`),
        el('dl', { class: 'keyfigs' },
          keyfig('Gross pledges / month', fmtRM((scenario.gross_rm_month || 0) * 100), '50 pledges at RM 25'),
          keyfig('Processing fees', `− ${fmtRM((scenario.processing_fees_rm_month || 0) * 100)}`, 'about 7% blended card fees (illustrative)'),
          keyfig('Hosting', `− ${fmtRM((scenario.hosting_rm_month || 0) * 100)}`, 'server + domain, in RM'),
          keyfig('Net to rescues / month', fmtRM((scenario.net_to_rescues_rm_month || 0) * 100), 'more than 20× the hosting cost')),
        el('p', { class: 'small muted' },
          `At the same assumptions the total monthly cost per active user is about USD ${Number(cost.per_1000_active_users_usd_month || 0.01).toFixed(2)} — roughly 0.01% of the average pledge.`))));

  /* ---------------------------------------------------------------- limitations & links */
  const sectionLimits = el('section', { class: 'about-section', 'aria-labelledby': 'about-limits' },
    el('h2', { id: 'about-limits' }, 'Limitations, privacy & responsible use'),
    el('div', { class: 'about-grid' },
      el('div', { class: 'card info-card' },
        el('h3', null, 'What we are careful not to claim'),
        el('ul', null, limitations.map((t) => el('li', null, t))),
        el('p', { class: 'small muted' },
          `Example: ${ex.pet_id || 'a catalog pet'} scores ${fmtPct(ex.risk_pct, 1)} with reasons drawn from the model, not from a human story about the pet. `,
          'A high score means “similar listings waited longer”, never “unadoptable”.')),
      el('div', { class: 'card info-card' },
        el('h3', null, 'Privacy & abuse controls in the demo'),
        el('ul', null,
          el('li', null, 'Card numbers and CVCs are validated and then discarded; only the last four digits are kept with the receipt.'),
          el('li', null, 'Request IPs are hashed with a secret salt before storage; raw addresses are never written to the database.'),
          el('li', null, 'Checkout is protected by idempotency keys, a short arithmetic challenge, a honeypot field, per-IP and per-email velocity limits, and an automatic pause after three declines in ten minutes.'),
          el('li', null, 'Fresh-listing photos are decoded in memory, embedded and discarded; a demo upload is never written to disk.'),
          el('li', null, 'Donor emails are format-checked only — the demo sends no mail. A production build would verify email and send a one-time receipt link.')))));

  const runtimeLine = rt && rt.notebook_compute
    ? `Encoding ran on a ${rt.notebook_compute} in the attached notebook: ${Number(rt.adoption_photos || 0).toLocaleString('en-US')} first photos in ` +
      `${rt.adoption_photos_sec || 0} s and ${Number(rt.pawpularity_photos || 0).toLocaleString('en-US')} Pawpularity photos in ${rt.pawpularity_photos_sec || 0} s.`
    : '';

  const sectionLinks = el('section', { class: 'about-section', 'aria-labelledby': 'about-links' },
    el('h2', { id: 'about-links' }, 'Project links & evidence'),
    el('div', { class: 'card info-card' },
      el('ul', { class: 'link-list' },
        linkItem('Kaggle notebook — model training, grouped validation and ablation', links.notebook),
        linkItem('GitHub repository — app, serving bundle build and tests', links.repo),
        linkItem('3-minute demo video', links.video),
        el('li', null, el('a', { href: '/score' }, 'Try the model on a fresh listing →')),
        el('li', null, el('a', { href: '/sponsors' }, 'Simulate a mock sponsor match →')),
        el('li', null, el('a', { href: '/rescuer/login' }, 'Open a demo rescuer or admin account →'))),
      el('p', { class: 'small muted' },
        `Bundle ${m.bundle_version || ''} · model sha256 ${String(meta.model_sha256 || '').slice(0, 16)}… · ${runtimeLine}`)));

  const page = el('div', { class: 'container' },
    hero, sectionTarget, sectionValidation, sectionCalibration, sectionSlices, sectionPaw, sectionMoney, sectionLimits, sectionLinks);

  mount(root, page);
  void api;
}
