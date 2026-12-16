import { api, ApiError } from '../api.js';
import { loadMeta } from '../session.js';
import {
  el, mount, loadingBlock, errorState, bandPill, photoBox, progressBar, fmtRM, parseRMToCents,
  field, setFieldError, clearFormErrors, showErrorSummary, showFieldErrors, toast,
} from '../dom.js';
import { ageText } from '../components.js';

const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$/;

const FIELD_MAP = {
  amount_cents: { id: 'amount', label: 'Amount' },
  cadence: { id: 'cadence-one_time', label: 'Cadence' },
  donor_name: { id: 'donor-name', label: 'Your name' },
  donor_email: { id: 'donor-email', label: 'Email' },
  donor_message: { id: 'donor-message', label: 'Message' },
  'card.name': { id: 'card-name', label: 'Name on card' },
  'card.number': { id: 'card-number', label: 'Card number' },
  'card.exp': { id: 'card-exp', label: 'Expiry' },
  'card.cvc': { id: 'card-cvc', label: 'CVC' },
  challenge_answer: { id: 'challenge-answer', label: 'Security answer' },
};

function newKey() {
  const c = window.crypto;
  if (c && typeof c.randomUUID === 'function') return `chk-${c.randomUUID()}`;
  return `chk-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
}

function futureExp() {
  const year = (new Date().getFullYear() + 3) % 100;
  return `12/${String(year).padStart(2, '0')}`;
}

function luhnValid(digits) {
  let sum = 0;
  let dbl = false;
  for (let i = digits.length - 1; i >= 0; i -= 1) {
    let n = digits.charCodeAt(i) - 48;
    if (n < 0 || n > 9) return false;
    if (dbl) { n *= 2; if (n > 9) n -= 9; }
    sum += n;
    dbl = !dbl;
  }
  return digits.length > 0 && sum % 10 === 0;
}

function expiryValid(text) {
  const m = String(text || '').trim().match(/^(0[1-9]|1[0-2])\s*\/\s*(\d{2}|\d{4})$/);
  if (!m) return false;
  const month = Number(m[1]);
  let year = Number(m[2]);
  if (m[2].length === 2) year += 2000;
  const now = new Date();
  // Valid through the last day of the expiry month.
  const expEnd = new Date(year, month, 1, 0, 0, 0);
  return expEnd > now;
}

function petPaused(cardTitle, message) {
  return el('div', { class: 'card card--pad' },
    el('div', { class: 'paused-panel', role: 'status' },
      el('h2', null, cardTitle),
      el('p', null, message)));
}

export async function renderCheckout(root, ctx, petId) {
  const signal = ctx.signal;
  mount(root, el('div', { class: 'container' }, loadingBlock('Preparing the simulated checkout…')));
  let pet;
  let meta;
  let challenge;
  try {
    [pet, meta, challenge] = await Promise.all([
      api(`/api/pets/${encodeURIComponent(petId)}`, { signal }),
      loadMeta(),
      api('/api/challenge', { signal }),
    ]);
  } catch (e) {
    if (e && (e.name === 'AbortError' || signal.aborted)) return;
    if (e instanceof ApiError && (e.status === 404 || e.code === 'pet_not_found')) {
      mount(root, el('div', { class: 'container' },
        el('div', { class: 'notfound' },
          el('p', { class: 'notfound__code' }, '404 · pet not found'),
          el('h1', null, 'We couldn’t find that pet to sponsor'),
          el('p', { class: 'lead' }, 'That listing isn’t in the 600-pet demo catalog, so there is nothing to check out.'),
          el('p', null, el('a', { class: 'btn btn--primary', href: '/' }, 'Back to the ranked feed')))));
      return;
    }
    mount(root, el('div', { class: 'container' },
      el('h1', { class: 'sr-only' }, 'Could not open checkout'),
      errorState(e && e.message ? e.message : 'We couldn’t prepare checkout right now.',
        () => { renderCheckout(root, ctx, petId); })));
    return;
  }
  if (signal.aborted) return;

  const name = pet.display_name || (pet.species === 'cat' ? 'Unnamed cat' : 'Unnamed dog');
  const cap = Number(pet.cap_cents) || 0;
  const pledged = Number(pet.pledged_cents) || 0;
  const minAmount = Number(meta.min_amount_cents) || 1000;
  const maxAmount = Number(meta.max_amount_cents) || 50000;
  const state = { remaining: Math.max(0, cap - pledged) };

  const params = new URLSearchParams(window.location.search);
  const reqAmount = parseRMToCents(params.get('amount') || '');
  const reqCadence = (params.get('cadence') || '').toLowerCase() === 'monthly' ? 'monthly' : 'one_time';
  const wantsCustom = params.get('custom') === '1';

  const breadcrumbs = el('nav', { class: 'breadcrumbs', 'aria-label': 'Breadcrumb' },
    el('a', { href: '/' }, 'Sponsor feed'),
    el('span', { 'aria-hidden': 'true' }, '/'),
    el('a', { href: `/pet/${encodeURIComponent(pet.id)}` }, name),
    el('span', { 'aria-hidden': 'true' }, '/'),
    el('span', { 'aria-current': 'page' }, 'Checkout'));

  if (pet.availability !== 'available' || state.remaining < minAmount) {
    const paused = pet.availability !== 'available'
      ? ['Sponsorship paused', `This pet is marked ${pet.availability === 'reserved' ? 'reserved' : 'on medical hold'}, so checkout is closed. You can still read the score and updates on the pet page.`]
      : ['This pet’s cap is full this month', state.remaining <= 0
        ? `${name} has reached the ${fmtRM(cap)} community cap for ${pet.month_label}. Sponsorship reopens next month — try another long-stayer in the meantime.`
        : `Only ${fmtRM(state.remaining)} is still open under this pet’s monthly cap, below the ${fmtRM(minAmount)} minimum.`];
    mount(root, el('div', { class: 'container pet-page' },
      breadcrumbs,
      el('header', { class: 'page-head' },
        el('p', { class: 'eyebrow' }, 'Simulated checkout'),
        el('h1', null, `Sponsor ${name}`)),
      petPaused(paused[0], paused[1]),
      el('p', { class: 'form-actions' },
        el('a', { class: 'btn btn--secondary', href: `/pet/${encodeURIComponent(pet.id)}` }, 'Back to the pet page'),
        el('a', { class: 'btn btn--primary', href: '/?band=critical' }, 'See other long-stayers'))));
    return;
  }

  let initialCents = Number.isFinite(reqAmount) && reqAmount >= minAmount && reqAmount <= maxAmount ? reqAmount : 2500;
  if (initialCents > state.remaining) initialCents = Math.floor(state.remaining / 100) * 100 >= minAmount ? Math.floor(state.remaining / 100) * 100 : state.remaining;
  if (initialCents < minAmount) initialCents = minAmount;
  let idempotencyKey = newKey();
  let pending = false;
  let blocked = false;
  let challengeToken = challenge.token;
  let challengeTimer = null;

  /* ------------------------------------------------------------------ form controls */
  const amountInput = el('input', {
    type: 'text', id: 'amount', name: 'amount', inputmode: 'decimal', autocomplete: 'off', maxlength: '9',
    value: centsToInput(initialCents), 'aria-describedby': 'amount-hint amount-error',
  });

  const radioOne = el('input', { type: 'radio', name: 'cadence', id: 'cadence-one_time', value: 'one_time', checked: reqCadence === 'one_time' });
  const radioMonthly = el('input', { type: 'radio', name: 'cadence', id: 'cadence-monthly', value: 'monthly', checked: reqCadence === 'monthly' });

  const donorName = el('input', { type: 'text', id: 'donor-name', name: 'name', autocomplete: 'name', maxlength: '80' });
  const donorEmail = el('input', { type: 'email', id: 'donor-email', name: 'email', autocomplete: 'email', inputmode: 'email', maxlength: '254', spellcheck: 'false' });
  const donorMessage = el('textarea', { id: 'donor-message', name: 'message', maxlength: '280', rows: '3', 'aria-describedby': 'donor-message-hint donor-message-error' });

  const cardName = el('input', { type: 'text', id: 'card-name', name: 'cc-name', autocomplete: 'cc-name', maxlength: '80' });
  const cardNumber = el('input', { type: 'text', id: 'card-number', name: 'cc-number', autocomplete: 'cc-number', inputmode: 'numeric', maxlength: '23', placeholder: '4242 4242 4242 4242' });
  const cardExp = el('input', { type: 'text', id: 'card-exp', name: 'cc-exp', autocomplete: 'cc-exp', inputmode: 'numeric', maxlength: '7', placeholder: 'MM/YY' });
  const cardCvc = el('input', { type: 'text', id: 'card-cvc', name: 'cc-csc', autocomplete: 'cc-csc', inputmode: 'numeric', maxlength: '4', placeholder: '123' });
  const challengeAnswer = el('input', { type: 'text', id: 'challenge-answer', name: 'challenge', inputmode: 'numeric', autocomplete: 'off', maxlength: '4', 'aria-describedby': 'challenge-answer-hint challenge-answer-error' });
  const hpInput = el('input', { type: 'text', id: 'website', name: 'website', tabindex: '-1', autocomplete: 'off' });

  const presetButtons = [];
  for (const cents of [1000, 2500, 5000, 10000]) {
    if (cents > state.remaining) continue;
    const b = el('button', { type: 'button', class: 'btn btn--secondary btn--small', 'data-cents': String(cents) }, fmtRM(cents));
    b.addEventListener('click', () => {
      amountInput.value = centsToInput(cents);
      syncFromInputs();
      validateField('amount', { force: true });
      amountInput.focus();
    });
    presetButtons.push(b);
  }

  function testCardButton(label, number) {
    const b = el('button', { type: 'button', class: 'btn btn--secondary btn--small' }, label);
    b.addEventListener('click', () => {
      cardNumber.value = number;
      cardExp.value = futureExp();
      cardCvc.value = '123';
      if (!cardName.value.trim() && donorName.value.trim()) cardName.value = donorName.value.trim();
      setFieldError(cardNumber, '');
      setFieldError(cardExp, '');
      setFieldError(cardCvc, '');
      toast(`Filled the ${label.toLowerCase()}.`);
      cardName.focus();
    });
    return b;
  }

  const challengePrompt = el('span', { id: 'challenge-prompt', 'aria-live': 'polite' }, challenge.prompt);
  const challengeRefresh = el('button', { type: 'button', class: 'btn btn--secondary btn--small', id: 'challenge-refresh' }, 'New question');
  challengeRefresh.addEventListener('click', async () => {
    challengeRefresh.disabled = true;
    challengeRefresh.setAttribute('aria-disabled', 'true');
    try {
      const fresh = await api('/api/challenge', { signal });
      challengeToken = fresh.token;
      challengePrompt.textContent = fresh.prompt;
      challengeAnswer.value = '';
      setFieldError(challengeAnswer, '');
      challengeAnswer.focus();
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      showInlineProblem('We couldn’t fetch a new security question. Check your connection and try again.');
    } finally {
      challengeRefresh.disabled = false;
      challengeRefresh.removeAttribute('aria-disabled');
    }
  });

  function centsToInput(cents) {
    return cents % 100 === 0 ? String(cents / 100) : (cents / 100).toFixed(2);
  }

  /* ------------------------------------------------------------------ sections */
  const cadenceField = el('fieldset', { class: 'field field--full' },
    el('legend', { class: 'field__label' }, 'Cadence'),
    el('div', { class: 'radio-row' },
      el('label', { class: 'choice' }, radioOne, el('span', null, 'One-time')),
      el('label', { class: 'choice' }, radioMonthly, el('span', null, 'Monthly'))),
    el('p', { class: 'field__hint', id: 'cadence-one_time-hint' }, 'Monthly is a simulated recurring pledge of the same amount; the demo records the first payment only.'),
    el('p', { class: 'field__error', id: 'cadence-one_time-error', hidden: true }));

  const amountField = field({
    id: 'amount', label: 'Amount (RM)', control: amountInput,
    hint: `RM ${minAmount / 100} to ${fmtRM(maxAmount)} per payment, and no more than what is left of this pet’s ${fmtRM(cap)} monthly cap.`,
  });
  const presetsRow = presetButtons.length
    ? el('div', { class: 'test-card-row', role: 'group', 'aria-label': 'Preset amounts' },
      el('span', { class: 'small muted' }, 'Quick amounts:'), presetButtons)
    : null;

  const sectionAmount = el('section', { class: 'card form-section', 'aria-labelledby': 'sec-amount' },
    el('div', { class: 'form-section__head' },
      el('span', { class: 'form-section__num', 'aria-hidden': 'true' }, '1'),
      el('h2', { class: 'form-section__title', id: 'sec-amount' }, 'Amount & cadence')),
    el('div', { class: 'form-grid' }, cadenceField, amountField, presetsRow));

  const sectionDonor = el('section', { class: 'card form-section', 'aria-labelledby': 'sec-donor' },
    el('div', { class: 'form-section__head' },
      el('span', { class: 'form-section__num', 'aria-hidden': 'true' }, '2'),
      el('h2', { class: 'form-section__title', id: 'sec-donor' }, 'Your details')),
    el('div', { class: 'form-grid form-grid--two' },
      field({ id: 'donor-name', label: 'Your name', control: donorName, required: true, hint: 'Shown on the receipt and with your message to the rescuer.' }),
      field({ id: 'donor-email', label: 'Email for the receipt', control: donorEmail, required: true, hint: 'Only shown masked on the receipt. Nothing is emailed in this demo.' }),
      field({ id: 'donor-message', label: 'Message to the rescuer', control: donorMessage, optional: true, className: 'field--full', hint: 'Up to 280 characters. Shown on the pet’s page and receipt as example activity.' })));

  const sectionCard = el('section', { class: 'card form-section', 'aria-labelledby': 'sec-card' },
    el('div', { class: 'form-section__head' },
      el('span', { class: 'form-section__num', 'aria-hidden': 'true' }, '3'),
      el('h2', { class: 'form-section__title', id: 'sec-card' }, 'Simulated card')),
    el('div', { class: 'notice notice--sim', role: 'note' },
      el('p', null, el('strong', null, 'Simulated checkout. '),
        'Use a test card — no real charge is made, no card number or CVC is stored. Only the last four digits are kept with the receipt.')),
    el('div', { class: 'test-card-row', role: 'group', 'aria-label': 'Fill a test card' },
      el('span', { class: 'small muted' }, 'Test cards:'),
      testCardButton('Approved test card', '4242 4242 4242 4242'),
      testCardButton('Declined test card', '4000 0000 0000 0002'),
      testCardButton('Insufficient-funds card', '4000 0000 0000 9995')),
    el('div', { class: 'form-grid form-grid--two' },
      field({ id: 'card-name', label: 'Name on card', control: cardName, required: true, className: 'field--full', hint: 'For the simulated card. Any name works.' }),
      field({
        id: 'card-number', label: 'Card number', control: cardNumber, required: true, className: 'field--full',
        hint: 'Approved: 4242 4242 4242 4242 · Declined: 4000 0000 0000 0002 · Insufficient funds: 4000 0000 0000 9995. Any other card that passes the Luhn check is approved.',
      }),
      field({ id: 'card-exp', label: 'Expiry', control: cardExp, required: true, hint: 'MM/YY, in the future.' }),
      field({ id: 'card-cvc', label: 'CVC', control: cardCvc, required: true, hint: '3 digits (4 for some cards).' })));

  const sectionChallenge = el('section', { class: 'card form-section', 'aria-labelledby': 'sec-security' },
    el('div', { class: 'form-section__head' },
      el('span', { class: 'form-section__num', 'aria-hidden': 'true' }, '4'),
      el('h2', { class: 'form-section__title', id: 'sec-security' }, 'Security check')),
    el('div', { class: 'form-grid' },
      el('div', { class: 'field field--full' },
        el('label', { class: 'field__label', for: 'challenge-answer' }, 'Security question: ', challengePrompt),
        el('p', { class: 'field__hint', id: 'challenge-answer-hint' }, 'Type the number that answers the sum. It makes scripted checkout attempts harder.'),
        el('div', { class: 'test-card-row' }, challengeAnswer, challengeRefresh),
        el('p', { class: 'field__error', id: 'challenge-answer-error', hidden: true })),
      el('div', { class: 'hp field--full', 'aria-hidden': 'true' },
        el('label', { for: 'website' }, 'Leave this field empty'), hpInput)));

  const payBtn = el('button', { type: 'submit', id: 'pay-btn', class: 'btn btn--primary btn--large' }, `Sponsor ${name}`);
  const payNote = el('span', { class: 'form-note', id: 'pay-note' }, 'Simulated — no real charge. You’ll get a demo receipt with a tracking timeline.');
  const actionsRow = el('div', { class: 'form-actions' }, payBtn, payNote);

  const form = el('form', { id: 'checkout-form', novalidate: true, 'aria-label': 'Simulated sponsorship checkout' });
  form.append(sectionAmount, sectionDonor, sectionCard, sectionChallenge, actionsRow);

  /* ------------------------------------------------------------------ summary */
  const summaryAmount = el('strong', null, '—');
  const summaryCadence = el('strong', null, '—');
  const summaryTotal = el('strong', null, '—');
  const summaryCapText = el('p', { class: 'summary-note', id: 'summary-cap' }, '');
  const summaryCapBar = el('div', { id: 'summary-progress' });
  const summaryPet = el('div', { class: 'summary-pet' },
    photoBox(pet, { kind: 'thumb' }),
    el('div', null,
      el('p', { class: 'summary-pet__name' }, name),
      el('p', { class: 'summary-pet__meta' }, `${pet.species === 'cat' ? 'Cat' : 'Dog'} · ${ageText(pet.age_months)}${pet.state_name ? ` · ${pet.state_name}` : ''} · ${pet.rescuer.display_name}`),
      bandPill(pet.band, pet.risk_pct)));
  const summary = el('aside', { class: 'card summary-card', 'aria-label': 'Order summary' },
    el('p', { class: 'eyebrow' }, 'Order summary'),
    summaryPet,
    el('div', { class: 'summary-lines' },
      el('div', { class: 'summary-line' }, el('span', null, 'Cadence'), summaryCadence),
      el('div', { class: 'summary-line' }, el('span', null, 'Amount per payment'), summaryAmount),
      el('div', { class: 'summary-line' }, el('span', null, 'Community cap this month'), el('span', { class: 'small muted', id: 'summary-cap-short' }, '')),
      summaryCapBar,
      summaryCapText,
      el('div', { class: 'summary-line summary-line--total' }, el('span', null, 'Simulated total'), summaryTotal)),
    el('p', { class: 'summary-note' },
      'No real money moves. Card details are never stored; only the last four digits stay with the receipt. ',
      'Allocated pledges sit with the rescuer until they post an update, which marks them released (simulated payout).'),
    el('p', { class: 'summary-note' },
      el('a', { href: `/pet/${encodeURIComponent(pet.id)}` }, `Back to ${name}’s page`)));

  const page = el('div', { class: 'container' },
    breadcrumbs,
    el('header', { class: 'page-head' },
      el('p', { class: 'eyebrow' }, 'Simulated checkout'),
      el('h1', null, `Sponsor ${name}`),
      el('p', { class: 'lead' }, 'Your simulated pledge is allocated to the pet’s verified rescuer right away. Posting an update on the pet releases it (simulated payout).')),
    el('div', { class: 'checkout-layout' }, form, summary));
  mount(root, page);

  /* ------------------------------------------------------------------ summary + validation helpers */
  function currentCadence() {
    return radioMonthly.checked ? 'monthly' : 'one_time';
  }

  function currentAmountCents() {
    return parseRMToCents(amountInput.value);
  }

  function syncFromInputs() {
    const cents = currentAmountCents();
    const valid = Number.isFinite(cents) && cents >= minAmount && cents <= maxAmount;
    const cadence = currentCadence();
    summaryCadence.textContent = cadence === 'monthly' ? 'Monthly' : 'One-time';
    summaryAmount.textContent = valid ? fmtRM(cents) : 'Enter an amount';
    summaryTotal.textContent = valid ? (cadence === 'monthly' ? `${fmtRM(cents)} / month` : fmtRM(cents)) : '—';
    if (!pending) {
      payBtn.textContent = valid ? `Sponsor ${name} · ${fmtRM(cents)}${cadence === 'monthly' ? ' / month' : ''}` : `Sponsor ${name}`;
    }
    const shortText = `${fmtRM(pledged)} of ${fmtRM(cap)} pledged`;
    const capShort = document.getElementById('summary-cap-short');
    if (capShort) capShort.textContent = shortText;
    summaryCapText.textContent = `Pledges this month: ${fmtRM(pledged)} of ${fmtRM(cap)}. ${fmtRM(state.remaining)} still open for this pet.`;
    mount(summaryCapBar, progressBar(pledged, cap, `${fmtRM(pledged)} of ${fmtRM(cap)} community cap pledged`));
  }

  function localError(key) {
    switch (key) {
      case 'amount': {
        const raw = amountInput.value.trim();
        if (!raw) return 'Enter an amount in RM, like 25.';
        const cents = parseRMToCents(raw);
        if (!Number.isFinite(cents) || cents <= 0) return 'Enter an amount in RM using numbers only, like 25 or 25.50.';
        if (cents < minAmount) return `The minimum sponsorship is ${fmtRM(minAmount)}.`;
        if (cents > maxAmount) return `The maximum for one pledge is ${fmtRM(maxAmount)}.`;
        if (cents > state.remaining) return `Only ${fmtRM(state.remaining)} of this month’s cap is still open for this pet. Lower the amount, or sponsor another long-stayer.`;
        return '';
      }
      case 'cadence':
        return ['one_time', 'monthly'].includes(currentCadence()) ? '' : 'Choose one-time or monthly.';
      case 'donor-name': {
        const v = donorName.value.trim();
        if (v.length < 2) return 'Enter the name for the receipt (at least 2 characters).';
        if (v.length > 80) return 'Keep the name under 80 characters.';
        return '';
      }
      case 'donor-email': {
        const v = donorEmail.value.trim();
        if (!v) return 'Enter an email address for the receipt.';
        if (v.length > 254 || !EMAIL_RE.test(v)) return 'Enter an email address in the correct format, like name@example.com.';
        return '';
      }
      case 'donor-message':
        return donorMessage.value.length > 280 ? 'Keep the message under 280 characters.' : '';
      case 'card-name': {
        const v = cardName.value.trim();
        if (v.length < 2) return 'Enter the name shown on the card (at least 2 characters).';
        if (v.length > 80) return 'Keep the name under 80 characters.';
        return '';
      }
      case 'card-number': {
        const digits = cardNumber.value.replace(/\D/g, '');
        if (!digits) return 'Enter a test card number.';
        if (digits.length < 12 || digits.length > 19 || !luhnValid(digits)) return 'Enter a test card number that passes the Luhn check, like 4242 4242 4242 4242.';
        return '';
      }
      case 'card-exp':
        if (!cardExp.value.trim()) return 'Enter the expiry date as MM/YY.';
        if (!expiryValid(cardExp.value)) return 'Enter a future expiry date as MM/YY, like 12/30.';
        return '';
      case 'card-cvc':
        if (!/^\d{3,4}$/.test(cardCvc.value.trim())) return 'Enter the 3-digit CVC (4 digits for some cards).';
        return '';
      case 'challenge-answer': {
        const v = challengeAnswer.value.trim();
        if (!v) return 'Answer the security question to continue.';
        if (!/^[+-]?\d+$/.test(v)) return 'Enter the answer as a whole number.';
        return '';
      }
      default:
        return '';
    }
  }

  const INPUTS = {
    amount: amountInput,
    'donor-name': donorName,
    'donor-email': donorEmail,
    'donor-message': donorMessage,
    'card-name': cardName,
    'card-number': cardNumber,
    'card-exp': cardExp,
    'card-cvc': cardCvc,
    'challenge-answer': challengeAnswer,
  };

  function validateField(key, { force = false } = {}) {
    const input = INPUTS[key];
    if (!input) return '';
    const touched = force || input.dataset.touched === '1';
    const msg = localError(key);
    if (touched) {
      input.dataset.touched = '1';
      setFieldError(input, msg);
    }
    return msg;
  }

  function allKeys() {
    return ['amount', 'cadence', 'donor-name', 'donor-email', 'donor-message', 'card-name', 'card-number', 'card-exp', 'card-cvc', 'challenge-answer'];
  }

  function showInlineProblem(message, title = 'Payment not completed') {
    const errors = [{ message }];
    showErrorSummary(form, errors, title);
  }

  function clearAllErrors() {
    clearFormErrors(form);
    for (const input of Object.values(INPUTS)) delete input.dataset.touched;
  }

  /* ------------------------------------------------------------------ event wiring */
  amountInput.addEventListener('input', () => {
    syncFromInputs();
    if (amountInput.dataset.touched === '1') validateField('amount', { force: true });
  });
  amountInput.addEventListener('blur', () => validateField('amount', { force: true }));
  for (const r of [radioOne, radioMonthly]) {
    r.addEventListener('change', () => {
      setFieldError(radioOne, '');
      radioOne.dataset.touched = '1';
      syncFromInputs();
    });
  }
  for (const [key, input] of Object.entries(INPUTS)) {
    input.addEventListener('blur', () => validateField(key, { force: true }));
    if (key !== 'amount') {
      input.addEventListener('input', () => {
        if (input.dataset.touched === '1') validateField(key, { force: true });
        if (key === 'card-number') {
          // light visual grouping only; submitted value is sent as typed
        }
      });
    }
  }

  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    if (pending || blocked) return;
    if (document.activeElement && typeof document.activeElement.blur === 'function' && form.contains(document.activeElement)) {
      document.activeElement.blur();
    }
    const fields = {};
    const order = allKeys();
    for (const key of order) {
      if (!INPUTS[key]) continue;
      INPUTS[key].dataset.touched = '1';
      const msg = localError(key);
      if (msg) {
        setFieldError(INPUTS[key], msg);
        fields[key] = msg;
      }
    }
    if (Object.keys(fields).length) {
      clearErrorSummaryOnly();
      const mapped = order.filter((k) => fields[k]).map((k) => {
        const input = INPUTS[k];
        return {
          fieldId: input ? input.id : null,
          message: `${fieldLabelFor(k)}: ${fields[k]}`,
        };
      });
      // Apply aria-invalid & error text; INPUTS are already set above for each field.
      showErrorSummary(form, mapped, 'Please check the highlighted fields');
      return;
    }
    clearErrorSummaryOnly();
    await submit();
  });

  function fieldLabelFor(key) {
    const e = FIELD_MAP[key === 'donor-name' ? 'donor_name' : key === 'donor-email' ? 'donor_email'
      : key === 'donor-message' ? 'donor_message' : key === 'card-name' ? 'card.name'
        : key === 'card-number' ? 'card.number' : key === 'card-exp' ? 'card.exp'
          : key === 'card-cvc' ? 'card.cvc' : key === 'challenge-answer' ? 'challenge_answer' : key];
    return (e && e.label) || 'Field';
  }

  function clearErrorSummaryOnly() {
    form.querySelectorAll('.error-summary').forEach((n) => n.remove());
  }

  function setSubmitting(busy) {
    if (busy) {
      payBtn.disabled = true;
      payBtn.setAttribute('aria-disabled', 'true');
      payBtn.textContent = 'Processing simulated payment…';
      form.setAttribute('aria-busy', 'true');
    } else {
      payBtn.disabled = false;
      payBtn.removeAttribute('aria-disabled');
      form.removeAttribute('aria-busy');
      syncFromInputs();
    }
  }

  async function submit() {
    pending = true;
    setSubmitting(true);
    const cents = currentAmountCents();
    const body = {
      pet_id: pet.id,
      amount_cents: cents,
      cadence: currentCadence(),
      donor_name: donorName.value.trim(),
      donor_email: donorEmail.value.trim(),
      donor_message: donorMessage.value.trim(),
      card: {
        number: cardNumber.value.trim(),
        exp: cardExp.value.trim(),
        cvc: cardCvc.value.trim(),
        name: cardName.value.trim(),
      },
      challenge_token: challengeToken,
      challenge_answer: challengeAnswer.value.trim(),
      honeypot: hpInput.value,
      idempotency_key: idempotencyKey,
    };
    try {
      const res = await api('/api/checkout', { method: 'POST', body, signal });
      if (signal.aborted) return;
      toast(res.idempotent
        ? 'This sponsorship was already recorded — opening its receipt.'
        : 'Simulated payment approved and allocated to the rescuer.');
      ctx.navigate(res.receipt_url || `/receipt/${res.reference}`, {
        replace: true, state: { justPaid: !res.idempotent },
      });
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      pending = false;
      setSubmitting(false);
      handleError(e);
    }
  }

  function refreshChallengeIfNeeded() {
    challengeRefresh.click();
  }

  function handleError(e) {
    if (!(e instanceof ApiError)) {
      showInlineProblem('Something went wrong on our side. Please try again — your submission key is still valid, so retrying will not double-charge.');
      return;
    }
    if (e.fields) {
      const mapped = {};
      const general = [];
      for (const [field, message] of Object.entries(e.fields)) {
        const m = FIELD_MAP[field];
        if (m) mapped[field] = message;
        else general.push(message);
      }
      clearErrorSummaryOnly();
      // Apply server errors to inputs with local ids.
      for (const [field, message] of Object.entries(mapped)) {
        const m = FIELD_MAP[field];
        const input = m ? document.getElementById(m.id) : null;
        if (input) {
          input.dataset.touched = '1';
          setFieldError(input, message);
        }
      }
      const entries = Object.entries(mapped).map(([field, message]) => {
        const m = FIELD_MAP[field];
        return { fieldId: m ? m.id : null, message: `${m ? m.label : field}: ${message}` };
      });
      for (const msg of general) entries.push({ message: msg });
      showErrorSummary(form, entries, 'Please check the highlighted fields');
      if (mapped.challenge_answer) refreshChallengeIfNeeded();
      if (mapped.amount_cents) syncFromInputs();
      return;
    }
    if (e.code === 'cap_exceeded') {
      const remaining = e.extra && Number.isFinite(Number(e.extra.remaining_cents)) ? Number(e.extra.remaining_cents) : state.remaining;
      state.remaining = Math.max(0, remaining);
      if (e.extra && Number.isFinite(Number(e.extra.pledged_cents))) {
        // keep the summary honest if the pet moved under us
        summaryCapText.textContent = `Another sponsor just pledged on this pet. ${fmtRM(state.remaining)} is still open for this pet this month.`;
      }
      syncFromInputs();
      showInlineProblem(e.message, 'This month’s cap was reached');
      if (amountInput.dataset.touched === '1') validateField('amount', { force: true });
      amountInput.focus();
      return;
    }
    if (e.code === 'pet_unavailable' || e.code === 'pet_not_found') {
      blocked = true;
      payBtn.disabled = true;
      payBtn.setAttribute('aria-disabled', 'true');
      showInlineProblem(`${e.message} Sponsorship for this pet is now closed.`, 'This pet is no longer available');
      actionsRow.append(el('a', { class: 'btn btn--secondary', href: '/?band=critical' }, 'See other long-stayers'));
      return;
    }
    if (e.code === 'idempotency_conflict') {
      idempotencyKey = newKey();
      showInlineProblem(`${e.message} A fresh submission key has been generated — press the sponsor button again.`, 'Please submit once more');
      return;
    }
    if (e.code === 'email_limit' || e.status === 429) {
      showInlineProblem(e.message, 'Please wait before trying again');
      toast(e.message, 'error');
      return;
    }
    if (e.code === 'card_declined' || e.code === 'insufficient_funds' || e.status === 402) {
      const msg = 'This simulated card was declined. No money moved. Try the approval test card 4242 4242 4242 4242.';
      setFieldError(cardNumber, msg);
      cardNumber.dataset.touched = '1';
      let detail = e.message || 'This simulated card was declined.';
      if (!/no money moved/i.test(detail)) detail += ' No money moved.';
      if (!/4242 4242 4242 4242/.test(detail)) detail += ' Try the approval test card 4242 4242 4242 4242.';
      showInlineProblem(detail, 'Simulated card declined');
      cardNumber.focus();
      return;
    }
    if (e.code === 'bot_blocked') {
      showInlineProblem(e.message, 'Submission blocked');
      return;
    }
    if (e.status === 0) {
      showInlineProblem(`${e.message} Your submission key is unchanged, so pressing the sponsor button again is safe.`, 'Connection problem');
      return;
    }
    showInlineProblem(e.message || 'Something went wrong on our side. Please try again.');
  }

  syncFromInputs();
  form.addEventListener('keydown', (ev) => {
    // Enter inside a text input should submit; Enter on test-card buttons does not reach here.
    if (ev.key === 'Enter' && ev.target instanceof HTMLInputElement && ev.target.type !== 'submit') {
      // let the browser's implicit submission run through the submit handler
    }
  });
  if (wantsCustom) {
    // let the page settle, then put the cursor in the amount field for a custom amount
    setTimeout(() => { if (amountInput.isConnected) { amountInput.focus(); amountInput.select(); } }, 0);
  }
  void challengeTimer;
}
