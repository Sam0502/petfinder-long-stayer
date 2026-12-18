import { api, ApiError } from '../api.js';
import { loadMeta } from '../session.js';
import { GENDERS, SIZES, FUR, YES_NO, HEALTH, GROUPS } from '../constants.js';
import {
  el, mount, loadingBlock, errorState, field, setFieldError, clearFormErrors, showErrorSummary,
  showFieldErrors, bandPill, groupedBars, pawSvg, prefersReducedMotion,
} from '../dom.js';
import { groupLabel, formatContribution } from '../components.js';

const MAX_DESC = 5000;
const MAX_BYTES = 8 * 1024 * 1024;
const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];

const FIELD_MAP = {
  Type: { id: 'species', label: 'Species' },
  Age: { id: 'age', label: 'Age' },
  Breed1: { id: 'breed', label: 'Breed' },
  Breed2: { id: 'breed', label: 'Breed 2' },
  Color1: { id: 'colors', label: 'Colours' },
  Color2: { id: 'colors', label: 'Colours' },
  Color3: { id: 'colors', label: 'Colours' },
  Gender: { id: 'gender', label: 'Gender' },
  MaturitySize: { id: 'size', label: 'Size' },
  FurLength: { id: 'fur', label: 'Fur length' },
  Vaccinated: { id: 'vaccinated', label: 'Vaccinated' },
  Dewormed: { id: 'dewormed', label: 'Dewormed' },
  Sterilized: { id: 'sterilised', label: 'Sterilised' },
  Health: { id: 'health', label: 'Health' },
  Quantity: { id: 'quantity', label: 'Quantity' },
  Fee: { id: 'fee', label: 'Fee' },
  State: { id: 'state', label: 'State' },
  VideoAmt: { id: 'videos', label: 'Videos' },
  PhotoAmt: { id: 'photos', label: 'Photos' },
  Name: { id: 'name', label: 'Name' },
  Description: { id: 'description', label: 'Description' },
  rescuer_listings: { id: 'rescuer-listings', label: 'Rescuer listings' },
  photo: { id: 'photo-input', label: 'Photo' },
};

function opts(obj, order) {
  return order.map((k) => [String(k), obj[k]]);
}

function reasonRow(r, up) {
  return el('li', { class: `reason-row reason-row--${up ? 'up' : 'down'}` },
    el('div', { class: 'reason-row__main' },
      el('span', { class: 'reason-row__arrow', 'aria-hidden': 'true' }, up ? '↑' : '↓'),
      el('span', { class: 'reason-row__text' },
        el('span', { class: 'sr-only' }, up ? 'Risk-raising factor: ' : 'Risk-lowering factor: '),
        r.text,
        el('span', { class: 'reason-row__group' }, groupLabel(r.group)))),
    el('span', { class: 'reason-row__value', 'aria-hidden': 'true' }, formatContribution(r.contribution)));
}

function emptyResultPanel() {
  return el('div', { class: 'card result-empty' },
    el('div', { class: 'result-empty__icon', 'aria-hidden': 'true' }, pawSvg(26)),
    el('h2', null, 'The score will appear here'),
    el('p', { class: 'small muted' },
      'Fill in the listing and press Score this listing — or start from one of the examples at the top of the form. ' +
      'Nothing you type or upload is stored.'));
}

export async function renderScore(root, ctx) {
  const signal = ctx.signal;
  mount(root, el('div', { class: 'container' }, loadingBlock('Loading the fresh-listing scorer…')));

  let meta;
  let examples;
  let breeds;
  try {
    const [m, ex, br] = await Promise.all([
      loadMeta(),
      api('/api/score/example', { signal }),
      api('/static/data/breeds.json', { signal }),
    ]);
    meta = m;
    examples = ex.examples || [];
    breeds = (br && br.breeds) || [];
  } catch (e) {
    if (e && (e.name === 'AbortError' || signal.aborted)) return;
    mount(root, el('div', { class: 'container' },
      el('h1', { class: 'sr-only' }, 'Score a fresh listing'),
      errorState((e && e.message) || 'We couldn’t load the scoring form right now.',
        () => { renderScore(root, ctx); })));
    return;
  }
  if (signal.aborted) return;

  /* ------------------------------------------------------------------ controls */
  const nameInput = el('input', { type: 'text', id: 'name', name: 'Name', maxlength: '100', autocomplete: 'off' });
  const speciesSel = (() => {
    const s = el('select', { id: 'species', name: 'Type' },
      el('option', { value: '1' }, 'Dog'), el('option', { value: '2' }, 'Cat'));
    return s;
  })();
  const breedSel = el('select', { id: 'breed', name: 'Breed1' });
  const ageInput = el('input', { type: 'number', id: 'age', name: 'Age', min: '0', max: '600', step: '1', inputmode: 'numeric', value: '12', required: true });
  const genderSel = el('select', { id: 'gender', name: 'Gender' }, ...opts(GENDERS, [1, 2, 3]).map(([v, t]) => el('option', { value: v }, t)));
  const sizeSel = el('select', { id: 'size', name: 'MaturitySize' }, ...opts(SIZES, [1, 2, 3, 4]).map(([v, t]) => el('option', { value: v }, t)));
  const furSel = el('select', { id: 'fur', name: 'FurLength' }, ...opts(FUR, [1, 2, 3]).map(([v, t]) => el('option', { value: v }, t)));
  const colorsSel = el('select', { id: 'colors', name: 'n_colors' },
    el('option', { value: '0' }, 'Not stated'),
    el('option', { value: '1' }, '1 colour'),
    el('option', { value: '2' }, '2 colours'),
    el('option', { value: '3' }, '3 colours'));

  const healthSel = el('select', { id: 'health', name: 'Health' }, ...opts(HEALTH, [1, 2, 3, 4]).map(([v, t]) => el('option', { value: v }, t)));
  const vaccSel = el('select', { id: 'vaccinated', name: 'Vaccinated' }, ...opts(YES_NO, [1, 2, 3]).map(([v, t]) => el('option', { value: v }, t)));
  const dewSel = el('select', { id: 'dewormed', name: 'Dewormed' }, ...opts(YES_NO, [1, 2, 3]).map(([v, t]) => el('option', { value: v }, t)));
  const sterSel = el('select', { id: 'sterilised', name: 'Sterilized' }, ...opts(YES_NO, [1, 2, 3]).map(([v, t]) => el('option', { value: v }, t)));
  const qtyInput = el('input', { type: 'number', id: 'quantity', name: 'Quantity', min: '1', max: '100', step: '1', inputmode: 'numeric', value: '1' });
  const feeInput = el('input', { type: 'number', id: 'fee', name: 'Fee', min: '0', max: '100000', step: '1', inputmode: 'numeric', value: '0' });
  const videosInput = el('input', { type: 'number', id: 'videos', name: 'VideoAmt', min: '0', max: '100', step: '1', inputmode: 'numeric', value: '0' });
  const photosInput = el('input', { type: 'number', id: 'photos', name: 'PhotoAmt', min: '0', max: '100', step: '1', inputmode: 'numeric', value: '0' });

  const stateOptions = [['', 'Not given (treated as missing)']];
  const stateList = (meta.states || []).slice().sort((a, b) => a.name.localeCompare(b.name));
  for (const s of stateList) {
    stateOptions.push([String(s.code), s.code === 41380 ? `${s.name} (not seen in training)` : s.name]);
  }
  if (!stateList.some((s) => s.code === 41380)) stateOptions.push(['41380', 'Perlis (not seen in training)']);
  const stateSel = el('select', { id: 'state', name: 'State' }, ...stateOptions.map(([v, t]) => el('option', { value: v }, t)));

  const descInput = el('textarea', {
    id: 'description', name: 'Description', rows: '6', maxlength: String(MAX_DESC),
    'aria-describedby': 'description-hint description-error desc-count',
  });
  const descCount = el('p', { class: 'char-count', id: 'desc-count', 'aria-live': 'off' }, `0 / ${MAX_DESC.toLocaleString('en-US')}`);

  const rescuersInput = el('input', {
    type: 'number', id: 'rescuer-listings', name: 'rescuer_listings', min: '1', max: '500', step: '1',
    inputmode: 'numeric', value: '1', class: 'input--short',
  });

  const photoInput = el('input', {
    type: 'file', id: 'photo-input', name: 'photo', accept: 'image/jpeg,image/png,image/webp',
    'aria-describedby': 'photo-hint photo-input-error',
  });
  const previewWrap = el('div', { class: 'photo-preview', id: 'photo-preview', hidden: true });
  const dropZone = el('div', { class: 'photo-drop', id: 'photo-drop' },
    el('div', { class: 'photo-drop__top' }, photoInput,
      el('span', { class: 'small muted' }, 'or drag and drop a JPEG, PNG or WebP up to 8 MB')),
    previewWrap);

  /* ------------------------------------------------------------------ defaults */
  speciesSel.value = '1';
  ageInput.value = '12';
  genderSel.value = '3';
  sizeSel.value = '2';
  furSel.value = '2';
  colorsSel.value = '1';
  healthSel.value = '1';
  vaccSel.value = '3';
  dewSel.value = '3';
  sterSel.value = '3';
  qtyInput.value = '1';
  feeInput.value = '0';
  videosInput.value = '0';
  photosInput.value = '0';
  stateSel.value = '';
  rescuersInput.value = '1';

  function populateBreeds(typeValue, preferId) {
    const t = Number(typeValue);
    const list = breeds
      .filter((b) => b.type === 0 || b.type === t)
      .slice()
      .sort((a, b) => a.name.localeCompare(b.name));
    const current = preferId !== undefined && preferId !== null ? String(preferId) : breedSel.value;
    mount(breedSel,
      el('option', { value: '0' }, 'Not stated / unknown'),
      ...list.map((b) => el('option', { value: String(b.id) }, b.name)));
    if (current && Array.from(breedSel.options).some((o) => o.value === current)) breedSel.value = current;
    else if (Array.from(breedSel.options).some((o) => o.value === '307')) breedSel.value = '307';
    else breedSel.value = list.length ? String(list[0].id) : '0';
  }
  populateBreeds(1, 307);
  speciesSel.addEventListener('change', () => populateBreeds(speciesSel.value));

  function updateCount() {
    descCount.textContent = `${descInput.value.length.toLocaleString('en-US')} / ${MAX_DESC.toLocaleString('en-US')}`;
  }
  descInput.addEventListener('input', updateCount);

  /* ------------------------------------------------------------------ photo handling */
  let photoFile = null;
  let photoUrl = null;
  let autoPhotos = false;
  let photoLoadToken = 0;

  function revokePreview() {
    if (photoUrl) {
      URL.revokeObjectURL(photoUrl);
      photoUrl = null;
    }
  }

  function clearPhoto({ keepCount = false } = {}) {
    photoLoadToken += 1;
    photoFile = null;
    revokePreview();
    previewWrap.hidden = true;
    mount(previewWrap);
    try { photoInput.value = ''; } catch (e) { /* ignore */ }
    if (!keepCount && autoPhotos) {
      autoPhotos = false;
      photosInput.value = '0';
    }
    if (keepCount) autoPhotos = false;
  }

  function showPreview(name, size, isExample) {
    const img = el('img', {
      src: photoUrl, alt: `Preview of the photo to be scored: ${name}`,
    });
    const removeBtn = el('button', { type: 'button', class: 'btn btn--ghost btn--small', id: 'photo-remove' }, 'Remove photo');
    removeBtn.addEventListener('click', () => {
      clearPhoto();
      setFieldError(photoInput, '');
      photoInput.focus();
    });
    mount(previewWrap, img,
      el('div', null,
        el('p', { class: 'photo-preview__meta' },
          el('strong', null, name), ` · ${Math.max(1, Math.round(size / 1024)).toLocaleString('en-US')} KB`,
          isExample ? ' · from a demo example listing' : ''),
        el('p', { class: 'photo-preview__meta' }, 'Embedded in memory and discarded after scoring — never stored.')),
      removeBtn);
    previewWrap.hidden = false;
  }

  function setPhotoFile(file, { fromExample = false } = {}) {
    if (!file) { clearPhoto(); return; }
    const typeOk = ALLOWED_TYPES.includes((file.type || '').toLowerCase());
    const sizeOk = file.size > 0 && file.size <= MAX_BYTES;
    if (!typeOk || !sizeOk) {
      setFieldError(photoInput, !typeOk
        ? 'Choose a JPEG, PNG or WebP image.'
        : 'That photo is larger than 8 MB. Choose a smaller image.');
      clearPhoto();
      return;
    }
    setFieldError(photoInput, '');
    revokePreview();
    photoFile = file;
    photoUrl = URL.createObjectURL(file);
    if (!fromExample && Number(photosInput.value) === 0) {
      photosInput.value = '1';
      autoPhotos = true;
    }
    showPreview(file.name || 'photo', file.size, fromExample);
  }

  photoInput.addEventListener('change', () => {
    const file = photoInput.files && photoInput.files[0];
    if (file) setPhotoFile(file); else clearPhoto();
  });

  ['dragenter', 'dragover'].forEach((evName) => {
    dropZone.addEventListener(evName, (ev) => {
      ev.preventDefault();
      if (ev.dataTransfer) ev.dataTransfer.dropEffect = 'copy';
      dropZone.classList.add('is-dragover');
    });
  });
  dropZone.addEventListener('dragleave', (ev) => {
    if (!dropZone.contains(ev.relatedTarget)) dropZone.classList.remove('is-dragover');
  });
  dropZone.addEventListener('drop', (ev) => {
    ev.preventDefault();
    dropZone.classList.remove('is-dragover');
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) {
      clearPhoto();
      setPhotoFile(file);
    }
  });

  /* ------------------------------------------------------------------ client validation */
  const NUMERIC_CHECKS = [
    ['Age', 'Age', ageInput, 0, 600],
    ['Quantity', 'Quantity', qtyInput, 1, 100],
    ['Fee', 'Fee', feeInput, 0, 100000],
    ['VideoAmt', 'Videos', videosInput, 0, 100],
    ['PhotoAmt', 'Photos', photosInput, 0, 100],
  ];

  function fieldProblem(key) {
    const whole = (v) => /^[+-]?\d+$/.test(String(v).trim());
    const num = NUMERIC_CHECKS.find((c) => c[0] === key);
    if (num) {
      const [, label, input, lo, hi] = num;
      const t = String(input.value ?? '').trim();
      if (t === '' || !whole(t)) return `Enter a whole number for ${label.toLowerCase()} (${lo} to ${hi}).`;
      const n = Number(t);
      if (n < lo || n > hi) return `${label} must be between ${lo} and ${hi}.`;
      return '';
    }
    if (key === 'rescuer_listings') {
      const t = String(rescuersInput.value ?? '').trim();
      if (t === '' || !whole(t) || Number(t) < 1 || Number(t) > 500) {
        return 'Enter a whole number between 1 and 500 for the rescuer’s listing count.';
      }
      return '';
    }
    if (key === 'Name') return nameInput.value.trim().length > 100 ? 'Keep the name under 100 characters.' : '';
    if (key === 'Description') {
      return descInput.value.length > MAX_DESC ? `Keep the description under ${MAX_DESC.toLocaleString('en-US')} characters.` : '';
    }
    return '';
  }

  function clientErrors() {
    const fields = {};
    for (const key of [...NUMERIC_CHECKS.map((c) => c[0]), 'rescuer_listings', 'Name', 'Description']) {
      const msg = fieldProblem(key);
      if (msg) fields[key] = msg;
    }
    return fields;
  }

  function validateOnBlur(key) {
    const m = FIELD_MAP[key];
    const input = m ? document.getElementById(m.id) : null;
    if (!input) return;
    const msg = fieldProblem(key);
    setFieldError(input, msg);
    input.dataset.touched = msg ? '1' : '';
  }

  for (const key of ['Age', 'Quantity', 'Fee', 'VideoAmt', 'PhotoAmt', 'rescuer_listings']) {
    const m = FIELD_MAP[key];
    const input = m ? document.getElementById(m.id) : null;
    if (input) {
      input.addEventListener('blur', () => validateOnBlur(key));
      input.addEventListener('input', () => { if (input.dataset.touched === '1') validateOnBlur(key); });
    }
  }

  /* ------------------------------------------------------------------ examples */
  const exampleNote = el('p', { class: 'small muted', id: 'example-note', role: 'status', 'aria-live': 'polite' });
  const exampleRow = el('div', { class: 'examples', role: 'group', 'aria-label': 'Fill the form from an example' });
  exampleRow.append(el('span', { class: 'small muted' }, 'Start from an example:'));
  for (const ex of examples) {
    const b = el('button', {
      type: 'button', class: 'btn btn--secondary btn--small',
      'aria-label': `Load example: ${ex.label}, ${ex.band} band, ${ex.risk_pct}% modelled risk`,
    }, ex.label);
    b.addEventListener('click', () => loadExample(ex));
    exampleRow.append(b);
  }

  async function loadExample(ex) {
    const l = ex.listing || {};
    clearFormErrors(form);
    clearPhoto({ keepCount: true });
    nameInput.value = l.Name || '';
    speciesSel.value = String(l.Type === 2 ? 2 : 1);
    populateBreeds(speciesSel.value, l.Breed1);
    if (l.Breed1 !== undefined && l.Breed1 !== null) breedSel.value = String(l.Breed1);
    ageInput.value = l.Age === undefined || l.Age === null ? '' : String(l.Age);
    genderSel.value = String(l.Gender ?? 3);
    sizeSel.value = String(l.MaturitySize ?? 2);
    furSel.value = String(l.FurLength ?? 2);
    const nColors = Math.min(3, Math.max(0, Number(l.n_colors) || 0));
    colorsSel.value = String(nColors);
    healthSel.value = String(l.Health ?? 1);
    vaccSel.value = String(l.Vaccinated ?? 3);
    dewSel.value = String(l.Dewormed ?? 3);
    sterSel.value = String(l.Sterilized ?? 3);
    qtyInput.value = String(l.Quantity ?? 1);
    feeInput.value = String(l.Fee ?? 0);
    const st = l.State === undefined || l.State === null ? '' : String(l.State);
    if (st && !Array.from(stateSel.options).some((o) => o.value === st)) {
      stateSel.append(el('option', { value: st }, `${st} (as given)`));
    }
    stateSel.value = st;
    videosInput.value = String(l.VideoAmt ?? 0);
    photosInput.value = String(l.PhotoAmt ?? 0);
    descInput.value = l.Description || '';
    rescuersInput.value = String(ex.rescuer_listings ?? 1);
    updateCount();
    exampleNote.textContent = `Loaded “${ex.label}” from pet ${ex.pet_id} (its catalog score is ${ex.band} · ${ex.risk_pct}%). Edit anything, then press Score this listing.`;
    if (ex.photo && ex.photo.url) {
      const token = ++photoLoadToken;
      try {
        const res = await fetch(ex.photo.url, { signal, credentials: 'same-origin' });
        if (!res.ok) return;
        const blob = await res.blob();
        if (signal.aborted || token !== photoLoadToken) return;
        const ext = (ex.photo.url.split('.').pop() || 'webp').split('?')[0].toLowerCase();
        const type = blob.type || (ext === 'jpg' || ext === 'jpeg' ? 'image/jpeg' : ext === 'png' ? 'image/png' : 'image/webp');
        const file = new File([blob], `example-pet-${ex.pet_id}.${ext}`, { type });
        setPhotoFile(file, { fromExample: true });
      } catch (e) {
        // Photo is optional; a failed example photo load just leaves the photo empty.
      }
    }
    const firstField = document.getElementById('name');
    if (firstField) firstField.focus();
  }

  /* ------------------------------------------------------------------ form assembly */
  const form = el('form', { id: 'score-form', novalidate: true, 'aria-label': 'Score a fresh listing with the long-stay model' },
    exampleRow,
    exampleNote,
    el('section', { class: 'card form-section', 'aria-labelledby': 'score-sec-basics' },
      el('div', { class: 'form-section__head' },
        el('span', { class: 'form-section__num', 'aria-hidden': 'true' }, '1'),
        el('h2', { class: 'form-section__title', id: 'score-sec-basics' }, 'Basics')),
      el('div', { class: 'form-grid form-grid--two' },
        field({ id: 'name', label: 'Name', control: nameInput, optional: true, className: 'field--full', hint: 'As written on the listing. Optional — names don’t affect the score.' }),
        field({ id: 'species', label: 'Species', control: speciesSel, required: true, hint: 'Dogs and cats use the same model.' }),
        field({ id: 'breed', label: 'Breed', control: breedSel, hint: 'Filtered by species. Mixed Breed (307) is valid for both.' }),
        field({ id: 'age', label: 'Age in months', control: ageInput, required: true, hint: '0 to 600 months (up to 50 years).' }),
        field({ id: 'gender', label: 'Gender', control: genderSel }),
        field({ id: 'size', label: 'Size', control: sizeSel, hint: 'Expected adult size.' }),
        field({ id: 'fur', label: 'Fur length', control: furSel }),
        field({ id: 'colors', label: 'Colours on the listing', control: colorsSel, hint: '0 to 3 colours; sent to the model as colour flags.' }))),
    el('section', { class: 'card form-section', 'aria-labelledby': 'score-sec-health' },
      el('div', { class: 'form-section__head' },
        el('span', { class: 'form-section__num', 'aria-hidden': 'true' }, '2'),
        el('h2', { class: 'form-section__title', id: 'score-sec-health' }, 'Health & listing facts')),
      el('div', { class: 'form-grid form-grid--three' },
        field({ id: 'health', label: 'Health', control: healthSel }),
        field({ id: 'vaccinated', label: 'Vaccinated', control: vaccSel }),
        field({ id: 'dewormed', label: 'Dewormed', control: dewSel }),
        field({ id: 'sterilised', label: 'Sterilised', control: sterSel }),
        field({ id: 'quantity', label: 'Animals in listing', control: qtyInput, hint: '1 to 100.' }),
        field({ id: 'fee', label: 'Adoption fee (RM)', control: feeInput, hint: '0 for no fee; up to 100,000.' }),
        field({ id: 'state', label: 'State', control: stateSel, hint: 'Unseen states (like Perlis) are treated as missing.' }),
        field({ id: 'videos', label: 'Videos on listing', control: videosInput, hint: '0 to 100.' }),
        field({ id: 'photos', label: 'Photos on listing', control: photosInput, hint: '0 to 100. Separate from the photo you can upload below.' }))),
    el('section', { class: 'card form-section', 'aria-labelledby': 'score-sec-desc' },
      el('div', { class: 'form-section__head' },
        el('span', { class: 'form-section__num', 'aria-hidden': 'true' }, '3'),
        el('h2', { class: 'form-section__title', id: 'score-sec-desc' }, 'Description')),
      el('div', { class: 'field' },
        el('label', { class: 'field__label', for: 'description' },
          'Listing description ', el('span', { class: 'field__optional' }, '(optional)')),
        el('p', { class: 'field__hint', id: 'description-hint' },
          'Up to 5,000 characters. Sentiment, length and TF-IDF wording features are built from this text; an empty description is allowed and treated as missing.'),
        el('p', { class: 'field__error', id: 'description-error', hidden: true }),
        descInput,
        descCount)),
    el('section', { class: 'card form-section', 'aria-labelledby': 'score-sec-photo' },
      el('div', { class: 'form-section__head' },
        el('span', { class: 'form-section__num', 'aria-hidden': 'true' }, '4'),
        el('h2', { class: 'form-section__title', id: 'score-sec-photo' }, 'First photo')),
      el('div', { class: 'photo-field' },
        el('label', { class: 'field__label', for: 'photo-input' },
          'Photo to score ', el('span', { class: 'field__optional' }, '(optional)')),
        el('p', { class: 'field__hint', id: 'photo-hint' },
          'JPEG, PNG or WebP up to 8 MB. Treated as the listing’s first photo: an EfficientNet-B0 embedding is computed in memory, then the image is discarded — it is never written to disk or stored with your score. Competition sentiment and Vision JSON metadata are treated as missing for fresh listings, as in training.'),
        el('p', { class: 'field__error', id: 'photo-input-error', hidden: true }),
        dropZone)),
    el('section', { class: 'card form-section', 'aria-labelledby': 'score-sec-rescuer' },
      el('div', { class: 'form-section__head' },
        el('span', { class: 'form-section__num', 'aria-hidden': 'true' }, '5'),
        el('h2', { class: 'form-section__title', id: 'score-sec-rescuer' }, 'Rescuer load')),
      el('div', { class: 'form-grid form-grid--two' },
        field({
          id: 'rescuer-listings', label: 'Listings this rescuer has in the snapshot', control: rescuersInput,
          hint: '1 to 500. Rescuer load is one of the strongest signals in the model — fewer listings per rescuer is associated with longer stays.',
        }))));

  const submitBtn = el('button', { type: 'submit', id: 'score-submit', class: 'btn btn--primary btn--large' }, 'Score this listing');
  form.append(el('div', { class: 'form-actions' },
    submitBtn,
    el('span', { class: 'form-note' }, 'Not stored · same bundle as the feed · reasons are illustrative for fresh listings, not stored history.')));

  const resultPanel = el('aside', { class: 'score-result', id: 'score-result', 'aria-label': 'Score result', 'aria-live': 'polite' },
    emptyResultPanel());

  const page = el('div', { class: 'container' },
    el('header', { class: 'page-head' },
      el('p', { class: 'eyebrow' }, 'Try the model'),
      el('h1', null, 'Score a fresh listing'),
      el('p', { class: 'lead' },
        'Fill in a listing the way a rescuer would and the same XGBoost model bundle used by the feed scores it. ' +
        'You get a risk percentage, its band, the factors that moved it and how long scoring took.')),
    el('div', { class: 'notice notice--info', role: 'note' },
      el('p', null, el('strong', null, 'Private by design. '),
        'Nothing you type or upload is saved. Photos are decoded in memory for the embedding and discarded; this demo does not store the image, and scores are not added to the catalog.')),
    el('div', { class: 'score-layout' }, form, resultPanel));

  mount(root, page);

  /* ------------------------------------------------------------------ submit */
  let pending = false;

  function buildFormData() {
    const fd = new FormData();
    fd.append('Name', nameInput.value.trim());
    fd.append('Type', speciesSel.value);
    fd.append('Breed1', breedSel.value);
    fd.append('Gender', genderSel.value);
    fd.append('Age', ageInput.value);
    fd.append('MaturitySize', sizeSel.value);
    fd.append('FurLength', furSel.value);
    const n = Number(colorsSel.value) || 0;
    fd.append('Color1', n >= 1 ? '1' : '0');
    fd.append('Color2', n >= 2 ? '1' : '0');
    fd.append('Color3', n >= 3 ? '1' : '0');
    fd.append('Health', healthSel.value);
    fd.append('Vaccinated', vaccSel.value);
    fd.append('Dewormed', dewSel.value);
    fd.append('Sterilized', sterSel.value);
    fd.append('Quantity', qtyInput.value);
    fd.append('Fee', feeInput.value);
    if (stateSel.value !== '') fd.append('State', stateSel.value);
    fd.append('VideoAmt', videosInput.value);
    fd.append('PhotoAmt', photosInput.value);
    fd.append('Description', descInput.value);
    fd.append('rescuer_listings', rescuersInput.value);
    if (photoFile) fd.append('photo', photoFile, photoFile.name || 'photo.webp');
    return fd;
  }

  function renderResult(res) {
    const band = res.band;
    const reasons = res.reasons || [];
    const groups = res.grouped || {};
    const latency = res.latency_ms || {};
    const hasBars = GROUPS.some((g) => Math.abs(Number(groups[g.key] || 0)) > 1e-6);

    const hero = el('div', { class: 'card score-hero' },
      el('div', { class: 'score-hero__top' },
        el('h2', { class: 'eyebrow', id: 'score-result-title', tabindex: '-1' }, 'Fresh listing score'),
        bandPill(band, res.risk_pct, 'pill--lg')),
      el('p', { class: 'score-hero__number' }, `${Number(res.risk_pct).toFixed(1)}%`),
      el('p', { class: 'score-hero__sentence' },
        'modelled chance of a long stay — still waiting after 100 days (AdoptionSpeed 4).'),
      el('p', { class: 'small' },
        el('strong', null, `${res.band_label} band`), ` · ${res.band_range}. `,
        `${Number(res.band_oof_rate_pct).toFixed(1)}% of historical listings in this band waited 100+ days.`),
      el('p', { class: 'small muted' },
        `${res.photo_used ? 'First photo used' : 'No photo supplied — photo features treated as missing'} · `,
        `rescuer with ${res.rescuer_listings} listing${Number(res.rescuer_listings) === 1 ? '' : 's'} · `,
        `${res.feature_count} features · bundle ${res.bundle_version}`),
      el('dl', { class: 'latency-list' },
        el('div', null, el('dt', null, 'Total'), el('dd', null, `${latency.total} ms`)),
        el('div', null, el('dt', null, 'Photo embedding'), el('dd', null, `${latency.photo_embedding} ms`)),
        el('div', null, el('dt', null, 'Model'), el('dd', null, `${latency.model} ms`))));

    const notes = (res.notes || []).length
      ? el('div', { class: 'card card--pad' },
        el('h3', { class: 'card__title' }, 'How this was scored'),
        el('ul', { class: 'score-notes' }, res.notes.map((n) => el('li', null, n))))
      : null;

    const barsCard = el('div', { class: 'card why-bars' },
      el('h3', null, 'Where the signal comes from'),
      el('p', { class: 'why-bars__sub' }, 'TreeSHAP contribution by feature group (log-odds scale).'),
      groupedBars(groups),
      el('div', { class: 'bars__legend', 'aria-hidden': 'true' },
        el('span', null, el('span', { class: 'legend-dot legend-dot--up' }), 'Raises modelled risk'),
        el('span', null, el('span', { class: 'legend-dot legend-dot--down' }), 'Lowers modelled risk')),
      hasBars ? null : el('p', { class: 'small muted' }, 'No grouped contributions were returned for this listing.'));

    const list = el('ol', { class: 'reasons-list' });
    if (!reasons.length) {
      list.append(el('li', { class: 'small muted' }, 'No individual reasons cleared the contribution threshold for this listing.'));
    }
    for (const r of reasons) list.append(reasonRow(r, r.direction === 'up'));

    const reasonsCard = el('div', { class: 'card why-reasons' },
      el('h3', null, 'What moved this listing'),
      list,
      el('p', { class: 'why-footnote' },
        'Compared with similar listings in the historical data. A ranking signal for triage, not a prediction of this pet’s fate.'));

    mount(resultPanel, hero, notes, barsCard, reasonsCard);
  }

  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    if (pending) return;
    clearFormErrors(form);
    form.querySelectorAll('input[data-touched]').forEach((n) => { n.dataset.touched = ''; });
    const local = clientErrors();
    if (Object.keys(local).length) {
      showFieldErrors(form, local, FIELD_MAP);
      return;
    }
    pending = true;
    submitBtn.disabled = true;
    submitBtn.setAttribute('aria-disabled', 'true');
    submitBtn.textContent = 'Scoring…';
    form.setAttribute('aria-busy', 'true');
    const fd = buildFormData();
    try {
      const res = await api('/api/score', { method: 'POST', form: fd, signal });
      if (signal.aborted) return;
      pending = false;
      submitBtn.disabled = false;
      submitBtn.removeAttribute('aria-disabled');
      submitBtn.textContent = 'Score this listing';
      form.removeAttribute('aria-busy');
      renderResult(res);
      const heading = document.getElementById('score-result-title');
      if (heading) heading.focus({ preventScroll: true });
      const narrow = window.matchMedia && window.matchMedia('(max-width: 1000px)').matches;
      if (narrow && resultPanel.scrollIntoView) {
        resultPanel.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' });
      }
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      pending = false;
      submitBtn.disabled = false;
      submitBtn.removeAttribute('aria-disabled');
      submitBtn.textContent = 'Score this listing';
      form.removeAttribute('aria-busy');
      if (e instanceof ApiError && e.fields) {
        showFieldErrors(form, e.fields, FIELD_MAP);
      } else if (e instanceof ApiError && e.status === 429) {
        showErrorSummary(form, [{ message: e.message }], 'Score limit reached');
      } else {
        showErrorSummary(form, [{ message: (e && e.message) || 'The listing could not be scored right now. Please try again.' }], 'Scoring failed');
      }
    }
  });

  ctx.onCleanup(() => {
    if (photoUrl) URL.revokeObjectURL(photoUrl);
  });
}
