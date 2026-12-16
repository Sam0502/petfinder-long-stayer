import { BANDS, GROUPS } from './constants.js';

/* ------------------------------------------------------------------ DOM builders (never innerHTML) */
export function applyAttrs(node, attrs) {
  if (!attrs) return;
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class' || k === 'className') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'dataset') Object.assign(node.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2).toLowerCase(), v);
    else if (['value', 'checked', 'disabled', 'hidden', 'selected', 'multiple', 'readOnly', 'required'].includes(k)) node[k] = v;
    else if (v === true) node.setAttribute(k, '');
    else node.setAttribute(k, String(v));
  }
}

export function append(parent, children) {
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    if (Array.isArray(c)) append(parent, c);
    else if (c instanceof Node) parent.appendChild(c);
    else parent.appendChild(document.createTextNode(String(c)));
  }
}

export function el(tag, attrs = null, ...children) {
  const node = document.createElement(tag);
  applyAttrs(node, attrs);
  append(node, children);
  return node;
}

export function svg(tag, attrs = null, ...children) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2).toLowerCase(), v);
      else node.setAttribute(k, String(v));
    }
  }
  append(node, children);
  return node;
}

export function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
  return node;
}

export function mount(container, ...children) {
  clear(container);
  append(container, children);
  return container;
}

export function prefersReducedMotion() {
  return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/* ------------------------------------------------------------------ formatting */
export function fmtRM(cents) {
  const n = Number(cents) || 0;
  const sign = n < 0 ? '−' : '';
  const abs = Math.abs(Math.round(n));
  const whole = Math.floor(abs / 100);
  const rem = abs % 100;
  return `${sign}RM ${whole.toLocaleString('en-US')}${rem ? '.' + String(rem).padStart(2, '0') : ''}`;
}

export function parseRMToCents(text) {
  const cleaned = String(text || '').replace(/[^0-9.]/g, '');
  if (!cleaned || (cleaned.match(/\./g) || []).length > 1) return NaN;
  const value = Number(cleaned);
  if (!Number.isFinite(value)) return NaN;
  return Math.round(value * 100);
}

export function fmtPct(value, digits = 1) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '';
  return Number.isInteger(n) ? `${n}%` : `${n.toFixed(digits)}%`;
}

export function fmtDateTime(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleString('en-MY', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false });
}

export function fmtDate(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleDateString('en-MY', { day: 'numeric', month: 'short', year: 'numeric' });
}

export function displayName(pet) {
  if (pet.display_name) return pet.display_name;
  const raw = (pet.name || '').trim();
  if (raw) return raw;
  return pet.species === 'cat' ? 'Unnamed cat' : 'Unnamed dog';
}

export function minutesFromSeconds(seconds) {
  const s = Math.max(1, Number(seconds) || 1);
  if (s < 60) return `${Math.ceil(s)} seconds`;
  const m = Math.ceil(s / 60);
  if (m < 60) return `${m} minute${m === 1 ? '' : 's'}`;
  const h = Math.ceil(m / 60);
  return `${h} hour${h === 1 ? '' : 's'}`;
}

/* ------------------------------------------------------------------ visuals */
export function pawSvg(size = 28) {
  return svg('svg', { width: size, height: size, viewBox: '0 0 32 32', 'aria-hidden': 'true', focusable: 'false' },
    svg('ellipse', { cx: 16, cy: 21.5, rx: 7.5, ry: 6.2 }),
    svg('circle', { cx: 6.5, cy: 14.5, r: 3.2 }),
    svg('circle', { cx: 12.2, cy: 8.6, r: 3.4 }),
    svg('circle', { cx: 20, cy: 8.6, r: 3.4 }),
    svg('circle', { cx: 25.6, cy: 14.6, r: 3.2 }),
  );
}

export function arrowSvg(size = 16) {
  return svg('svg', { width: size, height: size, viewBox: '0 0 16 16', 'aria-hidden': 'true', focusable: 'false' },
    svg('path', { d: 'M2 8h11M9 3.5 13.5 8 9 12.5', fill: 'none', stroke: 'currentColor', 'stroke-width': '2', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
}

export function bandPill(band, riskPct, extraClass = '') {
  const info = BANDS[band] || { name: band };
  return el('span', { class: `pill pill--${band}${extraClass ? ' ' + extraClass : ''}` },
    el('span', { class: 'pill__dot', 'aria-hidden': 'true' }),
    `${info.name} · ${fmtPct(riskPct, 1)}`);
}

export function availabilityTag(availability) {
  if (availability === 'reserved') return el('span', { class: 'tag tag--reserved' }, 'Reserved');
  if (availability === 'medical_hold') return el('span', { class: 'tag tag--hold' }, 'Medical hold');
  return el('span', { class: 'tag tag--available' }, 'Available');
}

export function exampleTag(show) {
  return show ? el('span', { class: 'tag tag--example' }, 'Example activity') : null;
}

export function reasonChip(reason, { compact = false } = {}) {
  const up = reason.direction === 'up';
  return el('span', { class: `chip chip--${up ? 'up' : 'down'}${compact ? ' chip--compact' : ''}` },
    el('span', { class: 'sr-only' }, up ? 'Risk-raising factor: ' : 'Risk-lowering factor: '),
    el('span', { class: 'chip__arrow', 'aria-hidden': 'true' }, up ? '↑' : '↓'),
    el('span', { class: 'chip__text' }, reason.text));
}

export function photoBox(pet, { kind = 'thumb', className = '', eager = false } = {}) {
  const src = kind === 'hero' ? pet.hero : pet.thumb;
  const wrap = el('div', { class: `photo ${className}`.trim() });
  const name = displayName(pet);
  if (pet.has_photo && src) {
    wrap.append(el('img', {
      src, alt: `Photo of ${name}`, loading: eager ? 'eager' : 'lazy', decoding: 'async',
    }));
  } else {
    wrap.append(el('div', { class: 'photo__placeholder' },
      el('span', { class: 'photo__paw', 'aria-hidden': 'true' }, pawSvg(40)),
      el('span', { class: 'photo__placeholder-text' }, 'No photo on this listing yet')));
  }
  return wrap;
}

export function groupedBars(grouped) {
  const values = GROUPS.map((g) => ({ ...g, value: Number((grouped || {})[g.key] || 0) }));
  const maxAbs = Math.max(0.0001, ...values.map((v) => Math.abs(v.value)));
  const wrap = el('div', { class: 'bars' });
  for (const g of values) {
    const half = Math.max(1, Math.round((Math.abs(g.value) / maxAbs) * 50));
    const up = g.value >= 0;
    const fill = el('span', { class: `bars__fill bars__fill--${up ? 'up' : 'down'}` });
    fill.style.left = up ? '50%' : `${50 - half}%`;
    fill.style.width = `${half}%`;
    wrap.append(el('div', { class: 'bars__row' },
      el('span', { class: 'bars__label' }, g.label),
      el('span', { class: 'bars__track', 'aria-hidden': 'true' }, fill),
      el('span', { class: `bars__value bars__value--${up ? 'up' : 'down'}` },
        `${up ? '+' : '−'}${Math.abs(g.value).toFixed(2)}`)));
  }
  return wrap;
}

export function progressBar(value, max, label) {
  const pct = max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  const bar = el('div', {
    class: 'progress', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': String(max),
    'aria-valuenow': String(Math.min(Math.max(0, value), max)), 'aria-label': label,
  });
  const fill = el('span', { class: `progress__fill${pct >= 100 ? ' progress__fill--full' : ''}` });
  fill.style.width = `${pct.toFixed(1)}%`;
  bar.append(fill);
  return bar;
}

export function chipLink(text, href, { variant = 'secondary', icon = true } = {}) {
  return el('a', { class: `btn btn--${variant}`, href }, text, icon ? el('span', { class: 'btn__arrow', 'aria-hidden': 'true' }, '→') : null);
}

export function skeletonCards(n = 6) {
  const grid = el('div', { class: 'pet-grid', 'aria-hidden': 'true' });
  for (let i = 0; i < n; i += 1) {
    grid.append(el('div', { class: 'card skeleton-card' },
      el('div', { class: 'skeleton skeleton-card__photo' }),
      el('div', { class: 'skeleton-card__body' },
        el('div', { class: 'skeleton skeleton--line skeleton--short' }),
        el('div', { class: 'skeleton skeleton--line skeleton--title' }),
        el('div', { class: 'skeleton skeleton--pill' }),
        el('div', { class: 'skeleton skeleton--line' }),
        el('div', { class: 'skeleton skeleton--line skeleton--medium' }))));
  }
  return grid;
}

export function loadingBlock(label = 'Loading…') {
  return el('div', { class: 'state-panel', role: 'status' },
    el('span', { class: 'spinner', 'aria-hidden': 'true' }),
    el('p', null, label));
}

export function emptyState({ title, text, action }) {
  return el('div', { class: 'state-panel state-panel--empty' },
    el('h3', { class: 'state-panel__title' }, title),
    el('p', null, text),
    action || null);
}

export function errorState(message, onRetry) {
  return el('div', { class: 'state-panel state-panel--error', role: 'alert' },
    el('h3', { class: 'state-panel__title' }, 'Something went wrong'),
    el('p', null, message || 'Please try again.'),
    onRetry ? el('button', { class: 'btn btn--secondary', type: 'button', onclick: onRetry }, 'Try again') : null);
}

let toastTimer = null;
export function toast(message, tone = 'ok') {
  const region = document.getElementById('toast-region');
  if (!region) return;
  clearTimeout(toastTimer);
  clear(region);
  const box = el('div', { class: `toast toast--${tone}` }, message);
  region.append(box);
  toastTimer = setTimeout(() => { if (box.isConnected) box.remove(); }, 6500);
}

/* ------------------------------------------------------------------ form errors */
export function setFieldError(input, message) {
  if (!input) return;
  const errEl = document.getElementById(`${input.id}-error`);
  if (errEl) {
    errEl.textContent = message || '';
    errEl.hidden = !message;
  }
  if (message) {
    input.setAttribute('aria-invalid', 'true');
    if (errEl && input.getAttribute('aria-describedby') && !input.getAttribute('aria-describedby').split(/\s+/).includes(errEl.id)) {
      input.setAttribute('aria-describedby', `${input.getAttribute('aria-describedby')} ${errEl.id}`);
    }
  } else {
    input.removeAttribute('aria-invalid');
  }
}

export function clearFormErrors(root) {
  if (!root) return;
  root.querySelectorAll('.field__error').forEach((node) => { node.textContent = ''; node.hidden = true; });
  root.querySelectorAll('[aria-invalid="true"]').forEach((node) => node.removeAttribute('aria-invalid'));
  clearErrorSummary(root);
}

export function clearErrorSummary(root) {
  if (!root) return;
  root.querySelectorAll('.error-summary').forEach((n) => n.remove());
}

export function showErrorSummary(root, errors, title = 'There is a problem') {
  clearErrorSummary(root);
  const box = el('div', { class: 'error-summary', role: 'alert', tabindex: '-1', 'aria-labelledby': 'error-summary-title' });
  box.append(el('h2', { id: 'error-summary-title', class: 'error-summary__title' }, title));
  const list = el('ul', { class: 'error-summary__list' });
  for (const e of errors) {
    const li = el('li');
    if (e.fieldId) {
      const targetId = e.fieldId;
      li.append(el('a', {
        href: `#${targetId}`,
        onclick: (ev) => {
          ev.preventDefault();
          const target = document.getElementById(targetId);
          if (target) {
            target.focus({ preventScroll: false });
            if (target.scrollIntoView) target.scrollIntoView({ block: 'center', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
          }
        },
      }, e.message));
    } else {
      li.append(document.createTextNode(e.message));
    }
    list.append(li);
  }
  box.append(list);
  root.prepend(box);
  box.focus({ preventScroll: false });
  if (box.scrollIntoView) box.scrollIntoView({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
  return box;
}

/** Render server field errors next to inputs and as a focused error summary. */
export function showFieldErrors(root, fields, mapping, generalErrors = []) {
  const errors = [];
  for (const [field, message] of Object.entries(fields || {})) {
    const m = mapping[field];
    if (m) {
      const input = document.getElementById(m.id);
      if (input && m.errorInput) setFieldError(input, message);
      else if (input) setFieldError(input, message);
      errors.push({ fieldId: m.focusId || m.id, message: m.label ? `${m.label}: ${message}` : message });
    } else {
      errors.push({ message });
    }
  }
  for (const g of generalErrors) errors.push({ message: g });
  if (errors.length) showErrorSummary(root, errors);
  return errors;
}

export function field({ id, label, hint, errorId, control, className = '', optional = false, required = false, forId = null }) {
  const hintId = hint ? `${id}-hint` : null;
  const errId = errorId || `${id}-error`;
  const labelEl = el('label', { class: 'field__label', for: forId || id }, label,
    optional ? el('span', { class: 'field__optional' }, ' (optional)') : null);
  const ids = [hintId, errId].filter(Boolean).join(' ');
  if (control && control.setAttribute) control.setAttribute('aria-describedby', ids);
  const wrap = el('div', { class: `field ${className}`.trim() },
    labelEl,
    hint ? el('p', { class: 'field__hint', id: hintId }, hint) : null,
    el('p', { class: 'field__error', id: errId, hidden: true }),
    control);
  return wrap;
}

export function inlineError(id) {
  return el('p', { class: 'field__error', id, hidden: true });
}

export function fieldMessages(root, entries) {
  // entries: [{inputId (element id), message}]
  for (const { inputId, message } of entries) {
    const input = document.getElementById(inputId);
    if (input) setFieldError(input, message);
  }
}
