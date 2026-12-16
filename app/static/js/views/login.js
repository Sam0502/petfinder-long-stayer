import { api, ApiError } from '../api.js';
import { session, loadSession } from '../session.js';
import {
  el, mount, field, setFieldError, clearFormErrors, showErrorSummary, showFieldErrors, toast,
} from '../dom.js';

const DEMO_ACCOUNTS = [
  {
    email: 'rescuer1@demo.local', password: 'demo-rescuer',
    name: 'Riverside Paws Rescue', meta: 'Large load · 21 listings · Shelter, Kuala Lumpur',
  },
  {
    email: 'rescuer5@demo.local', password: 'demo-rescuer',
    name: 'Two-Paws Foster Home', meta: 'Medium load · 8 listings · Foster home, Selangor',
  },
  {
    email: 'rescuer7@demo.local', password: 'demo-rescuer',
    name: 'Auntie Mei’s Rescue', meta: 'Single listing · 1 pet · Individual rescuer, Selangor',
  },
  {
    email: 'rescuer8@demo.local', password: 'demo-rescuer',
    name: 'Kampung Kitten Care', meta: 'Single listing · 1 pet · Individual rescuer, Selangor',
  },
  {
    email: 'admin@demo.local', password: 'demo-admin',
    name: 'Platform team (admin)', meta: 'Admin · pledge ledger, simulated refunds & review queue',
  },
];

export function safeNext(raw, fallback = '/') {
  const value = String(raw || '');
  if (!value.startsWith('/') || value.startsWith('//') || value.startsWith('/\\')) return fallback;
  if (value.startsWith('/api/') || value.startsWith('/static/') || value.startsWith('/assets/')) return fallback;
  return value;
}

export function homeFor(user) {
  if (!user) return '/rescuer/login';
  return user.role === 'admin' ? '/admin' : '/rescuer';
}

const FIELD_MAP = {
  email: { id: 'login-email', label: 'Email' },
  password: { id: 'login-password', label: 'Password' },
};

export async function renderLogin(root, ctx) {
  const params = new URLSearchParams(window.location.search);
  const nextParam = params.get('next');
  const nextUrl = safeNext(nextParam, '');

  if (!session.user) await loadSession();
  if (ctx.signal.aborted) return;

  if (session.user) {
    const user = session.user;
    const target = nextUrl || homeFor(user);
    if (user.role === 'admin' && nextUrl.startsWith('/rescuer') && !nextUrl.startsWith('/rescuer/login')) {
      ctx.navigate('/admin', { replace: true });
    } else {
      ctx.navigate(target, { replace: true });
    }
    return;
  }

  const emailInput = el('input', {
    type: 'email', id: 'login-email', name: 'email', autocomplete: 'username', inputmode: 'email',
    spellcheck: 'false', maxlength: '254', required: true, 'aria-describedby': 'login-email-hint login-email-error',
  });
  const passwordInput = el('input', {
    type: 'password', id: 'login-password', name: 'password', autocomplete: 'current-password',
    maxlength: '200', required: true, 'aria-describedby': 'login-password-error',
  });
  const toggleBtn = el('button', {
    type: 'button', class: 'password-toggle', id: 'password-toggle', 'aria-pressed': 'false',
    'aria-controls': 'login-password', 'aria-label': 'Show password',
  }, 'Show');
  toggleBtn.addEventListener('click', () => {
    const showing = passwordInput.type === 'text';
    passwordInput.type = showing ? 'password' : 'text';
    toggleBtn.setAttribute('aria-pressed', showing ? 'false' : 'true');
    toggleBtn.setAttribute('aria-label', showing ? 'Show password' : 'Hide password');
    toggleBtn.textContent = showing ? 'Show' : 'Hide';
    passwordInput.focus();
  });

  const form = el('form', { class: 'card card--pad', id: 'login-form', novalidate: true, 'aria-label': 'Rescuer and admin sign in' },
    el('h2', { class: 'card__title' }, 'Sign in'),
    el('p', { class: 'muted small' }, 'For demo rescuers and the platform admin. Donors never need an account to sponsor a long-stayer.'),
    field({ id: 'login-email', label: 'Email', control: emailInput, required: true, hint: 'Use one of the demo accounts on the right, or type its address.' }),
    el('div', { class: 'field' },
      el('label', { class: 'field__label', for: 'login-password' }, 'Password'),
      el('div', { class: 'password-wrap' }, passwordInput, toggleBtn),
      el('p', { class: 'field__error', id: 'login-password-error', hidden: true })),
    el('div', { class: 'form-actions' },
      el('button', { type: 'submit', class: 'btn btn--primary', id: 'login-submit' }, 'Sign in')));
  // Keep a hint id referenced by the email input.
  const emailField = form.querySelector('#login-email').closest('.field');
  emailField.querySelector('.field__hint').id = 'login-email-hint';

  const demoList = el('div', { class: 'demo-accounts__list' });
  const demoCard = el('aside', { class: 'card demo-accounts', 'aria-labelledby': 'demo-accounts-title' },
    el('h2', { id: 'demo-accounts-title' }, 'Demo accounts'),
    el('p', { class: 'demo-accounts__sub' }, 'One click fills the email and password. Then press Sign in.'),
    demoList,
    el('p', { class: 'demo-accounts__note' },
      'These accounts exist only in this hackathon demo. Rescuer accounts see only their own listings; the admin sees the full pledge ledger and the review queue.'));

  for (const acct of DEMO_ACCOUNTS) {
    const fillBtn = el('button', { type: 'button', class: 'btn btn--secondary btn--small', 'aria-label': `Fill sign-in for ${acct.name} (${acct.email})` }, 'Fill');
    fillBtn.addEventListener('click', () => {
      emailInput.value = acct.email;
      passwordInput.value = acct.password;
      clearFormErrors(form);
      toast(`Filled the ${acct.name} demo account — press Sign in to continue.`);
      const submit = document.getElementById('login-submit');
      if (submit) submit.focus();
    });
    const text = el('div', null,
      el('span', { class: 'demo-account__name' }, acct.name),
      el('span', { class: 'demo-account__meta' }, acct.meta),
      el('span', { class: 'demo-account__meta' }, `${acct.email} · password ${acct.password}`));
    demoList.append(el('div', { class: 'demo-account' }, text, fillBtn));
  }

  function validateLocal() {
    const fields = {};
    const email = emailInput.value.trim();
    if (!email) fields.email = 'Enter your email address.';
    else if (!/^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$/.test(email)) fields.email = 'Enter an email address in the correct format, like name@example.com.';
    if (!passwordInput.value) fields.password = 'Enter your password.';
    return fields;
  }

  let pending = false;
  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    if (pending) return;
    clearFormErrors(form);
    const local = validateLocal();
    if (Object.keys(local).length) {
      setFieldError(emailInput, local.email || '');
      setFieldError(passwordInput, local.password || '');
      const entries = Object.entries(local).map(([k, msg]) => ({ fieldId: FIELD_MAP[k].id, message: `${FIELD_MAP[k].label}: ${msg}` }));
      showErrorSummary(form, entries, 'Please check the highlighted fields');
      return;
    }
    pending = true;
    const submit = document.getElementById('login-submit');
    submit.disabled = true;
    submit.setAttribute('aria-disabled', 'true');
    submit.textContent = 'Signing in…';
    try {
      const res = await api('/api/auth/login', {
        method: 'POST',
        body: { email: emailInput.value.trim(), password: passwordInput.value },
        signal: ctx.signal,
      });
      if (ctx.signal.aborted) return;
      session.user = res.user;
      ctx.setUser(res.user);
      toast(`Signed in as ${res.user.display_name}.`);
      const target = nextUrl || homeFor(res.user);
      if (res.user.role === 'admin' && target.startsWith('/rescuer')) ctx.navigate('/admin', { replace: true });
      else ctx.navigate(target, { replace: true });
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      pending = false;
      submit.disabled = false;
      submit.removeAttribute('aria-disabled');
      submit.textContent = 'Sign in';
      if (e instanceof ApiError && e.fields) {
        if (e.fields.email) setFieldError(emailInput, e.fields.email);
        if (e.fields.password) setFieldError(passwordInput, e.fields.password);
        showFieldErrors(form, e.fields, FIELD_MAP);
      } else if (e instanceof ApiError && e.status === 401) {
        setFieldError(passwordInput, 'Email or password is incorrect.');
        showErrorSummary(form, [{ fieldId: 'login-password', message: 'Email or password is incorrect. Use a demo account below or check the password.' }], 'Sign-in failed');
      } else {
        showErrorSummary(form, [{ message: (e && e.message) || 'We couldn’t sign you in right now. Please try again.' }], 'Sign-in failed');
      }
    }
  });

  mount(root, el('div', { class: 'container' },
    el('header', { class: 'page-head' },
      el('p', { class: 'eyebrow' }, 'Rescuer & admin access'),
      el('h1', null, 'Sign in to the demo'),
      el('p', { class: 'lead' }, 'Rescuers open their triage queue to pause listings and post updates (which release allocated pledges). The admin sees the ledger, refunds and review flags.')),
    el('div', { class: 'login-layout' }, form, demoCard)));
}
