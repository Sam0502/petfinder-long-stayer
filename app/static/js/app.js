import { session, loadSession, signOut } from './session.js';
import { el, mount, clear, svg, pawSvg, toast } from './dom.js';
import { renderFeed } from './views/feed.js';
import { renderPet } from './views/pet.js';
import { renderCheckout } from './views/checkout.js';
import { renderReceipt } from './views/receipt.js';
import { renderLogin } from './views/login.js';
import { renderRescuer } from './views/rescuer.js';
import { renderAdmin } from './views/admin.js';
import { renderSponsors } from './views/sponsors.js';
import { renderScore } from './views/score.js';
import { renderAbout } from './views/about.js';
import { renderNotFound } from './views/notfound.js';

const BANNER_KEY = 'sld-demo-banner-dismissed';

/* ------------------------------------------------------------------ demo banner */
function bannerDismissed() {
  try { return window.sessionStorage.getItem(BANNER_KEY) === '1'; } catch (e) { return false; }
}

function dismissBanner() {
  try { window.sessionStorage.setItem(BANNER_KEY, '1'); } catch (e) { /* ignore */ }
}

function renderBanner() {
  const host = document.getElementById('banner-root');
  if (!host) return;
  if (bannerDismissed()) { clear(host); return; }
  const closeBtn = el('button', {
    type: 'button', class: 'demo-banner__close', id: 'demo-banner-close', 'aria-label': 'Dismiss demo notice',
  }, '×');
  closeBtn.addEventListener('click', () => {
    dismissBanner();
    clear(host);
  });
  mount(host, el('div', { class: 'demo-banner', role: 'note', 'aria-label': 'Demo notice' },
    el('div', { class: 'container demo-banner__inner' },
      el('span', null,
        el('strong', null, 'Demo'), ' · competition test listings · simulated payments · no real money moves.'),
      closeBtn)));
}

/* ------------------------------------------------------------------ header */
let headerEl = null;
let actionsEl = null;
let navEl = null;
let toggleBtn = null;
let toggleLabel = null;
let hamburgerPath = null;
let navOpen = false;

function setNavOpen(open) {
  navOpen = Boolean(open);
  if (!navEl || !toggleBtn) return;
  navEl.classList.toggle('is-open', navOpen);
  toggleBtn.setAttribute('aria-expanded', navOpen ? 'true' : 'false');
  toggleBtn.setAttribute('aria-label', navOpen ? 'Close menu' : 'Open menu');
  if (toggleLabel) toggleLabel.textContent = navOpen ? 'Close' : 'Menu';
  if (hamburgerPath) {
    hamburgerPath.setAttribute('d', navOpen ? 'M3 3l10 10M13 3 3 13' : 'M2 4h12M2 8h12M2 12h12');
  }
}

function closeNav() {
  if (navOpen) setNavOpen(false);
}

function renderNavActions() {
  if (!actionsEl) return;
  clear(actionsEl);
  const user = session.user;
  const path = window.location.pathname;
  if (!user) {
    actionsEl.append(el('a', {
      class: 'btn btn--primary btn--small', href: '/rescuer/login',
      'aria-current': path === '/rescuer/login' ? 'page' : null,
    }, 'Rescuer sign in'));
    return;
  }
  const isAdmin = user.role === 'admin';
  const home = isAdmin ? '/admin' : '/rescuer';
  const label = isAdmin ? 'Admin ledger' : 'My queue';
  const onHome = path === home || path.startsWith(`${home}/`);
  actionsEl.append(
    el('a', {
      class: 'btn btn--secondary btn--small', href: home,
      'aria-current': onHome ? 'page' : null,
    }, label),
    el('span', { class: 'nav-user', title: `${user.display_name} · ${user.email}` }, user.display_name),
    el('button', { type: 'button', class: 'btn btn--ghost btn--small', id: 'nav-signout' }, 'Sign out'));
  const btn = actionsEl.querySelector('#nav-signout');
  if (btn) {
    btn.addEventListener('click', async () => {
      btn.disabled = true;
      await signOut();
      renderNavActions();
      updateNav(currentNavKey);
      toast('Signed out.');
      if (path === '/rescuer' || path === '/admin' || (path.startsWith('/rescuer/') && path !== '/rescuer/login')) {
        navigate('/', { replace: true });
      }
    });
  }
}

function renderHeader() {
  const host = document.getElementById('header-root');
  if (!host) return;
  const brand = el('a', { class: 'brand', href: '/' },
    el('span', { class: 'brand__mark', 'aria-hidden': 'true' }, pawSvg(26)),
    el('span', null,
      el('span', { class: 'brand__name' }, 'Sponsor a Long-Stayer'),
      el('span', { class: 'brand__tag' }, 'PetFinder.my · AI Fur Good demo')));

  hamburgerPath = svg('path', {
    d: 'M2 4h12M2 8h12M2 12h12', fill: 'none', stroke: 'currentColor', 'stroke-width': '2',
    'stroke-linecap': 'round', 'stroke-linejoin': 'round',
  });
  const hamburger = svg('svg', { viewBox: '0 0 16 16', 'aria-hidden': 'true', focusable: 'false' }, hamburgerPath);
  toggleLabel = el('span', null, 'Menu');
  toggleBtn = el('button', {
    type: 'button', class: 'nav-toggle', id: 'nav-toggle', 'aria-expanded': 'false',
    'aria-controls': 'primary-nav', 'aria-label': 'Open menu',
  }, hamburger, toggleLabel);
  toggleBtn.addEventListener('click', () => setNavOpen(!navOpen));

  const links = [
    ['feed', '/', 'Sponsor feed'],
    ['score', '/score', 'Try the model'],
    ['about', '/about', 'How it works'],
    ['sponsors', '/sponsors', 'Mock sponsors'],
  ];
  const list = el('ul', { class: 'primary-nav__list' },
    links.map(([key, href, label]) => el('li', null,
      el('a', { class: 'nav-link', href, 'data-nav': key }, label))));
  actionsEl = el('div', { class: 'primary-nav__actions', id: 'nav-actions' });
  navEl = el('nav', { class: 'primary-nav', id: 'primary-nav', 'aria-label': 'Primary' }, list, actionsEl);

  const header = el('header', { class: 'site-header' },
    el('div', { class: 'container site-header__inner' }, brand, toggleBtn, navEl));
  mount(host, header);
  headerEl = header;
  renderNavActions();
  updateNav(currentNavKey);
}

let currentNavKey = null;

function updateNav(activeKey) {
  currentNavKey = activeKey;
  if (!headerEl) return;
  headerEl.querySelectorAll('.nav-link').forEach((a) => {
    if (activeKey && a.dataset.nav === activeKey) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
}

document.addEventListener('click', (ev) => {
  if (navOpen && headerEl && !headerEl.contains(ev.target)) closeNav();
});
document.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape' && navOpen) {
    setNavOpen(false);
    if (toggleBtn) toggleBtn.focus();
  }
});

/* ------------------------------------------------------------------ router */
function decodeSegment(value) {
  try { return decodeURIComponent(value); } catch (e) { return value; }
}

const ROUTES = [
  {
    re: /^\/$/, nav: 'feed', title: 'Sponsor a Long-Stayer — ranked sponsor feed for pets who wait',
    view: (root, ctx) => renderFeed(root, ctx),
  },
  {
    re: /^\/pet\/([^/]+)\/?$/, nav: 'feed', title: 'Long-stayer · Sponsor a Long-Stayer',
    view: (root, ctx, m) => renderPet(root, ctx, decodeSegment(m[1])),
  },
  {
    re: /^\/checkout\/([^/]+)\/?$/, nav: 'feed', title: 'Simulated checkout · Sponsor a Long-Stayer',
    view: (root, ctx, m) => renderCheckout(root, ctx, decodeSegment(m[1])),
  },
  {
    re: /^\/receipt\/([^/]+)\/?$/, nav: 'feed', title: 'Simulated receipt · Sponsor a Long-Stayer',
    view: (root, ctx, m) => renderReceipt(root, ctx, decodeSegment(m[1])),
  },
  {
    re: /^\/rescuer\/login\/?$/, nav: null, title: 'Sign in · Sponsor a Long-Stayer',
    view: (root, ctx) => renderLogin(root, ctx),
  },
  {
    re: /^\/rescuer\/?$/, nav: null, title: 'Triage queue · Sponsor a Long-Stayer',
    view: (root, ctx) => renderRescuer(root, ctx),
  },
  {
    re: /^\/admin\/?$/, nav: null, title: 'Platform ledger · Sponsor a Long-Stayer',
    view: (root, ctx) => renderAdmin(root, ctx),
  },
  {
    re: /^\/sponsors\/?$/, nav: 'sponsors', title: 'Mock sponsors · Sponsor a Long-Stayer',
    view: (root, ctx) => renderSponsors(root, ctx),
  },
  {
    re: /^\/score\/?$/, nav: 'score', title: 'Try the model · Sponsor a Long-Stayer',
    view: (root, ctx) => renderScore(root, ctx),
  },
  {
    re: /^\/about\/?$/, nav: 'about', title: 'How it works · Sponsor a Long-Stayer',
    view: (root, ctx) => renderAbout(root, ctx),
  },
];

const NOT_FOUND_ROUTE = {
  re: /$^/, nav: null, title: 'Page not found · Sponsor a Long-Stayer',
  view: (root, ctx) => renderNotFound(root, ctx),
};

function matchRoute(pathname) {
  for (const route of ROUTES) {
    const m = pathname.match(route.re);
    if (m) return { route, match: m };
  }
  return { route: NOT_FOUND_ROUTE, match: null };
}

let routeSeq = 0;
let currentController = null;
let cleanups = [];

function focusMainHeading() {
  const root = document.getElementById('app');
  if (!root) return;
  const heading = root.querySelector('h1');
  if (heading) {
    if (!heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
    heading.focus({ preventScroll: true });
  } else {
    const main = document.getElementById('main');
    if (main) main.focus({ preventScroll: true });
  }
}

async function handleRoute({ focus = true, scrollTop = false } = {}) {
  const seq = ++routeSeq;
  if (currentController) currentController.abort();
  const oldCleanups = cleanups;
  cleanups = [];
  for (const fn of oldCleanups) {
    try { fn(); } catch (e) { /* ignore cleanup errors */ }
  }
  const controller = new AbortController();
  currentController = controller;

  const pathname = window.location.pathname || '/';
  const { route, match } = matchRoute(pathname);
  closeNav();
  updateNav(route.nav);
  document.title = route.title;
  if (scrollTop) window.scrollTo(0, 0);

  const root = document.getElementById('app');
  if (!root) return;
  const ctx = {
    signal: controller.signal,
    state: window.history.state || null,
    onCleanup(fn) {
      if (controller.signal.aborted) {
        try { fn(); } catch (e) { /* ignore */ }
      } else {
        cleanups.push(fn);
      }
    },
    setUser(user) {
      session.user = user || null;
      renderNavActions();
      updateNav(currentNavKey);
    },
    navigate,
  };

  root.setAttribute('aria-busy', 'true');
  try {
    await route.view(root, ctx, match);
  } catch (e) {
    if (e && e.name === 'AbortError') return;
    if (seq !== routeSeq || controller.signal.aborted) return;
    console.error('route failed', e);
    clear(root);
    const box = el('div', { class: 'container' },
      el('div', { class: 'state-panel state-panel--error', role: 'alert' },
        el('h1', { class: 'state-panel__title', tabindex: '-1' }, 'Something went wrong'),
        el('p', null, 'This page could not be shown. Please try again.'),
        el('button', { type: 'button', class: 'btn btn--secondary', onclick: () => handleRoute({ focus: false }) }, 'Reload this page')));
    root.append(box);
    root.setAttribute('aria-busy', 'false');
    const h = box.querySelector('h1');
    if (h) h.focus({ preventScroll: true });
    return;
  }
  if (seq !== routeSeq || controller.signal.aborted) return;
  root.setAttribute('aria-busy', 'false');
  if (focus) focusMainHeading();
}

function navigate(path, { replace = false, state = null } = {}) {
  try {
    if (replace) window.history.replaceState(state, '', path);
    else window.history.pushState(state, '', path);
  } catch (e) {
    window.location.href = path;
    return;
  }
  return handleRoute({ focus: true, scrollTop: true });
}

document.addEventListener('click', (ev) => {
  if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
  const target = ev.target;
  const anchor = target && target.closest ? target.closest('a[href]') : null;
  if (!anchor) return;
  if (anchor.target && anchor.target !== '_self') return;
  if (anchor.hasAttribute('download')) return;
  const href = anchor.getAttribute('href');
  if (!href || href.startsWith('#') || href.startsWith('mailto:') || href.startsWith('tel:') || href.startsWith('javascript:')) return;
  let url;
  try { url = new URL(anchor.href, window.location.href); } catch (e) { return; }
  if (url.origin !== window.location.origin) return;
  if (url.pathname.startsWith('/static/') || url.pathname.startsWith('/assets/') || url.pathname.startsWith('/api/')) return;
  if (url.pathname === window.location.pathname && url.search === window.location.search && url.hash) return;
  ev.preventDefault();
  closeNav();
  navigate(url.pathname + url.search + url.hash);
});

window.addEventListener('popstate', () => {
  handleRoute({ focus: true, scrollTop: false });
});

/* ------------------------------------------------------------------ boot */
async function boot() {
  renderBanner();
  renderHeader();
  try {
    await loadSession();
  } catch (e) {
    session.user = null;
  }
  renderNavActions();
  updateNav(currentNavKey);
  await handleRoute({ focus: false, scrollTop: false });
}

boot();
