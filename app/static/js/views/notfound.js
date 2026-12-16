import { el, mount } from '../dom.js';

export function renderNotFound(root, ctx) {
  void ctx;
  mount(root, el('div', { class: 'container' },
    el('div', { class: 'notfound' },
      el('p', { class: 'notfound__code' }, '404 · page not found'),
      el('h1', null, 'This page has wandered off'),
      el('p', { class: 'lead' },
        'The address you followed isn’t part of Sponsor a Long-Stayer. The ranked feed, the fresh-listing scorer and the model card are all one click away.'),
      el('div', { class: 'form-actions' },
        el('a', { class: 'btn btn--primary', href: '/' }, 'Open the sponsor feed'),
        el('a', { class: 'btn btn--secondary', href: '/score' }, 'Score a fresh listing'),
        el('a', { class: 'btn btn--ghost', href: '/about' }, 'How it works')))));
}
