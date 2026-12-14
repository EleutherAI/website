// The rendered index includes every published post. Search never leaves the browser.
(() => {
  const form = document.querySelector('.blog-search');
  const results = document.querySelector('[data-results]');
  const source = document.querySelector('#post-index');
  if (!form || !source || !results) return;

  const { q, tag, sort } = form.elements;
  const defaults = document.querySelectorAll('[data-default]');
  const matches = results.querySelector('[data-matches]');
  const status = results.querySelector('[role=status]');
  const normalize = s => s.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase();
  const posts = Array.from(source.content.querySelectorAll('[data-published]'), row => ({
    row,
    title: row.querySelector('h2, h3').textContent.trim(),
    date: Number(row.dataset.published),
    topics: Array.from(row.querySelectorAll('[data-topic]'), a => a.dataset.topic),
    text: normalize(row.textContent)
  }));
  const collator = new Intl.Collator('en', { sensitivity: 'base', numeric: true });
  const topics = [...new Set(posts.flatMap(p => p.topics))].sort(collator.compare);
  for (const topic of topics) tag.add(new Option(topic, topic));

  function render() {
    const terms = normalize(q.value).trim().split(/\s+/).filter(Boolean);
    const active = Boolean(terms.length || tag.value || sort.value !== 'newest');
    for (const section of defaults) section.hidden = active;
    results.hidden = !active;
    if (!active) {
      matches.replaceChildren();
      return;
    }
    const filtered = posts.filter(p => (!tag.value || p.topics.includes(tag.value)) &&
      terms.every(term => p.text.includes(term)));
    filtered.sort((a, b) => {
      if (sort.value === 'oldest') return a.date - b.date;
      if (sort.value === 'title') return collator.compare(a.title, b.title);
      if (sort.value === 'tag') {
        const diff = collator.compare(a.topics[0] || '￿', b.topics[0] || '￿');
        if (diff) return diff;
      }
      return b.date - a.date;
    });
    matches.replaceChildren(...filtered.map(p => p.row));
    status.textContent = filtered.length ?
      filtered.length + (filtered.length === 1 ? ' post' : ' posts') :
      'No matching posts. Try another topic or reset the filters.';
  }

  function restore() {
    const params = new URLSearchParams(location.search);
    q.value = params.get('q') || '';
    tag.value = topics.find(t => normalize(t) === normalize(params.get('tag') || '')) || '';
    sort.value = params.get('sort') || 'newest';
    if (!sort.value) sort.value = 'newest';
    render();
  }

  function update() {
    render();
    const url = new URL(location.href);
    for (const field of [q, tag, sort]) {
      if (!field.value.trim() || (field === sort && field.value === 'newest')) {
        url.searchParams.delete(field.name);
      } else {
        url.searchParams.set(field.name, field.value.trim());
      }
    }
    if (location.protocol !== 'file:' && url.href !== location.href) {
      history.replaceState(null, '', url);
    }
  }

  form.addEventListener('input', update);
  form.addEventListener('submit', event => { event.preventDefault(); update(); });
  form.addEventListener('reset', event => {
    event.preventDefault();
    q.value = tag.value = '';
    sort.value = 'newest';
    update();
    q.focus();
  });
  window.addEventListener('popstate', restore);
  window.addEventListener('pageshow', restore);
  restore();
  form.hidden = false;
})();
