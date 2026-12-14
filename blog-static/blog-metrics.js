// Only aggregate events. Never send search terms, query strings, emails or identifiers.
(() => {
  if (navigator.globalPrivacyControl || navigator.doNotTrack === '1') return;
  const script = document.currentScript;
  if (location.hostname !== script.dataset.host) return;
  const page = location.pathname;
  const body = document.querySelector('[data-post-body]');
  const seen = new Set();

  function channel() {
    if (new URLSearchParams(location.search).get('utm_medium') === 'email') return 'newsletter';
    if (!document.referrer) return 'direct';
    const host = new URL(document.referrer).hostname;
    if (host === location.hostname) return 'internal';
    if (/(^|\.)(google|bing|duckduckgo|search\.yahoo)\./.test(host)) return 'search';
    if (/(^|\.)(x\.com|t\.co|twitter\.com|bsky\.app|reddit\.com|linkedin\.com|news\.ycombinator\.com)$/.test(host)) return 'social';
    if (/(^|\.)(substack\.com|feedrabbit\.com|buttondown\.com)$/.test(host)) return 'newsletter';
    return 'other';
  }

  function count(event) {
    if (seen.has(event)) return;
    seen.add(event);
    fetch('/.netlify/functions/blog-metrics', {
      method: 'POST', credentials: 'omit', keepalive: true, referrerPolicy: 'no-referrer',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ page, event, channel: event === 'view' ? channel() : undefined })
    }).catch(() => {}); // Measurement must never block reading or navigation.
  }

  function start() {
    if (document.visibilityState !== 'visible') return;
    document.removeEventListener('visibilitychange', start);
    count('view');
    if (body) {
      const progress = () => {
        const rect = body.getBoundingClientRect();
        if (rect.height && rect.top + rect.height * 0.75 <= innerHeight) {
          count('depth75');
          window.removeEventListener('scroll', progress);
        }
      };
      window.addEventListener('scroll', progress, { passive: true });
      progress();
    }
  }

  document.addEventListener('visibilitychange', start);
  start();
  document.addEventListener('click', event => {
    const a = event.target.closest('a[href]');
    if (!a) return;
    if (a.dataset.alert) count(a.dataset.alert);
    else if (a.dataset.topic) count('topic');
    else if (body?.contains(a) && /^https?:$/.test(a.protocol) && a.origin !== location.origin) count('outbound');
  });
  document.querySelector('.blog-search')?.addEventListener('change', event => {
    if (event.target.name === 'tag' && event.target.value) count('topic');
  });
})();
