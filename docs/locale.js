const storageKey = 'AirQualityBench.language';
const supported = new Set(['zh', 'en']);
const listeners = new Set();

function initialLanguage() {
  const requested = new URL(location.href).searchParams.get('lang');
  if (supported.has(requested)) return requested;
  try {
    const saved = localStorage.getItem(storageKey);
    if (supported.has(saved)) return saved;
  } catch { /* The switch also works without local storage. */ }
  return 'en';
}

let language = initialLanguage();
function applyDocumentLanguage() {
  document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en';
}
applyDocumentLanguage();

export function getLanguage() { return language; }

export function onLanguageChange(callback) {
  listeners.add(callback);
  return () => listeners.delete(callback);
}

export function setLanguage(next) {
  if (!supported.has(next) || next === language) return;
  language = next;
  applyDocumentLanguage();
  try { localStorage.setItem(storageKey, next); } catch { /* Optional preference storage. */ }
  const url = new URL(location.href);
  url.searchParams.set('lang', next);
  history.replaceState(history.state, '', url);
  for (const listener of listeners) listener(next);
}

window.addEventListener('popstate', () => {
  const requested = new URL(location.href).searchParams.get('lang');
  if (supported.has(requested)) setLanguage(requested);
});
