import { renderForecast } from './forecast.js';
import { renderLeaderboard } from './leaderboard.js';
import { renderDataset } from './dataset.js';
import { getLanguage, onLanguageChange, setLanguage } from './locale.js';
import { siteCopy, localizeShell } from './site-copy.js';

const icons = {
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  external: '<path d="M7 17 17 7M7 7h10v10"/>',
  search:'<circle cx="10" cy="10" r="6"/><path d="m15 15 5 5"/>',
  download:'<path d="M12 3v12m-4-4 4 4 4-4M5 15v5h14v-5"/>',
  github:'<path fill="currentColor" stroke="none" d="M12 .9a11.1 11.1 0 0 0-3.51 21.63c.56.1.76-.24.76-.54v-2.08c-3.1.67-3.75-1.32-3.75-1.32-.51-1.29-1.24-1.63-1.24-1.63-1.01-.7.08-.68.08-.68 1.12.08 1.7 1.15 1.7 1.15.99 1.7 2.59 1.21 3.22.93.1-.72.39-1.21.71-1.49-2.47-.28-5.07-1.23-5.07-5.49 0-1.21.43-2.2 1.15-2.97-.11-.28-.5-1.41.11-2.94 0 0 .94-.3 3.05 1.14a10.6 10.6 0 0 1 5.56 0c2.12-1.44 3.05-1.14 3.05-1.14.62 1.53.23 2.66.12 2.94a4.3 4.3 0 0 1 1.14 2.97c0 4.27-2.6 5.21-5.08 5.49.4.35.76 1.02.76 2.06v3.06c0 .3.2.65.77.54A11.1 11.1 0 0 0 12 .9z"/>'
};
function icon(name) {
  return `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]}</svg>`;
}
document.querySelectorAll('[data-icon]').forEach(el => el.innerHTML=icon(el.dataset.icon));
const fmt = n => n.toLocaleString('en-US');
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const dataCache = new Map();
function readData(name) {
  if (!dataCache.has(name)) {
    const request = fetch(new URL(`./data/${name}.json`, import.meta.url))
      .then(r => { if (!r.ok) throw new Error(`${name}: ${r.status}`); return r.json(); })
      .catch(error => {dataCache.delete(name); throw error;});
    dataCache.set(name, request);
  }
  return dataCache.get(name);
}

async function makeMap(host) {
  host.classList.add('atlas');
  host.innerHTML = `<svg class="atlas-map" viewBox="0 0 720 300" role="img" data-aria="map" aria-label="${siteCopy().map}">
      <g class="grid-lines">${[-120,-60,0,60,120].map(lon=>`<path d="M${2*(lon+180)} 0v282"/>`).join('')}${[60,30,0,-30].map(lat=>`<path d="M0 ${2*(82-lat)}h720"/>`).join('')}</g>
      <image href="./assets/world.svg" width="720" height="282"/>
      <g class="station-cloud"></g>
      <g class="grid-labels">${[[-120,'120°W'],[0,'0°'],[120,'120°E']].map(([lon,label])=>`<text x="${2*(lon+180)}" y="295">${label}</text>`).join('')}</g>
    </svg><figcaption class="atlas-key"><span class="map-dot"></span><span data-copy="stations">${siteCopy().stations}</span></figcaption>`;
  try {
    const {stations} = await readData('stations');
    if (!host.isConnected) return;
    const cloud = host.querySelector('.station-cloud');
    const dots=stations.map(([, lon, lat])=>{
      const x=((lon+180)*2).toFixed(1), y=((82-lat)*2).toFixed(1);
      return `M${x} ${y}h.04`;
    });
    cloud.innerHTML=`<path class="station-core" d="${dots.join('')}"/>`;
  } catch {
    const caption=host.querySelector('.atlas-key');
    caption.dataset.copy='mapError';
    caption.textContent=siteCopy().mapError;
  }
}

function hero(data) {
  const d = data.dataset;
  const deepCount = data.models.filter(m => Object.keys(m.scores).length).length;
  const baseCount = data.baselines?.length || 0;
  const modelDisplay = baseCount ? `${deepCount}<small class="hero-stat-sub">+${baseCount}</small>` : `${deepCount}`;
  return `<section class="hero" aria-labelledby="hero-title">
    <div class="hero-copy">
      <h1 id="hero-title" data-copy="heroTitle"></h1>
      <p class="hero-intro"></p>
      <dl class="hero-stats">
        <div><dt data-copy="stations"></dt><dd>${fmt(d.stationCount)}</dd></div>
        <div><dt data-copy="pollutants"></dt><dd>${d.pollutants.length}</dd></div>
        <div><dt data-copy="models"></dt><dd>${modelDisplay}</dd></div>
      </dl>
    </div><figure class="hero-map"></figure></section>`;
}

function setupContents() {
  const contents=document.querySelector('.contents');
  const links=contents.querySelectorAll('a');
  for(const link of links) link.onclick=()=>{
    contents.open=false;
    const section=document.getElementById(link.hash.slice(1));
    section?.focus({preventScroll:true});
  };
  document.addEventListener('click',event=>{
    if(contents.open&&!contents.contains(event.target))contents.open=false;
  });
  contents.addEventListener('keydown',event=>{
    if(event.key==='Escape') {
      contents.open=false;
      contents.querySelector('summary').focus();
    }
  });
  const navLinks = [...document.querySelectorAll('.primary-nav a')];
  const sections = navLinks.map(a => document.getElementById(a.hash.slice(1))).filter(Boolean);
  if (sections.length) {
    const setActive = id => {
      for (const a of navLinks) {
        if (a.hash === `#${id}`) a.setAttribute('aria-current', 'location');
        else a.removeAttribute('aria-current');
      }
    };
    const updateActive = () => {
      if (window.scrollY < 140) { setActive(null); return; }
      const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 40;
      if (atBottom) { setActive(sections.at(-1).id); return; }
      const offset = Math.min(280, window.innerHeight * 0.34);
      let activeId = null;
      for (const sec of sections) {
        if (sec.getBoundingClientRect().top <= offset) activeId = sec.id;
      }
      setActive(activeId);
    };
    window.addEventListener('scroll', updateActive, { passive: true });
    updateActive();
  }
}

async function renderPage() {
  const initialHash=location.hash;
  const overview=document.querySelector('#overview');
  const board=document.querySelector('#leaderboard');
  const dataset=document.querySelector('#dataset');
  const replay=renderForecast(document.querySelector('#forecast'));
  try {
    const data=await readData('benchmark');
    overview.innerHTML=hero(data);
    makeMap(overview.querySelector('.hero-map'));
    const refreshBoard=renderLeaderboard(board,data);
    function refreshDataSections() {
      overview.querySelector('.hero-intro').textContent=siteCopy().heroText(data.dataset.years[0],data.dataset.years.at(-1));
      refreshBoard();
      renderDataset(dataset,data);
    }
    localizeShell(overview);
    localizeShell(board);
    refreshDataSections();
    onLanguageChange(refreshDataSections);
  } catch(error) {
    overview.innerHTML=`<p class="empty" role="alert" data-copy="loadError">${siteCopy().loadError}</p>`;
    console.error(error);
  }
  await replay;
  if(initialHash&&initialHash===location.hash) {
    document.getElementById(initialHash.slice(1))?.scrollIntoView();
  }
}
function updatePageLanguage() {
  localizeShell();
  document.title=siteCopy().pageTitle;
  document.querySelector('meta[name="description"]').content=siteCopy().description;
  for(const button of document.querySelectorAll('[data-lang]')) {
    button.setAttribute('aria-pressed',String(button.dataset.lang===getLanguage()));
  }
}
for(const button of document.querySelectorAll('[data-lang]')) {
  button.addEventListener('click',()=>setLanguage(button.dataset.lang));
}
onLanguageChange(updatePageLanguage);
updatePageLanguage();
setupContents();
renderPage();
