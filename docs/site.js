import { renderForecast } from './forecast.js';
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
  const d=data.dataset;
  return `<section class="hero" aria-labelledby="hero-title">
    <div class="hero-copy">
      <h1 id="hero-title" data-copy="heroTitle"></h1>
      <p class="hero-intro"></p>
      <dl class="hero-stats">
        <div><dt data-copy="stations"></dt><dd>${fmt(d.stationCount)}</dd></div>
        <div><dt data-copy="pollutants"></dt><dd>${d.pollutants.length}</dd></div>
        <div><dt data-copy="models"></dt><dd>${data.models.filter(m => Object.keys(m.scores).length).length}</dd></div>
      </dl>
    </div><figure class="hero-map"></figure></section>`;
}

function rowsAt(data,h) {
  return data.models.filter(m => m.scores[h]).map(m => ({id: m.id, name: m.name, ...m.scores[h]}))
    .sort((a,b) => a.rank-b.rank);
}
function pollutantDetail(row, pollutants, words, colSpan) {
  const metrics = pollutants.map(({id, label}) => `
    <div><dt>${esc(label)}</dt><dd>${row.pollutantMae[id].toFixed(5)}</dd></div>`).join('');
  return `<tr class="detail-row"><td colspan="${colSpan}">
    <section id="model-detail-${esc(row.id)}" aria-label="${esc(words.detailLabel(row.name))}">
      <h3>${words.pollutantMetric}</h3>
      <dl class="pollutant-values">${metrics}</dl>
      <p>${words.pollutantNote}</p>
      <dl class="mobile-counts">
        <div><dt>Macro NRMSE</dt><dd>${row.macroNrmse.toFixed(5)}</dd></div>
        <div><dt>${words.origins}</dt><dd>${fmt(row.testOrigins)}</dd></div>
        <div><dt>${words.targets}</dt><dd>${fmt(row.validTargets)}</dd></div>
      </dl>
    </section></td></tr>`;
}

function drawTable(host, rows, pollutants, openId, emptyText, maxNmae, colSpan) {
  const w = siteCopy();
  const body = rows.map(r => {
    const isOpen = r.id === openId;
    const barPct = maxNmae > 0 ? Math.max(8, Math.min(100, (r.macroNmae / maxNmae) * 100)).toFixed(1) : '0';
    return `<tr class="model-row rank-${r.rank}${isOpen ? ' is-open' : ''}">
      <td><span class="position pos-${r.rank}">${r.rank}</span></td>
      <th scope="row"><button type="button" class="model-toggle" data-detail-model="${esc(r.id)}"
        aria-label="${esc(w.detailLabel(r.name))}" aria-expanded="${isOpen}"
        ${isOpen ? `aria-controls="model-detail-${esc(r.id)}"` : ''}>${esc(r.name)}</button></th>
      <td class="num main-score"><span class="score-cell"><span class="score-bar" aria-hidden="true"><span style="width:${barPct}%"></span></span><span>${r.macroNmae.toFixed(5)}</span></span></td><td class="num sub-score">${r.macroNrmse.toFixed(5)}</td>
      <td class="num">${fmt(r.testOrigins)}</td><td class="num">${fmt(r.validTargets)}</td></tr>
      ${isOpen ? pollutantDetail(r, pollutants, w, colSpan) : ''}`;
  }).join('');
  host.innerHTML=`<div class="table-scroll"><table aria-label="${w.table}" aria-describedby="origin-note"><thead><tr>
    <th scope="col">${w.rank}</th><th scope="col">${w.model}</th><th scope="col" class="num">Macro NMAE ↓</th>
    <th scope="col" class="num">Macro NRMSE</th><th scope="col" class="num">${w.origins}</th><th scope="col" class="num">${w.targets}</th>
    </tr></thead><tbody>${body}</tbody></table></div>${rows.length?'':`<p class="empty" role="status">${emptyText}</p>`}`;
}

function downloadScores(rows, horizon, pollutants) {
  const lines = [[
    'rank', 'model', 'horizon_hours', 'macro_nmae', 'macro_nrmse', 'test_origins', 'valid_targets',
    ...pollutants.map(p => `mae_${p.id}`),
  ], ...rows.map(r => [
    r.rank, r.name, horizon, r.macroNmae, r.macroNrmse, r.testOrigins, r.validTargets,
    ...pollutants.map(p => r.pollutantMae[p.id]),
  ])];
  const value=lines.map(line=>line.map(c=>`"${String(c).replaceAll('"','""')}"`).join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob(['\uFEFF'+value],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download=`AirQualityBench-${horizon}h.csv`;a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1200);
}

function leaderboard(host,data) {
  let currentHorizon = data.horizons.includes(24) ? 24 : data.horizons.at(-1);
  host.innerHTML=`<div class="section-heading"><div><h2 id="rank-title" data-copy="leaderboard"></h2>
    <p data-copy="rankingText"></p></div>
    <button type="button" class="secondary-btn download">${icon('download')} <span data-copy="export"></span></button></div>
    <div class="full-table panel"><div class="rank-tools">
    <div class="horizon-group"><span id="horizon-label" data-copy="horizon"></span>
    <div class="horizon-pills" role="group" aria-labelledby="horizon-label">${data.horizons.map(h=>`<button type="button" data-horizon="${h}" aria-pressed="${h===currentHorizon}">${h} h</button>`).join('')}</div></div>
    <label class="search">${icon('search')}<input type="search" data-aria="search"></label></div>
    <p class="origin-note" id="origin-note"></p>
    <div class="board-table"></div><div class="board-foot"><span class="board-count" role="status"></span>
    <button class="expand-rows" type="button"></button></div></div>`;
  const table=host.querySelector('.board-table'), count=host.querySelector('.board-count');
  const search=host.querySelector('input'), expand=host.querySelector('.expand-rows');
  const horizonButtons=[...host.querySelectorAll('[data-horizon]')];
  const origins = host.querySelector('.origin-note'), download = host.querySelector('.download');
  const pollutants = data.dataset.pollutants;
  const narrowTable = window.matchMedia('(max-width: 760px)');
  const previewCount=6;
  let expanded=false, openId=null;
  function filtered(allRows) {
    const query=search.value.trim().toLowerCase();
    return allRows.filter(r=>r.name.toLowerCase().includes(query)||r.id.toLowerCase().includes(query));
  }
  function update() {
    const allRows = rowsAt(data, String(currentHorizon));
    const maxNmae = allRows.length ? Math.max(...allRows.map(r => r.macroNmae)) : 0;
    const rows=filtered(allRows), visible=expanded||search.value.trim()?rows:rows.slice(0,previewCount);
    if (!visible.some(r => r.id === openId)) openId = null;
    const w=siteCopy();
    drawTable(table, visible, pollutants, openId, allRows.length ? w.empty : w.noScores, maxNmae, narrowTable.matches ? 3 : 6);
    const originCounts = allRows.map(r => r.testOrigins);
    origins.hidden = originCounts.length === 0;
    origins.textContent = '';
    if (originCounts.length) {
      const minimum = Math.min(...originCounts), maximum = Math.max(...originCounts);
      origins.textContent = minimum === maximum
        ? w.sharedOrigins(currentHorizon, fmt(minimum))
        : w.mixedOrigins(currentHorizon, fmt(minimum), fmt(maximum));
    }
    for (const btn of horizonButtons) {
      btn.setAttribute('aria-pressed', String(Number(btn.dataset.horizon) === currentHorizon));
    }
    count.textContent=w.count(visible.length,allRows.length);
    expand.hidden=rows.length<=previewCount||Boolean(search.value.trim());
    expand.textContent=expanded?w.collapse:w.expand(rows.length);
    expand.setAttribute('aria-expanded',String(expanded));
    download.disabled = rows.length === 0;
    download.title = w.exportLabel(rows.length);
    download.setAttribute('aria-label', `${w.export}. ${download.title}`);
  }
  table.addEventListener('click', event => {
    const button = event.target.closest('.model-toggle');
    if (!button) return;
    const id = button.dataset.detailModel;
    openId = openId === id ? null : id;
    update();
    table.querySelector(`[data-detail-model="${CSS.escape(id)}"]`).focus({preventScroll:true});
  });
  for (const btn of horizonButtons) {
    btn.addEventListener('click', () => {
      const next = Number(btn.dataset.horizon);
      if (next === currentHorizon) return;
      currentHorizon = next;
      update();
    });
  }
  narrowTable.addEventListener('change', update);
  search.oninput=update;
  expand.onclick=()=>{expanded=!expanded;update();};
  download.onclick=()=>downloadScores(filtered(rowsAt(data, String(currentHorizon))), currentHorizon, pollutants);
  return () => {
    for (const btn of horizonButtons) {
      const label = siteCopy().through(btn.dataset.horizon);
      btn.title = label;
      btn.setAttribute('aria-label', label);
    }
    search.placeholder=siteCopy().search;
    update();
  };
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
    const refreshBoard=leaderboard(board,data);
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
