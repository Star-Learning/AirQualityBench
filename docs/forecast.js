import { getLanguage, onLanguageChange } from './locale.js';

const TEXT = {
  zh: {
    heading: '预测回放', intro: '在同一站点同步对照六种污染物的逐小时实测与模型预测。',
    loading: '正在读取预测示例…', error: '预测示例加载失败。', empty: '暂无预测记录。', retry: '重新加载',
    station: '站点与起报时间', legend: '曲线图例', observation: '站点实测', obsShort: '实测', missing: '缺测',
    timeline: '回放进度', previous: '上一小时', next: '下一小时', play: '播放', pause: '暂停',
    playLabel: '循环播放预测回放', pauseLabel: '暂停预测回放', timelineLabel: '预测回放进度',
    leadLabel: (h, last) => '起报后 ' + h + ' 小时，共 ' + last + ' 小时',
    current: '当前时刻', cursor: '光标时刻', origin: '起报',
    channels: {pm25:'细颗粒物',pm10:'可吸入颗粒物',no2:'二氧化氮',o3:'臭氧',so2:'二氧化硫',co:'一氧化碳'},
    graph: name => name + '逐小时曲线。使用左右方向键同步查看六张图。',
    sample: (n, sites, dates) => `按污染物观测覆盖选取 ${n} 个回放窗口，来自 ${sites} 个站点、${dates} 个起报日期。`,
    ranking: '查看全年排行榜', choose: '选择模型', search: '搜索模型', all: '全选', clear: '清空', defaults: '恢复默认',
    count: (n, total) => `已选 ${n} 个模型，共 ${total} 个`, noMatches: '没有匹配的模型。', hide: name => '隐藏 ' + name,
    note: '各图按实测与所选模型的完整时段确定纵轴，播放时刻度固定。数值沿用发布尺度，缺测处断线。',
  },
  en: {
    heading: 'Forecast replay', intro: 'Compare hourly observations and model forecasts for six pollutants at the same station.',
    loading: 'Loading forecast examples…', error: 'Forecast examples could not be loaded.', empty: 'No forecast records are available.', retry: 'Retry',
    station: 'Station and forecast origin', legend: 'Chart legend', observation: 'Observed', obsShort: 'Observed', missing: 'Missing',
    timeline: 'Timeline', previous: 'Previous hour', next: 'Next hour', play: 'Play', pause: 'Pause',
    playLabel: 'Play forecast on repeat', pauseLabel: 'Pause forecast replay', timelineLabel: 'Forecast replay timeline',
    leadLabel: (h, last) => 'Hour ' + h + ' of ' + last + ' after the forecast origin',
    current: 'Current hour', cursor: 'Cursor', origin: 'Origin',
    channels: {pm25:'Fine particulate matter',pm10:'Inhalable particles',no2:'Nitrogen dioxide',o3:'Ozone',so2:'Sulfur dioxide',co:'Carbon monoxide'},
    graph: name => 'Hourly ' + name.toLowerCase() + '. Use the arrow keys to inspect all six plots at the same hour.',
    sample: (n, sites, dates) => `These ${n} windows span ${sites} stations and ${dates} forecast dates, selected for pollutant coverage.`,
    ranking: 'View full-year rankings', choose: 'Select models', search: 'Search models', all: 'Select all', clear: 'Clear', defaults: 'Restore defaults',
    count: (n, total) => `${n} of ${total} models selected`, noMatches: 'No matching models.', hide: name => 'Hide ' + name,
    note: 'Each vertical axis fits the observations and selected forecasts for the full window and stays fixed during playback. Values use the released scale. Gaps indicate missing observations.',
  },
};
const words = () => TEXT[getLanguage()];
const CHANNELS = {pm25:'PM₂.₅',pm10:'PM₁₀',no2:'NO₂',o3:'O₃',so2:'SO₂',co:'CO'};
const OBS = { id: 'observed', color: '#33464d', dash: '' };
const numberFormats = {};
const dateFormats = {};
for (const [language, locale] of [['zh','zh-CN'], ['en','en-GB']]) {
  numberFormats[language] = new Intl.NumberFormat(locale, { maximumFractionDigits: 4 });
  dateFormats[language] = new Intl.DateTimeFormat(locale, { year:'numeric', month:language === 'zh' ? 'numeric':'short',
    day:'numeric', hour:'2-digit', minute:'2-digit', hourCycle:'h23', timeZone:'UTC' });
}
const clock = millis => dateFormats[getLanguage()].format(millis);
const format = value => numberFormats[getLanguage()].format(value);
const traceLabel = (trace, short = false) => trace.id === 'observed'
  ? (short ? words().obsShort : words().observation) : (short ? trace.short : trace.label);
const DATA_URL = new URL('./data/forecasts.json', import.meta.url);
const NS = 'http://www.w3.org/2000/svg';
const HOUR = 3600000;
const MODEL_COLORS = ['#3e718e', '#965e3e', '#785e83', '#367a7e', '#9a4964', '#526f3c', '#514e98', '#896c26', '#416aab', '#885f6e', '#28745e'];
const MODEL_DASHES = ['6 2.2', '4 2 1 2', '1 2.5', '8 2 2 2', '3 2', '8 3', '5 2 1 2 1 2'];
const DEFAULT_MODEL_IDS = ['pdformer', 'd2stgnn', 'sttn'];
const MODEL_STORAGE = 'AirQualityBench.forecastModels';
const SHORT_NAMES = { gwn: 'GWNet' };
const signedHour = h => (h > 0 ? '+' : '') + h + ' h';
const bounds = { left: 36, right: 322, top: 8, bottom: 111, width: 330, height: 137 };
let chartId = 0;

function node(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

function svg(tag, attrs, text) {
  const el = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== undefined) el.textContent = text;
  return el;
}

function modelStyle(model, i) {
  return { ...model, short: SHORT_NAMES[model.id] || model.label,
    color: MODEL_COLORS[i % MODEL_COLORS.length], dash: MODEL_DASHES[i % MODEL_DASHES.length] };
}

function initialModels(available, defaults) {
  try {
    const stored = JSON.parse(localStorage.getItem(MODEL_STORAGE));
    if (Array.isArray(stored)) {
      const ids = available.filter(model => stored.includes(model.id)).map(model => model.id);
      if (ids.length || stored.length === 0) return new Set(ids);
    }
  } catch { /* Preferences are optional in private browsing. */ }
  return new Set(defaults);
}

function lineSample(trace) {
  const sample = svg('svg', { viewBox: '0 0 23 8', width: 23, height: 8, 'aria-hidden': true });
  sample.append(svg('line', { x1: 1, x2: 22, y1: 4, y2: 4, stroke: trace.color, 'stroke-width': 2.5,
    'stroke-dasharray': trace.dash, 'stroke-linecap': 'round' }));
  return sample;
}

function valueAt(series, trace, hour) {
  if (trace.id === 'observed') {
    return hour <= 0 ? series.history[series.history.length - 1 + hour] : series.observed[hour - 1];
  }
  return hour > 0 ? series.predictions[trace.id]?.[hour - 1] : undefined;
}

// The axis remains fixed throughout each replay, including when readings are missing.
function valueAxis(values) {
  const finite = values.filter(Number.isFinite);
  const min = finite.length ? Math.min(...finite) : 0;
  const max = finite.length ? Math.max(...finite) : 1;
  const span = max - min || Math.max(1, Math.abs(max) * 0.1);
  const bottom = min >= 0 ? Math.max(0, min - span * 0.06) : min - span * 0.06;
  const roughStep = (max + span * 0.06 - bottom) / 3;
  const power = 10 ** Math.floor(Math.log10(roughStep));
  const step = [1, 2, 2.5, 5, 10].find(k => k >= roughStep / power) * power;
  const low = Math.floor(bottom / step) * step;
  const high = Math.max(low + step, Math.ceil((max + span * 0.06) / step) * step);
  return { low, high, step };
}

function appendTrace(group, samples, firstHour, x, y, trace) {
  const style = {
    stroke: trace.color, 'stroke-width': trace.id === 'observed' ? 1.95 : 1.65,
    'stroke-dasharray': trace.dash, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
  };
  let segment = [];
  function flush() {
    if (segment.length === 1) {
      const [cx, cy] = segment[0];
      group.append(svg('circle', { cx, cy, r: 1.75, fill: trace.color }));
    } else if (segment.length > 1) {
      const points = segment.map(([px, py]) => px.toFixed(2) + ',' + py.toFixed(2)).join(' ');
      group.append(svg('polyline', { points, fill: 'none', ...style }));
    }
    segment = [];
  }
  samples.forEach((value, i) => {
    if (Number.isFinite(value)) segment.push([x(firstHour + i), y(value)]);
    else flush();
  });
  flush();
}

function makeChart(key, series, traces, first, last) {
  const card = node('article', 'fc-card');
  card.dataset.channel = key;
  const title = node('div', 'fc-card-title');
  const name = node('span');
  title.append(node('h3', '', CHANNELS[key]), name);
  const plot = svg('svg', { class: 'fc-plot', viewBox: '0 0 330 137', tabindex: 0,
    role: 'img' });
  const metrics = node('dl', 'fc-metrics');
  card.append(title, plot, metrics);
  const { left, right, top, bottom } = bounds;
  const x = h => left + (h - first) * (right - left) / (last - first);
  const { low, high, step } = valueAxis([...series.history, ...series.observed,
    ...traces.slice(1).flatMap(trace => series.predictions[trace.id] || [])]);
  const y = v => bottom - (v - low) * (bottom - top) / (high - low);
  plot.append(svg('rect', { class: 'fc-future', x: x(0), y: top, width: right - x(0), height: bottom - top }));
  for (let i = 0; i <= Math.round((high - low) / step); i++) {
    const value = low + i * step;
    const py = y(value);
    plot.append(svg('line', { class: 'fc-gridline', x1: left, x2: right, y1: py, y2: py }));
    plot.append(svg('text', { class: 'fc-axis', x: left - 5, y: py + 3, 'text-anchor': 'end' }, format(value)));
  }
  plot.append(svg('line', { class: 'fc-origin', x1: x(0), x2: x(0), y1: top, y2: bottom }));
  for (const h of [first, 0, 12, last].filter((h, i, ticks) => ticks.indexOf(h) === i && h <= last)) {
    plot.append(svg('text', { x: x(h), y: bottom + 17, class: 'fc-axis', 'data-hour': h,
      'text-anchor': h === first ? 'start' : h === last ? 'end' : 'middle' }, h === 0 ? '' : signedHour(h)));
  }

  const clipId = 'fc-reveal-' + (++chartId);
  metrics.id = clipId + '-values';
  plot.setAttribute('aria-describedby', metrics.id);
  const defs = svg('defs', {});
  const clip = svg('clipPath', { id: clipId });
  const reveal = svg('rect', { class: 'fc-reveal', x: left - 3, y: top - 2, height: bottom - top + 4 });
  clip.append(reveal);
  defs.append(clip);
  const lines = svg('g', { 'clip-path': 'url(#' + clipId + ')' });
  const cursor = svg('line', { class: 'fc-cursor', y1: top, y2: bottom });
  plot.append(defs, lines, cursor);

  const entries = traces.map(trace => {
    const observed = trace.id === 'observed';
    const group = svg('g', { 'data-trace': trace.id });
    appendTrace(group, observed ? [...series.history, ...series.observed] : series.predictions[trace.id] || [],
      observed ? 1 - series.history.length : 1, x, y, trace);
    lines.append(group);
    const dot = svg('circle', { r: observed ? 3.3 : 2.8, class: 'fc-pin', fill: trace.color });
    plot.append(dot);
    const pair = node('div', 'fc-metric');
    pair.style.setProperty('--trace-color', trace.color);
    const label = node('dt');
    const value = node('dd');
    value.dataset.value = trace.id;
    pair.append(label, value);
    metrics.append(pair);
    return { trace, dot, value, label };
  });

  function update(lead, inspected) {
    const px = x(inspected);
    reveal.setAttribute('width', x(lead) - left + 3 + (lead === last ? 2 : 0));
    cursor.setAttribute('x1', px);
    cursor.setAttribute('x2', px);
    for (const { trace, dot, value } of entries) {
      const v = valueAt(series, trace, inspected);
      const valid = Number.isFinite(v);
      value.textContent = valid ? format(v) : trace.id === 'observed' ? words().missing : '—';
      dot.setAttribute('visibility', valid ? 'visible' : 'hidden');
      if (valid) { dot.setAttribute('cx', px); dot.setAttribute('cy', y(v)); }
    }
  }

  function pointerHour(event) {
    const rect = plot.getBoundingClientRect();
    const coord = (event.clientX - rect.left) * bounds.width / rect.width;
    const vertical = (event.clientY - rect.top) * bounds.height / rect.height;
    if (vertical < top - 2 || vertical > bottom + 3 || coord < left - 3 || coord > right + 3) return;
    return Math.max(first, Math.min(last, Math.round(first + (coord - left) / (right - left) * (last - first))));
  }
  function localize() {
    name.textContent = words().channels[key];
    plot.setAttribute('aria-label', words().graph(name.textContent));
    plot.querySelector('[data-hour="0"]').textContent = words().origin;
    for (const { trace, label } of entries) {
      label.textContent = traceLabel(trace, true);
      label.title = traceLabel(trace);
    }
  }
  localize();
  return { card, plot, update, pointerHour, localize };
}

function icon(path) {
  return '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' + path + '</svg>';
}
const playIcon = icon('<path d="m8 5 11 7-11 7z" fill="currentColor" stroke="none"/>');
const pauseIcon = icon('<path d="M8 5v14M16 5v14" stroke-width="3.5"/>');
const backIcon = icon('<path d="m14.5 6-6 6 6 6"/>');
const nextIcon = icon('<path d="m9.5 6 6 6-6 6"/>');

function makeModelPicker(models, selected, defaults, onChange, signal) {
  const picker = node('details', 'fc-picker');
  const trigger = node('summary', 'fc-picker-trigger');
  const title = node('span');
  const count = node('span', 'fc-picker-count');
  trigger.append(title, count);
  const menu = node('div', 'fc-picker-menu');
  const search = node('input', 'fc-picker-search');
  search.type = 'search';
  const list = node('div', 'fc-model-list');
  list.setAttribute('role', 'group');
  const empty = node('p', 'fc-picker-empty');
  const actions = node('div', 'fc-picker-actions');
  const buttons = {};
  const presets = { all: models.map(model => model.id), clear: [], defaults };
  for (const [key, ids] of Object.entries(presets)) {
    const button = node('button');
    button.type = 'button';
    button.addEventListener('click', () => {
      selected.clear();
      ids.forEach(id => selected.add(id));
      changed();
    });
    actions.append(button);
    buttons[key] = button;
  }
  menu.append(search, list, empty, actions);
  picker.append(trigger, menu);

  const legend = node('div', 'fc-legend');
  legend.setAttribute('role', 'group');
  const observed = node('span');
  const observedLabel = node('span');
  observed.append(lineSample(OBS), observedLabel);
  legend.append(observed);
  const items = models.map(model => {
    const option = node('label', 'fc-model-option');
    const input = node('input');
    input.type = 'checkbox';
    input.value = model.id;
    option.append(input, lineSample(model), model.label);
    input.addEventListener('change', () => {
      if (input.checked) selected.add(model.id);
      else selected.delete(model.id);
      changed();
    });
    const chip = node('button');
    chip.type = 'button';
    chip.dataset.model = model.id;
    chip.append(lineSample(model), model.label);
    chip.addEventListener('click', () => {
      selected.delete(model.id);
      changed();
      trigger.focus({ preventScroll: true });
    });
    legend.append(chip);
    return { model, option, input, chip };
  });
  const byName = [...items].sort((a, b) => a.model.label.localeCompare(b.model.label, 'en', { numeric: true }));
  list.append(...byName.map(item => item.option));

  function sync() {
    count.textContent = selected.size + ' / ' + models.length;
    trigger.setAttribute('aria-label', words().choose + ' · ' + words().count(selected.size, models.length));
    for (const { model, input, chip } of items) {
      input.checked = selected.has(model.id);
      chip.hidden = !input.checked;
    }
    for (const [key, ids] of Object.entries(presets)) {
      buttons[key].disabled = selected.size === ids.length && ids.every(id => selected.has(id));
    }
  }
  function changed() {
    sync();
    try { localStorage.setItem(MODEL_STORAGE, JSON.stringify([...selected])); } catch { /* Optional preference storage. */ }
    onChange();
  }
  function filter() {
    const query = search.value.trim().toLowerCase();
    for (const { model, option } of items) {
      option.hidden = ![model.id, model.label, model.short].some(name => name.toLowerCase().includes(query));
    }
    empty.hidden = items.some(({ option }) => !option.hidden);
  }
  search.addEventListener('input', filter);
  picker.addEventListener('toggle', () => {
    if (!picker.open) { search.value = ''; filter(); }
  });
  picker.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || !picker.open) return;
    event.preventDefault();
    picker.open = false;
    trigger.focus();
  });
  document.addEventListener('click', event => {
    if (picker.open && !picker.contains(event.target)) picker.open = false;
  }, { signal });

  function localize() {
    title.textContent = words().choose;
    search.placeholder = words().search;
    search.setAttribute('aria-label', words().search);
    list.setAttribute('aria-label', words().choose);
    empty.textContent = words().noMatches;
    for (const [key, button] of Object.entries(buttons)) button.textContent = words()[key];
    observedLabel.textContent = words().observation;
    legend.setAttribute('aria-label', words().legend);
    for (const { model, chip } of items) {
      chip.title = words().hide(model.label);
      chip.setAttribute('aria-label', chip.title);
    }
    sync();
  }
  filter();
  return { picker, legend, localize };
}

export async function renderForecast(container) {
  const root = node('section', 'fc-view');
  const heading = node('header', 'fc-heading');
  const title = node('h2');
  const intro = node('p');
  heading.append(title, intro);
  const status = node('div', 'fc-status');
  status.setAttribute('role', 'status');
  root.append(heading, status);
  container.replaceChildren(root);

  let localizeContent = () => { status.textContent = words().loading; };
  function localize() {
    title.textContent = words().heading;
    intro.textContent = words().intro;
    localizeContent();
  }
  const unsubscribe = onLanguageChange(localize);
  localize();
  let data;
  try {
    const response = await fetch(DATA_URL);
    if (!response.ok) throw new Error('HTTP ' + response.status);
    data = await response.json();
    if (!data.examples?.length || !data.models?.length) throw new Error('empty');
  } catch (error) {
    const retry = node('button');
    retry.type = 'button';
    retry.onclick = () => { unsubscribe(); renderForecast(container); };
    localizeContent = () => {
      status.textContent = (error.message === 'empty' ? words().empty : words().error) + ' ';
      retry.textContent = words().retry;
      status.append(retry);
    };
    localize();
    return unsubscribe;
  }
  if (root.parentElement !== container) { unsubscribe(); return; }

  const models = data.models.map(modelStyle);
  const defaults = DEFAULT_MODEL_IDS.filter(id => models.some(model => model.id === id));
  const selected = initialModels(models, defaults);
  const stationCount = new Set(data.examples.map(example => example.stationId)).size;
  const dateCount = new Set(data.examples.map(example => example.origin.slice(0, 10))).size;
  const rankingLink = node('a', 'fc-rank-link');
  rankingLink.href = '#leaderboard';
  const panel = node('div', 'fc-panel');
  panel.innerHTML = '<div class="fc-context"><label class="fc-case"><span></span><select data-fc="case"></select></label></div>'
    + '<div class="fc-player"><div class="fc-buttons"><button type="button" data-fc="play" class="fc-play"></button>'
    + '<button class="fc-step" type="button" data-fc="back">' + backIcon + '</button>'
    + '<button class="fc-step" type="button" data-fc="next">' + nextIcon + '</button></div>'
    + '<label class="fc-scrubber"><span></span><input data-fc="range" type="range" min="0" step="1"/><output data-fc="progress"></output></label>'
    + '<div class="fc-time"><span data-fc="hour"></span><time data-fc="time"></time></div></div>'
    + '<div class="fc-grid"></div><p class="fc-note"></p>';
  status.replaceWith(panel);
  const find = key => panel.querySelector('[data-fc="' + key + '"]');
  const cases = find('case'), play = find('play'), back = find('back'), next = find('next');
  const slider = find('range'), hourTitle = find('hour'), dateLabel = find('time'), progress = find('progress');
  const grid = panel.querySelector('.fc-grid');
  const spoken = node('span', 'fc-sr-only');
  spoken.setAttribute('role', 'status');
  panel.append(spoken);
  for (const example of data.examples) cases.add(new Option('', String(example.id)));

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const externalEvents = new AbortController();
  let manualPlay;
  let visible = false;
  let example, channels, origin, first, last, lead, inspected, charts = [], timer;
  const wantsPlay = () => manualPlay ?? !reduced.matches;
  const selector = makeModelPicker(models, selected, defaults, drawCharts, externalEvents.signal);
  panel.querySelector('.fc-context').append(selector.picker, selector.legend);

  function frame() {
    const hour = inspected ?? lead;
    const date = origin + HOUR * hour;
    slider.value = lead;
    slider.style.setProperty('--fc-progress', (100 * lead / last) + '%');
    slider.setAttribute('aria-valuetext', words().leadLabel(lead, last));
    progress.textContent = lead + ' / ' + last + ' h';
    hourTitle.textContent = (inspected === undefined ? words().current : words().cursor) + ' · ' + signedHour(hour);
    dateLabel.dateTime = new Date(date).toISOString();
    dateLabel.textContent = clock(date) + ' UTC';
    back.disabled = lead === 0;
    next.disabled = lead === last;
    for (const chart of charts) chart.update(lead, hour);
  }
  function syncPlayback() {
    const run = wantsPlay() && visible && !document.hidden;
    if (run && timer === undefined) {
      timer = window.setInterval(() => {
        lead = lead < last ? lead + 1 : 0;
        if (inspected > lead) inspected = undefined;
        frame();
      }, 440);
    } else if (!run && timer !== undefined) {
      window.clearInterval(timer);
      timer = undefined;
    }
    play.innerHTML = wantsPlay() ? pauseIcon + words().pause : playIcon + words().play;
    play.setAttribute('aria-label', wantsPlay() ? words().pauseLabel : words().playLabel);
    panel.classList.toggle('fc-playing', run);
  }
  function setPlayback(active) {
    manualPlay = active;
    syncPlayback();
  }
  function changeLead(target) {
    setPlayback(false);
    inspected = undefined;
    lead = Math.min(last, Math.max(0, target));
    frame();
  }
  function inspect(hour) {
    const nextHour = hour !== undefined && hour <= lead ? hour : undefined;
    if (nextHour !== inspected) { inspected = nextHour; frame(); }
  }

  function announce(chart) {
    const readings = [...chart.card.querySelectorAll('.fc-metric:not([hidden])')].map(pair =>
      pair.querySelector('dt').textContent + ' ' + pair.querySelector('dd').textContent);
    spoken.textContent = [chart.card.querySelector('h3').textContent, dateLabel.textContent, ...readings].join(getLanguage() === 'zh' ? '，' : ', ');
  }

  function loadCase() {
    example = data.examples[cases.selectedIndex];
    origin = Date.parse(example.origin);
    channels = Object.keys(CHANNELS).filter(key => example.series[key]);
    first = 1 - Math.max(...channels.map(key => example.series[key].history.length));
    last = Math.max(...channels.map(key => example.series[key].observed.length));
    lead = Math.min(last, lead ?? (wantsPlay() ? 0 : last));
    slider.max = last;
    inspected = undefined;
    drawCharts();
  }
  function drawCharts() {
    const traces = [OBS, ...models.filter(model => selected.has(model.id))];
    charts = channels.map(key => makeChart(key, example.series[key], traces, first, last));
    grid.replaceChildren(...charts.map(chart => chart.card));
    spoken.textContent = '';
    for (const chart of charts) {
      chart.plot.addEventListener('pointermove', e => {
        if (e.pointerType === 'mouse' || e.pointerType === 'pen') inspect(chart.pointerHour(e));
      });
      chart.plot.addEventListener('pointerleave', e => { if (wantsPlay() && e.pointerType !== 'touch') inspect(); });
      chart.plot.addEventListener('pointerdown', e => { setPlayback(false); inspect(chart.pointerHour(e)); });
      chart.plot.addEventListener('keydown', e => {
        if (!['ArrowLeft', 'ArrowRight', 'Escape'].includes(e.key)) return;
        e.preventDefault();
        setPlayback(false);
        inspect(e.key === 'Escape' ? undefined : Math.min(lead, Math.max(first, (inspected ?? lead) + (e.key === 'ArrowLeft' ? -1 : 1))));
        announce(chart);
      });
    }
    frame();
  }

  localizeContent = () => {
    rankingLink.textContent = words().ranking;
    intro.replaceChildren(words().sample(data.examples.length, stationCount, dateCount) + ' ', rankingLink);
    panel.querySelector('.fc-case > span').textContent = words().station;
    panel.querySelector('.fc-scrubber > span').textContent = words().timeline;
    panel.querySelector('.fc-note').textContent = words().note;
    selector.localize();
    data.examples.forEach((example, i) => {
      cases.options[i].textContent = example.stationLabel + ' · ' + clock(Date.parse(example.origin)) + ' UTC';
    });
    for (const [button, label] of [[back, words().previous], [next, words().next]]) {
      button.setAttribute('aria-label', label);
      button.title = label;
    }
    slider.setAttribute('aria-label', words().timelineLabel);
    charts.forEach(chart => chart.localize());
    frame();
    syncPlayback();
    const focusedChart = charts.find(chart => chart.plot === document.activeElement);
    if (focusedChart && spoken.textContent) announce(focusedChart);
    else spoken.textContent = '';
  };
  loadCase();
  localize();
  cases.addEventListener('change', loadCase);
  play.addEventListener('click', () => {
    inspected = undefined;
    setPlayback(!wantsPlay());
    frame();
  });
  back.addEventListener('click', () => changeLead(lead - 1));
  next.addEventListener('click', () => changeLead(lead + 1));
  slider.addEventListener('input', () => changeLead(Number(slider.value)));
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    syncPlayback();
  });
  observer.observe(root);
  document.addEventListener('visibilitychange', syncPlayback, { signal: externalEvents.signal });
  reduced.addEventListener('change', () => {
    if (reduced.matches) manualPlay = false;
    syncPlayback();
  }, { signal: externalEvents.signal });
  return () => { window.clearInterval(timer); observer.disconnect(); externalEvents.abort(); unsubscribe(); };
}
