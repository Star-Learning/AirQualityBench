import { getLanguage } from "./locale.js";

const numbers = new Intl.NumberFormat("en-US");
const percent = new Intl.NumberFormat("en-US", {
  style: "percent",
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const copy = {
  zh: {
    title: "数据集介绍",
    summary: d => `OpenAQ 的逐小时地面监测记录，覆盖 ${d.years[0]} 至 ${d.years.at(-1)} 年的 ${numbers.format(d.stationCount)} 个站点和 ${d.pollutants.length} 种污染物。`,
    download: "获取数据集",
    downloadLabel: "前往 Hugging Face 获取 AirQualityBench 数据集",
    coverage: "各污染物有效覆盖率",
    coverageDefinition: "各通道通过有效性筛选的观测数，占全部站点小时数的比例。",
    coverageList: "五年内各污染物的有效覆盖率",
    pollutants: {pm25: "细颗粒物", pm10: "可吸入颗粒物", no2: "二氧化氮", o3: "臭氧", so2: "二氧化硫", co: "一氧化碳"},
    hours: "每站小时数",
    overall: "全通道有效覆盖率",
    periods: "按年份划分数据",
    protocol: d => `模型用过去 ${d.inputHours} 小时作为输入，在 ${d.splits.test.join("、")} 年的留出数据上评估预测误差。`,
    splitsLabel: "训练、验证和测试年份",
    splits: {train: "训练集", validation: "验证集", test: "测试集"},
    notes: "如何解读观测值",
    missing: "缺测",
    mask: d => `${numbers.format(d.possibleObservations)} 个站点、小时与污染物组合中，有 ${numbers.format(d.validObservations)} 条有效观测。误差只在这些位置计算。`,
    scales: "尺度",
    normalization: "各来源的物理单位未经统一。排行榜按各污染物的训练集尺度归一化，再对六种污染物等权平均。",
    time: "时间",
    utc: "回放沿用发布文件的小时索引。历史转换程序把 UTC 小时记在源文件日期上，跨午夜的读数可能与原始 UTC 日期相差一天。",
  },
  en: {
    title: "Dataset overview",
    summary: d => `Hourly ground observations from OpenAQ cover ${numbers.format(d.stationCount)} stations and ${d.pollutants.length} pollutants from ${d.years[0]} to ${d.years.at(-1)}.`,
    download: "Get the dataset",
    downloadLabel: "Get the AirQualityBench dataset on Hugging Face",
    coverage: "Valid observations by pollutant",
    coverageDefinition: "Coverage is the share of all station-hours with a valid observation for each pollutant.",
    coverageList: "Five-year coverage of valid observations by pollutant",
    pollutants: {pm25: "Fine particles", pm10: "Inhalable particles", no2: "Nitrogen dioxide", o3: "Ozone", so2: "Sulfur dioxide", co: "Carbon monoxide"},
    hours: "Hours per station",
    overall: "Overall valid coverage",
    periods: "Data splits by year",
    protocol: d => `Models use the previous ${d.inputHours} hours as input. Forecast errors are evaluated on the ${d.splits.test.join(", ")} test set.`,
    splitsLabel: "Training, validation and test years",
    splits: {train: "Training", validation: "Validation", test: "Test"},
    notes: "Interpreting the observations",
    missing: "Missing data",
    mask: d => `Of ${numbers.format(d.possibleObservations)} possible station–hour–pollutant observations, ${numbers.format(d.validObservations)} are valid. Only these observations contribute to the reported errors.`,
    scales: "Units",
    normalization: "Physical units vary across sources. For its ranking metric, the benchmark normalizes errors by each pollutant’s training-set scale and averages the six pollutants with equal weight.",
    time: "Time",
    utc: "Replays use the hourly index in the released files. The original converter paired the UTC hour with the source file date, so readings across midnight can differ by a day from their original UTC date.",
  },
};

function coverageChart(pollutants, text) {
  const highest = Math.max(...pollutants.map((p) => p.validFraction));
  const ceiling = Math.max(0.1, Math.ceil(highest * 10) / 10);
  const bars = pollutants.map((pollutant) => `
    <li class="ds-channel">
      <div class="ds-channel-name"><b>${pollutant.label}</b><span>${text.pollutants[pollutant.id] || ""}</span></div>
      <div class="ds-channel-track" aria-hidden="true">
        <span style="width:${100 * pollutant.validFraction / ceiling}%"></span>
      </div>
      <span class="ds-channel-value">${percent.format(pollutant.validFraction)}</span>
    </li>`).join("");
  return `
    <ol class="ds-channel-list" aria-label="${text.coverageList}">${bars}</ol>
    <div class="ds-axis" aria-hidden="true"><div>
      <span>0%</span><span>${Math.round(ceiling * 50)}%</span><span>${Math.round(ceiling * 100)}%</span>
    </div></div>`;
}

function yearSplits(splits, names) {
  return Object.entries(names).map(([key, name]) => {
    const years = splits[key];
    return `<li class="ds-split ds-split-${key}" style="--ds-years:${years.length}">
      <strong>${name}</strong>
      <div class="ds-years">${years.map((year) => `<time datetime="${year}">${year}</time>`).join("")}</div>
    </li>`;
  }).join("");
}

export function renderDataset(container, data) {
  const d = data.dataset;
  const lang = getLanguage();
  const t = copy[lang];
  container.innerHTML = `<section class="ds-view" lang="${lang}" aria-labelledby="ds-title">
    <header class="ds-heading">
      <div><h2 id="ds-title">${t.title}</h2><p>${t.summary(d)}</p></div>
      <a class="ds-download" href="https://huggingface.co/datasets/xuxing123/AirQualityBench" aria-label="${t.downloadLabel}">${t.download} <span aria-hidden="true">↗</span></a>
    </header>
    <div class="ds-grid">
      <article class="ds-card ds-coverage">
        <h3>${t.coverage}</h3><p>${t.coverageDefinition}</p>
        ${coverageChart(d.pollutants, t)}
        <dl class="ds-stats">
          <div><dt>${t.hours}</dt><dd>${numbers.format(d.totalHours)}</dd></div>
          <div><dt>${t.overall}</dt><dd>${percent.format(d.validFraction)}</dd></div>
        </dl>
      </article>
      <article class="ds-card ds-period">
        <h3>${t.periods}</h3><p>${t.protocol(d)}</p>
        <ol class="ds-splits" aria-label="${t.splitsLabel}">${yearSplits(d.splits, t.splits)}</ol>
      </article>
      <article class="ds-card ds-values">
        <h3>${t.notes}</h3>
        <dl class="ds-notes">
          <div><dt>${t.missing}</dt><dd>${t.mask(d)}</dd></div>
          <div><dt>${t.scales}</dt><dd>${t.normalization}</dd></div>
          <div><dt>${t.time}</dt><dd>${t.utc}</dd></div>
        </dl>
      </article>
    </div>
  </section>`;
}
