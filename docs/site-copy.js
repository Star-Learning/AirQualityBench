import { getLanguage } from './locale.js';

const copy = {
  zh: {
    pageTitle: '空气质量预测基准 · AirQualityBench',
    description: '探索全球空气质量监测网络、时空预测排行榜与真实测试样例。',
    skip: '跳到主要内容', home: 'AirQualityBench 总览', contents: '页内目录',
    forecast: '预测对比', leaderboard: '模型排行榜', dataset: '数据集介绍',
    language: '页面语言', repo: 'GitHub 项目仓库', source: '数据来源', basemap: '底图',
    loading: '正在读取基准数据…', loadError: '基准数据载入失败，请刷新后重试。',
    heroTitle: '全球空气质量预测基准',
    heroText: (first, last) => `采用 ${first}–${last} 年的 OpenAQ 逐小时观测，比较时空模型在真实缺测条件下的预测表现。`,
    stations: '监测站点', pollutants: '污染物', models: '深度模型 (+3 基线)',
    map: '全球监测站点分布，蓝灰色圆点表示监测站', mapError: '站点坐标载入失败',
    rankingText: '2025 测试集 · 按六种污染物等权的 Macro NMAE 排名，越低越好。',
    export: '导出 CSV', horizon: '统计时长', through: h => `前 ${h} 小时`,
    search: '搜索模型', table: '按 Macro NMAE 排名的模型',
    rank: '排名', model: '模型', origins: '测试起点', targets: '有效标签数',
    empty: '没有找到匹配的模型。', noScores: '该时长的评测结果尚未发布。', count: (n, total) => `显示 ${n} / ${total} 个模型`,
    collapse: '收起排行榜', expand: n => `展开全部 ${n} 个模型`,
    sharedOrigins: (h, n) => `分数覆盖第 1 至 ${h} 小时。所有模型均使用相同的 ${n} 个起报时刻。`,
    mixedOrigins: (h, lo, hi) => `分数覆盖第 1 至 ${h} 小时。各模型使用的起报时刻数为 ${lo}–${hi}。`,
    detailLabel: name => `${name} 的分污染物 MAE`,
    pollutantMetric: '分污染物 MAE',
    pollutantNote: '各项沿用对应污染物的发布尺度。请在同一种污染物内比较模型。',
    exportLabel: n => `导出当前筛选的 ${n} 个模型，含六种污染物的 MAE`,
  },
  en: {
    pageTitle: 'Global Air Quality Forecasting Benchmark · AirQualityBench',
    description: 'Explore the global monitoring network, forecasting leaderboard, and test-set replays.',
    skip: 'Skip to main content', home: 'AirQualityBench overview', contents: 'Contents',
    forecast: 'Forecast comparison', leaderboard: 'Model leaderboard', dataset: 'Dataset',
    language: 'Page language', repo: 'GitHub repository', source: 'Data source', basemap: 'Basemap',
    loading: 'Loading benchmark data…', loadError: 'Could not load benchmark data. Refresh to try again.',
    heroTitle: 'Global air quality forecasting benchmark',
    heroText: (first, last) => `Hourly OpenAQ observations from ${first} to ${last} let us compare spatiotemporal forecasts with real gaps in station coverage.`,
    stations: 'Monitoring stations', pollutants: 'Pollutants', models: 'Deep models (+3 ref.)',
    map: 'Global monitoring network. Blue-gray dots mark stations.', mapError: 'Station coordinates could not be loaded.',
    rankingText: '2025 test set · Ranked by Macro NMAE, with equal weight for each of the six pollutants. Lower is better.',
    export: 'Export CSV', horizon: 'Horizon', through: h => `First ${h} hours`,
    search: 'Search models', table: 'Models ranked by Macro NMAE',
    rank: 'Rank', model: 'Model', origins: 'Forecast origins', targets: 'Valid targets',
    empty: 'No matching models.', noScores: 'No scores have been published for this horizon yet.', count: (n, total) => `Showing ${n} of ${total} models`,
    collapse: 'Show fewer models', expand: n => `Show all ${n} models`,
    sharedOrigins: (h, n) => `Scores cover forecast hours 1–${h}. All models share the same ${n} forecast origins.`,
    mixedOrigins: (h, lo, hi) => `Scores cover forecast hours 1–${h}. Models were evaluated on ${lo}–${hi} forecast origins.`,
    detailLabel: name => `MAE by pollutant for ${name}`,
    pollutantMetric: 'MAE by pollutant',
    pollutantNote: 'Each MAE uses the released scale for that pollutant. Compare models within the same pollutant.',
    exportLabel: n => `Export ${n} matching model${n === 1 ? '' : 's'} with MAE for all six pollutants`,
  },
};

export const siteCopy = () => copy[getLanguage()];

export function localizeShell(root = document) {
  const words = siteCopy();
  for (const el of root.querySelectorAll('[data-copy]')) el.textContent = words[el.dataset.copy];
  for (const el of root.querySelectorAll('[data-aria]')) el.setAttribute('aria-label', words[el.dataset.aria]);
}
