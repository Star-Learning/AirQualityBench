import { getLanguage } from './locale.js';

const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtInt = n => Math.round(n).toLocaleString('en-US');
const fmtParams = n => !n ? '0' : n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : `${(n / 1e3).toFixed(1)}K`;
const fmtSigned = (v, digits, suffix = '') => {
  const abs = Math.abs(v).toFixed(digits);
  if (v < 0 && Number(abs) !== 0) return `−${abs}${suffix}`;
  return `${abs}${suffix}`;
};
const fmtPctSigned = v => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}%`;

const ICONS = {
  search: '<circle cx="10" cy="10" r="6"/><path d="m15 15 5 5"/>',
  download: '<path d="M12 3v12m-4-4 4 4 4-4M5 15v5h14v-5"/>',
};
function icon(name) {
  return `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;
}

// Publication diverging heatmap ramp matching the KDD paper (best -> median -> worst)
const HEAT_STOPS = [
  [0.00, [194, 234, 227]], // #C2EAE3 pastel teal-mint
  [0.28, [229, 246, 243]], // #E5F6F3 pale aqua
  [0.52, [252, 252, 249]], // #FCFCF9 warm paper white
  [0.76, [253, 232, 211]], // #FDE8D3 soft apricot
  [1.00, [246, 194, 184]], // #F6C2B8 soft coral-rose
];

function interpHeat(t) {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < HEAT_STOPS.length - 1; i++) {
    const [t0, c0] = HEAT_STOPS[i];
    const [t1, c1] = HEAT_STOPS[i + 1];
    if (clamped <= t1) {
      const u = (clamped - t0) / Math.max(t1 - t0, 1e-9);
      const r = Math.round(c0[0] + u * (c1[0] - c0[0]));
      const g = Math.round(c0[1] + u * (c1[1] - c0[1]));
      const b = Math.round(c0[2] + u * (c1[2] - c0[2]));
      return `rgb(${r},${g},${b})`;
    }
  }
  const last = HEAT_STOPS[HEAT_STOPS.length - 1][1];
  return `rgb(${last[0]},${last[1]},${last[2]})`;
}

function quantile(sortedAsc, q) {
  if (!sortedAsc.length) return 0;
  const pos = (sortedAsc.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  if (lo === hi) return sortedAsc[lo];
  return sortedAsc[lo] + (pos - lo) * (sortedAsc[hi] - sortedAsc[lo]);
}

function buildColumnStats(deepModels, col) {
  const pairs = [];
  for (const m of deepModels) {
    const v = col.get(m);
    if (Number.isFinite(v)) pairs.push({ id: m.id, v });
  }
  if (!pairs.length) return null;
  const asc = pairs.map(p => p.v).sort((a, b) => a - b);
  const higher = Boolean(col.higherIsBetter);
  const ranked = [...pairs].sort((a, b) => higher ? b.v - a.v : a.v - b.v);
  const rankById = new Map(ranked.map((p, idx) => [p.id, idx + 1]));
  const bestVal = ranked[0]?.v;
  const secondVal = ranked[1]?.v;
  const vMed = quantile(asc, 0.5);
  const vBest = higher ? asc[asc.length - 1] : asc[0];
  const vWorst = higher ? quantile(asc, 0.14) : quantile(asc, 0.86);

  function color(v) {
    if (!Number.isFinite(v) || col.heat === false) return null;
    let t;
    if (higher) {
      t = v >= vMed
        ? 0.50 * (vBest - v) / Math.max(vBest - vMed, 1e-9)
        : 0.50 + 0.50 * (vMed - v) / Math.max(vMed - vWorst, 1e-9);
    } else {
      t = v <= vMed
        ? 0.50 * (v - vBest) / Math.max(vMed - vBest, 1e-9)
        : 0.50 + 0.50 * (v - vMed) / Math.max(vWorst - vMed, 1e-9);
    }
    return interpHeat(t);
  }
  return { bestVal, secondVal, rankById, color, total: ranked.length };
}

const COPY = {
  zh: {
    heading: '模型排行榜',
    subtitle: '2025 测试集 · 统一 24h 步长（s = 24，50 轮）协议下的 28 个深度模型与 3 个零参数参考基线，全部对齐至 8,713 个相同起报点。',
    export: '导出 CSV',
    tabs: {
      overview: '综合主榜',
      pollutants: '分污染物',
      continents: '分大洲',
      sparsity: '按缺失率',
      robustness: '稳健性与置信区间',
    },
    layoutRank: '按排名',
    layoutFamily: '按类别',
    allFamilies: '全部类别 (31)',
    deepOnly: '仅深度模型 (28)',
    heatmap: '热力图',
    search: '搜索模型',
    horizon: '预测时长',
    metric: '指标',
    better: '更优',
    worse: '更差',
    legendBest: '粗体 = 最优',
    legendSecond: '下划线 = 次优',
    rank: '#',
    model: '模型',
    groupPrimary: 'Macro NMAE ↓（主排名指标）',
    groupDiag: '24 小时诊断指标（15.5 亿一致目标）',
    notes: {
      overview: '点击任意列标题可按该指标排序；点击模型名称展开分污染物全指标与架构配置。* 标记显式接收历史观测掩码。',
      pollutants: (h, m) => `1–${h} 小时累积预测的六污染物 ${m} 热力矩阵（8,713 个相同起报点，各列独立按 28 个深度模型分位数着色）。`,
      continents: '24 小时预测在六大洲的 Macro NMAE 分布与区域等权宏平均（Cont.-Macro / Hier. P×C），暴露跨洲性能鸿沟。',
      sparsity: '按 24 小时历史输入可用率分桶的 24h Macro NMAE；Ratio = [0,25%] / (75,100%] 退化倍率。0% 全黑窗口下无图模型显著退化。',
      robustness: '24h 移动块自助法（B = 2,000 周块）95% 置信区间、替代缩放（IQR / MASE）、6h 相对末值技能分、前瞻队列与纯 μg/m³ 审计。',
    },
    trailSn: '逊于 24h 周期',
    spearman: 'Spearman ρ (28 模型)',
    refGroup: '零参数参考基线',
    deepGroup: '深度预测模型',
    count: (shown, deepShown, deepTotal, baseShown) =>
      baseShown
        ? `显示 ${deepShown} / ${deepTotal} 个深度模型 + ${baseShown} 个参考基线`
        : `显示 ${shown} / ${deepTotal} 个深度模型`,
    expand: n => `展开全部 ${n} 个模型`,
    collapse: '收起至前列模型',
    empty: '没有找到匹配的模型。',
    params: '参数量',
    maskAware: '掩码感知',
    maskYes: '是',
    maskNo: '否',
    bootCi: '24h 95% 置信区间',
    rankCi: '排名区间',
    pollutantHeading: h => `分污染物指标（1–${h} 小时）`,
    horizonStrip: '多时长 Macro NMAE',
    extraMetrics: {
      smape: 'G-SMAPE',
      wape: 'G-WAPE',
      mad: 'MAD-NMAE',
      skSn: '24h 相对周期基线',
      coMae: 'CO MAE 占比',
      coMse: 'CO MSE 占比',
    },
    continents: {
      na: '北美洲', eu: '欧洲', as: '亚洲', sa: '南美洲', oc: '大洋洲', af: '非洲',
      contMacro: '洲际宏平均', hierMacro: '污染×洲际',
    },
    sparsityCols: {
      b0: '0% 全缺', b0_25: '(0, 25%]', b0_25_inc: '[0, 25%]',
      b25_50: '(25, 50%]', b50_75: '(50, 75%]', b75_100: '(75, 100%]', ratio: '退化倍率',
    },
    robustCols: {
      nmae: '24h NMAE', ci: '95% 置信区间', rankCi: '排名区间', iqr: 'IQR',
      mase: 'MASE (周期)', sk6: '6h 技能分', stat: '站点宏平均',
      prosp: '前瞻队列', pure: '纯 μg/m³', coMse: 'CO MSE%',
    },
  },
  en: {
    heading: 'Model leaderboard',
    subtitle: '2025 test set · 28 deep models & 3 zero-parameter baselines under the unified s = 24, 50-epoch protocol on 8,713 identical forecast origins.',
    export: 'Export CSV',
    tabs: {
      overview: 'Overview',
      pollutants: 'By pollutant',
      continents: 'By continent',
      sparsity: 'By sparsity',
      robustness: 'Robustness & CI',
    },
    layoutRank: 'By rank',
    layoutFamily: 'By family',
    allFamilies: 'All categories (31)',
    deepOnly: 'Deep models only (28)',
    heatmap: 'Heatmap',
    search: 'Search models',
    horizon: 'Horizon',
    metric: 'Metric',
    better: 'Better',
    worse: 'Worse',
    legendBest: 'Bold = 1st',
    legendSecond: 'Underline = 2nd',
    rank: '#',
    model: 'Model',
    groupPrimary: 'Macro NMAE ↓ (Primary ranking)',
    groupDiag: '24-hour diagnostic metrics (1.55B identical targets)',
    notes: {
      overview: 'Click any column header to sort; click any model row to inspect per-pollutant metrics, bootstrap CIs, and architecture. * denotes explicit mask-aware input.',
      pollutants: (h, m) => `Per-pollutant ${m} over forecast hours 1–${h} (8,713 identical origins; per-column quantile heatmap fitted on the 28 deep models).`,
      continents: '24 h Macro NMAE across six continents plus equal-weight Continent-Macro and Hierarchical Pollutant × Continent averages.',
      sparsity: '24 h Macro NMAE stratified by 24 h historical input availability; Ratio = [0,25%] / (75,100%]. Graph-free models degrade sharply under 0% blackouts.',
      robustness: '24 h moving-block bootstrap (B = 2,000 weekly blocks) 95% CIs, alternative scaling (IQR / MASE), 6 h skill vs persistence, prospective cohort, and pure-μg/m³ audit.',
    },
    trailSn: 'Trail 24h SN',
    spearman: 'Spearman ρ (28 models)',
    refGroup: 'Zero-Parameter Reference Baselines',
    deepGroup: 'Deep Forecasting Models',
    count: (shown, deepShown, deepTotal, baseShown) =>
      baseShown
        ? `Showing ${deepShown} of ${deepTotal} deep models + ${baseShown} reference baselines`
        : `Showing ${shown} of ${deepTotal} deep models`,
    expand: n => `Show all ${n} models`,
    collapse: 'Show top models',
    empty: 'No matching models.',
    params: 'Params',
    maskAware: 'Mask-aware',
    maskYes: 'Yes',
    maskNo: 'No',
    bootCi: '24h 95% Boot. CI',
    rankCi: 'Rank CI',
    pollutantHeading: h => `Per-pollutant breakdown (hours 1–${h})`,
    horizonStrip: 'Multi-horizon Macro NMAE',
    extraMetrics: {
      smape: 'G-SMAPE',
      wape: 'G-WAPE',
      mad: 'MAD-NMAE',
      skSn: '24h skill vs SN',
      coMae: 'CO MAE share',
      coMse: 'CO MSE share',
    },
    continents: {
      na: 'N. America', eu: 'Europe', as: 'Asia', sa: 'S. America', oc: 'Oceania', af: 'Africa',
      contMacro: 'Cont.-Macro', hierMacro: 'Hier. P×C',
    },
    sparsityCols: {
      b0: '0% Blackout', b0_25: '(0, 25%]', b0_25_inc: '[0, 25%]',
      b25_50: '(25, 50%]', b50_75: '(50, 75%]', b75_100: '(75, 100%]', ratio: 'Ratio',
    },
    robustCols: {
      nmae: '24h NMAE', ci: '95% Boot. CI', rankCi: 'Rank CI', iqr: 'IQR',
      mase: 'MASE (SN)', sk6: '6h vs LV', stat: 'Stat.-Macro',
      prosp: 'Prosp.', pure: 'Pure-μg', coMse: 'CO MSE%',
    },
  },
};

function getDisplayName(row, lang) {
  return lang === 'zh' && row.nameZh ? row.nameZh : row.name;
}

function getFamilyInfo(families, id) {
  return families.find(f => f.id === id) || families[0];
}

function getColumns(tab, horizon, pollMetric, t, pollutants) {
  if (tab === 'overview') {
    return {
      groups: [
        { label: t.groupPrimary, span: 4 },
        { label: t.groupDiag, span: 6 },
      ],
      cols: [
        { key: 'h6', label: '1–6 h', dir: '↓', get: r => r.scores['6'].macroNmae, fmt: v => v.toFixed(5), sortable: true },
        { key: 'h12', label: '1–12 h', dir: '↓', get: r => r.scores['12'].macroNmae, fmt: v => v.toFixed(5), sortable: true },
        { key: 'h18', label: '1–18 h', dir: '↓', get: r => r.scores['18'].macroNmae, fmt: v => v.toFixed(5), sortable: true },
        { key: 'h24', label: '1–24 h', dir: '↓', get: r => r.scores['24'].macroNmae, fmt: v => v.toFixed(5), sortable: true },
        { key: 'mnrmse', label: 'M-NRMSE', dir: '↓', divider: true, get: r => r.scores['24'].macroNrmse, fmt: v => v.toFixed(4), sortable: true },
        { key: 'gmae', label: 'G-MAE', dir: '↓', get: r => r.scores['24'].pooledMae, fmt: v => v.toFixed(3), sortable: true },
        { key: 'gmse', label: 'G-MSE', dir: '↓', get: r => r.scores['24'].globalMse, fmt: v => fmtInt(v), sortable: true },
        { key: 'grmse', label: 'G-RMSE', dir: '↓', get: r => r.scores['24'].globalRmse, fmt: v => v.toFixed(2), sortable: true },
        { key: 'gmape', label: 'G-MAPE', dir: '↓', get: r => r.scores['24'].globalMape, fmt: v => v.toFixed(3), sortable: true },
        { key: 'gr2', label: 'G-R²', dir: '↑', higherIsBetter: true, get: r => r.scores['24'].globalR2, fmt: v => fmtSigned(v, 4), sortable: true },
      ],
    };
  }
  if (tab === 'pollutants') {
    const fieldMap = {
      MAE: { field: 'pollutantMae', fmt: v => v.toFixed(3), higher: false, dir: '↓' },
      NMAE: { field: 'pollutantNmae', fmt: v => v.toFixed(4), higher: false, dir: '↓' },
      NRMSE: { field: 'pollutantNrmse', fmt: v => v.toFixed(4), higher: false, dir: '↓' },
      R2: { field: 'pollutantR2', fmt: v => fmtSigned(v, 4), higher: true, dir: '↑' },
    }[pollMetric];
    const hKey = String(horizon);
    return {
      groups: null,
      cols: [
        ...pollutants.map(p => ({
          key: `p_${p.id}`,
          label: p.label,
          dir: fieldMap.dir,
          higherIsBetter: fieldMap.higher,
          get: r => r.scores[hKey]?.[fieldMap.field]?.[p.id],
          fmt: fieldMap.fmt,
          sortable: true,
        })),
        {
          key: 'p_macro',
          label: `Macro NMAE (${horizon}h)`,
          dir: '↓',
          divider: true,
          get: r => r.scores[hKey].macroNmae,
          fmt: v => v.toFixed(5),
          sortable: true,
        },
      ],
    };
  }
  if (tab === 'continents') {
    const c = t.continents;
    return {
      groups: null,
      cols: [
        { key: 'c_na', label: c.na, dir: '↓', get: r => r.diagnostics.continents.na, fmt: v => v.toFixed(4), sortable: true },
        { key: 'c_eu', label: c.eu, dir: '↓', get: r => r.diagnostics.continents.eu, fmt: v => v.toFixed(4), sortable: true },
        { key: 'c_as', label: c.as, dir: '↓', get: r => r.diagnostics.continents.as, fmt: v => v.toFixed(4), sortable: true },
        { key: 'c_sa', label: c.sa, dir: '↓', get: r => r.diagnostics.continents.sa, fmt: v => v.toFixed(4), sortable: true },
        { key: 'c_oc', label: c.oc, dir: '↓', get: r => r.diagnostics.continents.oc, fmt: v => v.toFixed(4), sortable: true },
        { key: 'c_af', label: c.af, dir: '↓', get: r => r.diagnostics.continents.af, fmt: v => v.toFixed(4), sortable: true },
        { key: 'c_cm', label: c.contMacro, dir: '↓', divider: true, get: r => r.diagnostics.continents.contMacro, fmt: v => v.toFixed(4), sortable: true },
        { key: 'c_hm', label: c.hierMacro, dir: '↓', get: r => r.diagnostics.continents.hierMacro, fmt: v => v.toFixed(4), sortable: true },
      ],
    };
  }
  if (tab === 'sparsity') {
    const s = t.sparsityCols;
    return {
      groups: null,
      cols: [
        { key: 's_b0', label: s.b0, dir: '↓', get: r => r.diagnostics.sparsity.b0, fmt: v => v.toFixed(4), sortable: true },
        { key: 's_b0_25', label: s.b0_25, dir: '↓', get: r => r.diagnostics.sparsity.b0_25, fmt: v => v.toFixed(4), sortable: true },
        { key: 's_b0_25_inc', label: s.b0_25_inc, dir: '↓', get: r => r.diagnostics.sparsity.b0_25_inc, fmt: v => v.toFixed(4), sortable: true },
        { key: 's_b25_50', label: s.b25_50, dir: '↓', get: r => r.diagnostics.sparsity.b25_50, fmt: v => v.toFixed(4), sortable: true },
        { key: 's_b50_75', label: s.b50_75, dir: '↓', get: r => r.diagnostics.sparsity.b50_75, fmt: v => v.toFixed(4), sortable: true },
        { key: 's_b75_100', label: s.b75_100, dir: '↓', get: r => r.diagnostics.sparsity.b75_100, fmt: v => v.toFixed(4), sortable: true },
        { key: 's_ratio', label: s.ratio, dir: '↓', divider: true, heat: false, muted: true, get: r => r.diagnostics.sparsity.ratio, fmt: v => `${v.toFixed(2)}×`, sortable: true },
      ],
    };
  }
  const rc = t.robustCols;
  return {
    groups: null,
    cols: [
      { key: 'r_nmae', label: rc.nmae, dir: '↓', get: r => r.scores['24'].macroNmae, fmt: v => v.toFixed(5), sortable: true },
      {
        key: 'r_ci', label: rc.ci, heat: false, sortable: false, muted: true, center: true,
        get: () => null,
        fmtRow: r => `[${r.diagnostics.bootstrap.ci95[0].toFixed(4)}, ${r.diagnostics.bootstrap.ci95[1].toFixed(4)}]`,
      },
      {
        key: 'r_rankci', label: rc.rankCi, heat: false, sortable: false, muted: true, center: true,
        get: () => null,
        fmtRow: r => r.diagnostics.bootstrap.rankCi95 ? `[${r.diagnostics.bootstrap.rankCi95[0]}, ${r.diagnostics.bootstrap.rankCi95[1]}]` : '—',
      },
      { key: 'r_iqr', label: rc.iqr, dir: '↓', divider: true, get: r => r.diagnostics.robust.iqr, fmt: v => v.toFixed(4), sortable: true },
      { key: 'r_mase', label: rc.mase, dir: '↓', get: r => r.diagnostics.robust.maseSn24, fmt: v => v.toFixed(4), sortable: true },
      { key: 'r_sk6', label: rc.sk6, dir: '↑', higherIsBetter: true, get: r => r.diagnostics.robust.skillVsLv6h, fmt: fmtPctSigned, sortable: true },
      { key: 'r_stat', label: rc.stat, dir: '↓', get: r => r.diagnostics.robust.stationMacro, fmt: v => v.toFixed(4), sortable: true },
      { key: 'r_prosp', label: rc.prosp, dir: '↓', get: r => r.diagnostics.robust.prospective, fmt: v => v.toFixed(4), sortable: true },
      { key: 'r_pure', label: rc.pure, dir: '↓', get: r => r.diagnostics.robust.pureUgm3, fmt: v => v.toFixed(4), sortable: true },
      { key: 'r_comse', label: rc.coMse, heat: false, get: r => r.diagnostics.robust.coMsePct, fmt: v => `${v.toFixed(2)}%`, sortable: true, muted: true },
    ],
  };
}

function renderInspector(row, colSpan, data, horizon, t, lang) {
  const hKey = String(horizon);
  const sc = row.scores[hKey];
  const sc24 = row.scores['24'];
  const fam = getFamilyInfo(data.families, row.family);
  const famLabel = lang === 'zh' ? fam.zh : fam.en;
  const archText = lang === 'zh' ? row.spatialInputZh : row.spatialInput;
  const bt = row.diagnostics.bootstrap;
  const rb = row.diagnostics.robust;
  const name = getDisplayName(row, lang);

  const badges = [];
  badges.push(`<span class="lb-pill-meta is-accent">${esc(famLabel)}</span>`);
  if (!row.isBaseline) {
    badges.push(`<span class="lb-pill-meta">${t.params}<strong>${fmtParams(row.params)}</strong></span>`);
    badges.push(`<span class="lb-pill-meta">${t.maskAware}<strong>${row.maskAware ? t.maskYes : t.maskNo}</strong></span>`);
  }
  badges.push(`<span class="lb-pill-meta">${t.bootCi}<strong>[${bt.ci95[0].toFixed(4)}, ${bt.ci95[1].toFixed(4)}]</strong></span>`);
  if (bt.rankCi95) {
    badges.push(`<span class="lb-pill-meta">${t.rankCi}<strong>[${bt.rankCi95[0]}, ${bt.rankCi95[1]}]</strong></span>`);
  }

  const pollCards = data.dataset.pollutants.map(p => {
    const mae = sc.pollutantMae[p.id];
    const nmae = sc.pollutantNmae?.[p.id];
    const nrmse = sc.pollutantNrmse?.[p.id];
    const r2 = sc.pollutantR2?.[p.id];
    return `<div class="lb-poll-card">
      <div class="lb-poll-card-head"><strong>${esc(p.label)}</strong><span>${mae.toFixed(3)}</span></div>
      <div class="lb-poll-sub">
        <div><span>NMAE</span><b>${Number.isFinite(nmae) ? nmae.toFixed(4) : '—'}</b></div>
        <div><span>NRMSE</span><b>${Number.isFinite(nrmse) ? nrmse.toFixed(4) : '—'}</b></div>
        <div><span>R²</span><b>${Number.isFinite(r2) ? fmtSigned(r2, 4) : '—'}</b></div>
      </div>
    </div>`;
  }).join('');

  const hStrip = data.horizons.map(h => {
    const sh = row.scores[String(h)];
    const rk = sh.rank ? ` (#${sh.rank})` : '';
    return `<span>${h}h<strong>${sh.macroNmae.toFixed(5)}${rk}</strong></span>`;
  }).join('');

  const extras = [];
  if (Number.isFinite(sc24.globalSmape)) extras.push(`<span>${t.extraMetrics.smape}<strong>${sc24.globalSmape.toFixed(4)}</strong></span>`);
  if (Number.isFinite(sc24.globalWape)) extras.push(`<span>${t.extraMetrics.wape}<strong>${sc24.globalWape.toFixed(4)}</strong></span>`);
  extras.push(`<span>${t.extraMetrics.mad}<strong>${rb.mad.toFixed(2)}</strong></span>`);
  extras.push(`<span>${t.extraMetrics.skSn}<strong>${fmtPctSigned(rb.skillVsSn24)}</strong></span>`);
  if (Number.isFinite(rb.coMaePct)) extras.push(`<span>${t.extraMetrics.coMae}<strong>${rb.coMaePct.toFixed(2)}%</strong></span>`);
  if (Number.isFinite(rb.globalCoMsePct)) extras.push(`<span>${t.extraMetrics.coMse}<strong>${rb.globalCoMsePct.toFixed(2)}%</strong></span>`);

  return `<tr class="lb-detail-row"><td colspan="${colSpan}">
    <div class="lb-detail-inner" id="model-detail-${esc(row.id)}">
      <div class="lb-detail-head">
        <div class="lb-detail-title">
          <h3>${esc(name)} · ${t.pollutantHeading(horizon)}</h3>
          <span class="lb-detail-arch">${esc(archText || '')}</span>
        </div>
        <div class="lb-detail-badges">${badges.join('')}</div>
      </div>
      <div class="lb-detail-grid">${pollCards}</div>
      <div class="lb-detail-extra">
        <span>${t.horizonStrip}:</span>${hStrip}${extras.join('')}
      </div>
    </div>
  </td></tr>`;
}

function downloadCurrentCsv(rows, cols, tab, horizon, pollMetric, lang) {
  const header = ['rank', 'model', 'category', ...cols.map(c => c.label)];
  const lines = [header, ...rows.map(r => [
    r.isBaseline ? '' : r.scores['24'].rank,
    getDisplayName(r, lang),
    r.family,
    ...cols.map(c => {
      if (c.fmtRow) return c.fmtRow(r);
      const v = c.get(r);
      return Number.isFinite(v) ? v : '';
    }),
  ])];
  const csv = lines.map(line => line.map(cell => `"${String(cell).replaceAll('"', '""')}"`).join(',')).join('\r\n');
  const url = URL.createObjectURL(new Blob(['\uFEFF' + csv], { type: 'text/csv;charset=utf-8' }));
  const a = document.createElement('a');
  const suffix = tab === 'pollutants' ? `${tab}-${horizon}h-${pollMetric.toLowerCase()}` : tab;
  a.href = url;
  a.download = `AirQualityBench-${suffix}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1200);
}

export function renderLeaderboard(host, data) {
  const state = {
    tab: 'overview',
    layout: 'rank',      // 'rank' | 'family'
    familyFilter: 'all', // 'all' | 'deep' | family.id
    heatmap: true,
    horizon: 24,
    pollMetric: 'MAE',   // 'MAE' | 'NMAE' | 'NRMSE' | 'R2'
    sortKey: 'h24',
    sortAsc: true,
    query: '',
    expanded: false,
    openId: null,
  };
  const previewDeepCount = 12;

  host.innerHTML = `
    <div class="section-heading">
      <div>
        <h2 id="rank-title"></h2>
        <p class="lb-subtitle"></p>
      </div>
      <button type="button" class="secondary-btn download">${icon('download')} <span class="lb-export-text"></span></button>
    </div>
    <div class="full-table panel">
      <div class="lb-tabs" role="tablist"></div>
      <div class="lb-toolbar">
        <div class="lb-controls-left">
          <div class="lb-seg lb-layout-seg" role="group">
            <button type="button" data-layout="rank" aria-pressed="true"></button>
            <button type="button" data-layout="family" aria-pressed="false"></button>
          </div>
          <select class="lb-select" data-lb="family"></select>
        </div>
        <div class="lb-controls-right">
          <button type="button" class="lb-heat-toggle" data-lb="heat" aria-pressed="true">
            <span class="lb-swatch" aria-hidden="true"></span>
            <span class="lb-heat-label"></span>
          </button>
          <label class="search">${icon('search')}<input type="search" data-lb="search"></label>
        </div>
      </div>
      <div class="lb-subbar" data-lb="poll-controls" hidden>
        <div class="lb-sub-group">
          <span class="lb-h-label"></span>
          <div class="lb-seg lb-seg-mono lb-horizon-seg" role="group">
            ${data.horizons.map(h => `<button type="button" data-horizon="${h}" aria-pressed="${h === 24}">${h} h</button>`).join('')}
          </div>
        </div>
        <div class="lb-sub-group">
          <span class="lb-m-label"></span>
          <div class="lb-seg lb-seg-mono lb-metric-seg" role="group">
            <button type="button" data-metric="MAE" aria-pressed="true">MAE ↓</button>
            <button type="button" data-metric="NMAE" aria-pressed="false">NMAE ↓</button>
            <button type="button" data-metric="NRMSE" aria-pressed="false">NRMSE ↓</button>
            <button type="button" data-metric="R2" aria-pressed="false">R² ↑</button>
          </div>
        </div>
      </div>
      <div class="lb-meta-bar">
        <span class="lb-meta-note" id="origin-note"></span>
        <div class="lb-legend" data-lb="legend">
          <span class="lb-ramp-wrap">
            <span class="lb-better"></span>
            <span class="lb-ramp" aria-hidden="true"></span>
            <span class="lb-worse"></span>
          </span>
          <span class="lb-key-sep">·</span>
          <span class="lb-key-strong"></span>
          <span class="lb-key-sep">·</span>
          <span class="lb-key-second"></span>
        </div>
      </div>
      <div class="board-table"></div>
      <div class="board-foot">
        <span class="board-count" role="status"></span>
        <button class="expand-rows" type="button"></button>
      </div>
    </div>`;

  const tabsEl = host.querySelector('.lb-tabs');
  const familySelect = host.querySelector('[data-lb="family"]');
  const heatBtn = host.querySelector('[data-lb="heat"]');
  const searchInput = host.querySelector('[data-lb="search"]');
  const pollControls = host.querySelector('[data-lb="poll-controls"]');
  const legendEl = host.querySelector('[data-lb="legend"]');
  const metaNote = host.querySelector('.lb-meta-note');
  const tableHost = host.querySelector('.board-table');
  const countEl = host.querySelector('.board-count');
  const expandBtn = host.querySelector('.expand-rows');
  const downloadBtn = host.querySelector('.download');
  const layoutBtns = [...host.querySelectorAll('[data-layout]')];
  const horizonBtns = [...host.querySelectorAll('[data-horizon]')];
  const metricBtns = [...host.querySelectorAll('[data-metric]')];

  const allBaselines = data.baselines || [];
  const allDeep = data.models || [];
  const allForecasters = [...allBaselines, ...allDeep];

  function matchesQuery(row, q) {
    if (!q) return true;
    const fam = getFamilyInfo(data.families, row.family);
    const hay = [row.id, row.name, row.nameZh || '', fam.en, fam.zh, row.spatialInput || '', row.spatialInputZh || ''].join(' ').toLowerCase();
    return hay.includes(q);
  }

  function filterRows() {
    const q = state.query.trim().toLowerCase();
    const keep = r => {
      if (state.familyFilter === 'deep' && r.isBaseline) return false;
      if (state.familyFilter !== 'all' && state.familyFilter !== 'deep' && r.family !== state.familyFilter) return false;
      return matchesQuery(r, q);
    };
    return {
      baselines: allBaselines.filter(keep),
      deep: allDeep.filter(keep),
    };
  }

  function sortDeepRows(rows, cols) {
    if (state.sortKey === 'rank24') {
      return [...rows].sort((a, b) => state.sortAsc
        ? a.scores['24'].rank - b.scores['24'].rank
        : b.scores['24'].rank - a.scores['24'].rank);
    }
    const col = cols.find(c => c.key === state.sortKey);
    if (!col || !col.sortable) {
      return [...rows].sort((a, b) => a.scores['24'].rank - b.scores['24'].rank);
    }
    return [...rows].sort((a, b) => {
      const va = col.get(a), vb = col.get(b);
      if (!Number.isFinite(va) && !Number.isFinite(vb)) return 0;
      if (!Number.isFinite(va)) return 1;
      if (!Number.isFinite(vb)) return -1;
      return state.sortAsc ? va - vb : vb - va;
    });
  }

  function activeExportRows(cols) {
    const { baselines, deep } = filterRows();
    return [...baselines, ...sortDeepRows(deep, cols)];
  }

  function render() {
    const lang = getLanguage();
    const t = COPY[lang];

    host.querySelector('#rank-title').textContent = t.heading;
    host.querySelector('.lb-subtitle').textContent = t.subtitle;
    host.querySelector('.lb-export-text').textContent = t.export;
    host.querySelector('[data-layout="rank"]').textContent = t.layoutRank;
    host.querySelector('[data-layout="family"]').textContent = t.layoutFamily;
    host.querySelector('.lb-heat-label').textContent = t.heatmap;
    host.querySelector('.lb-h-label').textContent = t.horizon;
    host.querySelector('.lb-m-label').textContent = t.metric;
    host.querySelector('.lb-better').textContent = t.better;
    host.querySelector('.lb-worse').textContent = t.worse;
    host.querySelector('.lb-key-strong').textContent = t.legendBest;
    host.querySelector('.lb-key-second').textContent = t.legendSecond;
    searchInput.placeholder = t.search;
    searchInput.setAttribute('aria-label', t.search);

    // Tabs
    const tabKeys = ['overview', 'pollutants', 'continents', 'sparsity', 'robustness'];
    tabsEl.innerHTML = tabKeys.map(k =>
      `<button type="button" class="lb-tab" role="tab" data-tab="${k}" aria-selected="${state.tab === k}">${esc(t.tabs[k])}</button>`
    ).join('');

    // Family filter dropdown
    const prevFam = state.familyFilter;
    const famOpts = [
      `<option value="all">${esc(t.allFamilies)}</option>`,
      `<option value="deep">${esc(t.deepOnly)}</option>`,
      ...data.families.map(f => {
        const cnt = f.isBaseline ? allBaselines.length : allDeep.filter(m => m.family === f.id).length;
        const lbl = lang === 'zh' ? f.zh : f.en;
        return `<option value="${esc(f.id)}">${esc(lbl)} (${cnt})</option>`;
      }),
    ];
    familySelect.innerHTML = famOpts.join('');
    familySelect.value = prevFam;

    // Button pressed states
    for (const btn of layoutBtns) btn.setAttribute('aria-pressed', String(btn.dataset.layout === state.layout));
    for (const btn of horizonBtns) btn.setAttribute('aria-pressed', String(Number(btn.dataset.horizon) === state.horizon));
    for (const btn of metricBtns) btn.setAttribute('aria-pressed', String(btn.dataset.metric === state.pollMetric));
    heatBtn.setAttribute('aria-pressed', String(state.heatmap));
    legendEl.classList.toggle('is-muted', !state.heatmap);
    pollControls.hidden = state.tab !== 'pollutants';

    // Context note
    metaNote.textContent = state.tab === 'pollutants'
      ? t.notes.pollutants(state.horizon, state.pollMetric === 'R2' ? 'R²' : state.pollMetric)
      : t.notes[state.tab];

    const { groups, cols } = getColumns(state.tab, state.horizon, state.pollMetric, t, data.dataset.pollutants);
    const colStats = cols.map(c => buildColumnStats(allDeep, c));
    const { baselines, deep } = filterRows();
    const sortedDeep = sortDeepRows(deep, cols);

    const isDefaultSlice = state.layout === 'rank' && !state.query.trim() && state.familyFilter === 'all' && !state.expanded;
    const visibleDeep = isDefaultSlice ? sortedDeep.slice(0, previewDeepCount) : sortedDeep;
    const visibleAll = [...baselines, ...visibleDeep];
    if (state.openId && !visibleAll.some(r => r.id === state.openId)) state.openId = null;

    const totalCols = cols.length + 2;
    const inspectorHorizon = state.tab === 'pollutants' ? state.horizon : 24;

    function renderDataRow(row) {
      const isOpen = row.id === state.openId;
      const rank = row.isBaseline ? null : row.scores['24'].rank;
      const rankCell = rank
        ? `<span class="position pos-${rank}">${rank}</span>`
        : `<span class="position">—</span>`;
      const name = getDisplayName(row, lang);
      const fam = getFamilyInfo(data.families, row.family);
      const famTag = state.layout === 'rank'
        ? `<span class="lb-fam-tag fam-${esc(row.family)}">${esc(lang === 'zh' ? fam.shortZh : fam.shortEn)}</span>`
        : '';
      const maskSup = row.maskAware
        ? `<span class="lb-mask-mark" title="${lang === 'zh' ? '显式接收历史观测掩码' : 'Explicitly uses observation mask'}">*</span>`
        : '';

      const cells = cols.map((col, ci) => {
        const st = colStats[ci];
        const cls = ['lb-cell'];
        if (col.divider) cls.push('is-divider');
        if (col.muted) cls.push('is-muted-text');
        if (col.center) cls.push('is-center');

        if (col.fmtRow) {
          return `<td class="${cls.join(' ')}">${esc(col.fmtRow(row))}</td>`;
        }
        const v = col.get(row);
        if (!Number.isFinite(v)) {
          return `<td class="${cls.join(' ')} is-muted-text">—</td>`;
        }
        const bg = st ? st.color(v) : null;
        if (bg) cls.push('has-heat');
        if (!row.isBaseline && st) {
          if (v === st.bestVal) cls.push('is-best');
          else if (v === st.secondVal) cls.push('is-second');
        }
        const rkInfo = (!row.isBaseline && st && st.rankById.has(row.id))
          ? ` (#${st.rankById.get(row.id)} / ${st.total})`
          : '';
        const tip = `${name} · ${col.label}: ${col.fmt(v)}${rkInfo}`;
        const styleAttr = bg ? ` style="--heat-bg:${bg}"` : '';
        return `<td class="${cls.join(' ')}"${styleAttr} title="${esc(tip)}">${esc(col.fmt(v))}</td>`;
      }).join('');

      return `<tr class="lb-row${row.isBaseline ? ' is-baseline' : ''}${isOpen ? ' is-open' : ''}">
        <td class="col-rank">${rankCell}</td>
        <th scope="row" class="col-model"><div class="lb-model-wrap">
          <button type="button" class="model-toggle" data-detail-model="${esc(row.id)}"
            aria-expanded="${isOpen}" ${isOpen ? `aria-controls="model-detail-${esc(row.id)}"` : ''}>${esc(name)}${maskSup}</button>
          ${famTag}
        </div></th>
        ${cells}
      </tr>${isOpen ? renderInspector(row, totalCols, data, inspectorHorizon, t, lang) : ''}`;
    }

    // Build tbody rows
    const bodyParts = [];
    if (state.layout === 'family') {
      for (const fam of data.families) {
        const rowsInFam = fam.isBaseline
          ? baselines
          : visibleDeep.filter(m => m.family === fam.id);
        if (!rowsInFam.length) continue;
        const label = lang === 'zh' ? fam.zh : fam.en;
        bodyParts.push(`<tr class="lb-group-row${fam.isBaseline ? ' is-baseline-group' : ''}"><td colspan="${totalCols}"><span class="lb-group-label">${esc(label)}<span class="lb-group-count">${rowsInFam.length}</span></span></td></tr>`);
        for (const r of rowsInFam) bodyParts.push(renderDataRow(r));
      }
    } else {
      if (baselines.length) {
        bodyParts.push(`<tr class="lb-group-row is-baseline-group"><td colspan="${totalCols}"><span class="lb-group-label">${esc(t.refGroup)}<span class="lb-group-count">${baselines.length}</span></span></td></tr>`);
        for (const r of baselines) bodyParts.push(renderDataRow(r));
      }
      if (visibleDeep.length) {
        if (baselines.length) {
          bodyParts.push(`<tr class="lb-group-row"><td colspan="${totalCols}"><span class="lb-group-label">${esc(t.deepGroup)}<span class="lb-group-count">${deep.length}</span></span></td></tr>`);
        }
        for (const r of visibleDeep) bodyParts.push(renderDataRow(r));
      }
    }

    // Build thead
    let theadHtml;
    const renderColHeader = col => {
      if (!col.sortable) {
        return `<th scope="col"${col.divider ? ' class="is-divider"' : ''}><div class="lb-th-static${col.center ? ' is-center' : ''}">${esc(col.label)}</div></th>`;
      }
      const isSorted = state.sortKey === col.key;
      const arrow = isSorted ? (state.sortAsc ? '▲' : '▼') : (col.dir || '↕');
      return `<th scope="col"${col.divider ? ' class="is-divider"' : ''}>
        <button type="button" class="lb-sort-btn${isSorted ? ' is-sorted' : ''}" data-sort="${esc(col.key)}" aria-label="Sort by ${esc(col.label)}">
          <span>${esc(col.label)}</span><span class="lb-sort-ind">${arrow}</span>
        </button>
      </th>`;
    };

    const rankSorted = state.sortKey === 'rank24';
    const rankTh = `<button type="button" class="lb-sort-btn${rankSorted ? ' is-sorted' : ''}" data-sort="rank24" style="justify-content:center;padding-inline:4px" title="${lang === 'zh' ? '按 24h 总排名排序' : 'Sort by global 24h rank'}"><span>${esc(t.rank)}</span>${rankSorted ? `<span class="lb-sort-ind">${state.sortAsc ? '▲' : '▼'}</span>` : ''}</button>`;

    if (groups) {
      theadHtml = `<thead>
        <tr>
          <th scope="col" rowspan="2" class="col-rank">${rankTh}</th>
          <th scope="col" rowspan="2" class="col-model"><div class="lb-th-static" style="justify-content:flex-start;padding-left:10px">${esc(t.model)}</div></th>
          ${groups.map(g => `<th scope="colgroup" colspan="${g.span}" class="lb-group-th">${esc(g.label)}</th>`).join('')}
        </tr>
        <tr>${cols.map(renderColHeader).join('')}</tr>
      </thead>`;
    } else {
      theadHtml = `<thead><tr>
        <th scope="col" class="col-rank">${rankTh}</th>
        <th scope="col" class="col-model"><div class="lb-th-static" style="justify-content:flex-start;padding-left:10px">${esc(t.model)}</div></th>
        ${cols.map(renderColHeader).join('')}
      </tr></thead>`;
    }

    // Build summary tfoot for Continents, Sparsity, Robustness
    let tfootHtml = '';
    const sn = allBaselines.find(b => b.id === 'seasonal_24h_naive');
    if (sn && (state.tab === 'continents' || state.tab === 'sparsity') && visibleDeep.length) {
      const cells = cols.map(col => {
        if (col.key === 's_ratio') return '<td class="is-center">—</td>';
        const snVal = col.get(sn);
        const trail = allDeep.filter(m => col.get(m) > snVal).length;
        return `<td>${trail}/${allDeep.length}</td>`;
      }).join('');
      tfootHtml = `<tfoot><tr><td class="col-rank">—</td><td class="col-model">${esc(t.trailSn)}</td>${cells}</tr></tfoot>`;
    } else if (state.tab === 'robustness' && data.summary?.spearman24h && visibleDeep.length) {
      const sp = data.summary.spearman24h;
      const spMap = {
        r_nmae: '1.000',
        r_iqr: sp.iqr.toFixed(3),
        r_mase: sp.maseSn24.toFixed(3),
        r_stat: sp.stationMacro.toFixed(3),
        r_prosp: sp.prospective.toFixed(3),
        r_pure: sp.pureUgm3.toFixed(3),
      };
      const cells = cols.map(col => `<td${col.center ? ' class="is-center"' : ''}>${spMap[col.key] || '—'}</td>`).join('');
      tfootHtml = `<tfoot><tr><td class="col-rank">ρ</td><td class="col-model">${esc(t.spearman)}</td>${cells}</tr></tfoot>`;
    }

    tableHost.innerHTML = visibleAll.length
      ? `<div class="lb-scroll"><table class="lb-table${state.heatmap ? ' heat-on' : ''}" aria-describedby="origin-note">${theadHtml}<tbody>${bodyParts.join('')}</tbody>${tfootHtml}</table></div>`
      : `<p class="lb-empty" role="status">${esc(t.empty)}</p>`;

    countEl.textContent = t.count(visibleAll.length, visibleDeep.length, allDeep.length, baselines.length);
    const canToggleExpand = state.layout === 'rank' && !state.query.trim() && state.familyFilter === 'all' && sortedDeep.length > previewDeepCount;
    expandBtn.hidden = !canToggleExpand;
    expandBtn.textContent = state.expanded ? t.collapse : t.expand(sortedDeep.length);
    expandBtn.setAttribute('aria-expanded', String(state.expanded));
    downloadBtn.disabled = visibleAll.length === 0;
  }

  // Event listeners
  tabsEl.addEventListener('click', e => {
    const btn = e.target.closest('[data-tab]');
    if (!btn || btn.dataset.tab === state.tab) return;
    state.tab = btn.dataset.tab;
    state.sortKey = state.tab === 'overview' ? 'h24'
      : state.tab === 'pollutants' ? 'p_macro'
      : state.tab === 'robustness' ? 'r_nmae'
      : 'rank24';
    state.sortAsc = true;
    render();
  });

  for (const btn of layoutBtns) {
    btn.addEventListener('click', () => {
      if (state.layout === btn.dataset.layout) return;
      state.layout = btn.dataset.layout;
      render();
    });
  }

  familySelect.addEventListener('change', () => {
    state.familyFilter = familySelect.value;
    render();
  });

  heatBtn.addEventListener('click', () => {
    state.heatmap = !state.heatmap;
    render();
  });

  for (const btn of horizonBtns) {
    btn.addEventListener('click', () => {
      const next = Number(btn.dataset.horizon);
      if (state.horizon === next) return;
      state.horizon = next;
      render();
    });
  }

  for (const btn of metricBtns) {
    btn.addEventListener('click', () => {
      if (state.pollMetric === btn.dataset.metric) return;
      state.pollMetric = btn.dataset.metric;
      render();
    });
  }

  searchInput.addEventListener('input', () => {
    state.query = searchInput.value;
    render();
  });

  expandBtn.addEventListener('click', () => {
    state.expanded = !state.expanded;
    render();
  });

  downloadBtn.addEventListener('click', () => {
    const lang = getLanguage();
    const t = COPY[lang];
    const { cols } = getColumns(state.tab, state.horizon, state.pollMetric, t, data.dataset.pollutants);
    downloadCurrentCsv(activeExportRows(cols), cols, state.tab, state.horizon, state.pollMetric, lang);
  });

  tableHost.addEventListener('click', e => {
    const sortBtn = e.target.closest('[data-sort]');
    if (sortBtn) {
      const key = sortBtn.dataset.sort;
      const lang = getLanguage();
      const { cols } = getColumns(state.tab, state.horizon, state.pollMetric, COPY[lang], data.dataset.pollutants);
      const col = cols.find(c => c.key === key);
      if (state.sortKey === key) {
        state.sortAsc = !state.sortAsc;
      } else {
        state.sortKey = key;
        state.sortAsc = !col?.higherIsBetter;
      }
      render();
      return;
    }
    const toggle = e.target.closest('.model-toggle');
    if (toggle) {
      const id = toggle.dataset.detailModel;
      state.openId = state.openId === id ? null : id;
      render();
      tableHost.querySelector(`[data-detail-model="${CSS.escape(id)}"]`)?.focus({ preventScroll: true });
    }
  });

  return render;
}
