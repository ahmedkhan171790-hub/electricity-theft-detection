// Browser copy of the notebook's make_features() + trained feed-forward network.
// Every step mirrors the Python code, so a meter scored here gets the same risk as in the notebook.
// Used by template.html (inlined by build_dashboard.py) and by check_model.js (tested against Python).
const MeterModel = (M) => {
  const N_MONTHS = Math.max(...M.day_month) + 1;      // 34 for the SGCC data
  const isNum = v => v !== null && v !== undefined && Number.isFinite(v);
  const nanmean = a => { let s = 0, n = 0; for (const v of a) if (isNum(v)) { s += v; n++; } return n ? s / n : NaN; };
  const nanstd = a => { const m = nanmean(a); let s = 0, n = 0; for (const v of a) if (isNum(v)) { s += (v - m) ** 2; n++; } return n ? Math.sqrt(s / n) : NaN; };
  const nanmedian = a => { const b = a.filter(isNum).sort((x, y) => x - y); if (!b.length) return NaN; const h = b.length >> 1; return b.length % 2 ? b[h] : (b[h - 1] + b[h]) / 2; };
  const longestRun = mask => { let best = 0, cur = 0; for (const m of mask) { cur = m ? cur + 1 : 0; if (cur > best) best = cur; } return best; };
  const log1pc = v => isNum(v) ? Math.log1p(Math.max(v, 0)) : NaN;

  // daily: array of 1,034 kWh values (null = missing reading), in time order
  function features(daily) {
    const mu = nanmean(daily), sd = nanstd(daily), cap = mu + 3 * sd;
    const X = daily.map(v => !isNum(v) ? null : (v > cap ? cap : v)).map(v => (v !== null && v < 0) ? null : v);
    const sums = new Array(N_MONTHS).fill(0), cnts = new Array(N_MONTHS).fill(0);
    X.forEach((v, i) => { if (isNum(v)) { sums[M.day_month[i]] += v; cnts[M.day_month[i]]++; } });
    const mon = sums.map((s, k) => cnts[k] ? s / cnts[k] : NaN);
    const finite = X.filter(isNum);
    const f = {};
    f.mean = nanmean(X); f.std = nanstd(X); f.cv = f.std / (f.mean + 1e-3);
    f.max = finite.length ? Math.max(...finite) : -Infinity;
    f.median = nanmedian(X);
    f.missing_ratio = X.filter(v => !isNum(v)).length / X.length;
    f.zero_ratio = X.filter(v => v === 0).length / Math.max(finite.length, 1);
    f.max_zero_run = longestRun(X.map(v => v === 0));
    f.max_missing_run = longestRun(X.map(v => !isNum(v)));
    // trend: least-squares slope of monthly means, divided by their mean
    const pts = mon.map((v, t) => [t, v]).filter(p => isNum(p[1]));
    if (pts.length < 3) f.trend = NaN;
    else {
      const tx = pts.reduce((s, p) => s + p[0], 0) / pts.length, ty = pts.reduce((s, p) => s + p[1], 0) / pts.length;
      const sxy = pts.reduce((s, p) => s + (p[0] - tx) * (p[1] - ty), 0), sxx = pts.reduce((s, p) => s + (p[0] - tx) ** 2, 0);
      f.trend = (sxy / sxx) / (nanmean(mon) + 1e-3);
    }
    f.drop_ratio = nanmean(mon.slice(-12)) / (nanmean(mon.slice(0, 12)) + 1e-3);
    const mf = mon.filter(isNum);
    f.min_month_ratio = (mf.length ? Math.min(...mf) : NaN) / (nanmean(mon) + 1e-3);
    const pct = [];
    for (let k = 1; k < N_MONTHS; k++) { const v = Math.abs(mon[k] - mon[k - 1]) / (mon[k - 1] + 1e-3); pct.push(isNum(v) ? Math.min(Math.max(v, 0), 10) : NaN); }
    f.volatility = nanmean(pct);
    for (const c of ["mean", "std", "max", "median"]) f[c] = log1pc(f[c]);
    const raw = [...mon.map(log1pc), f.mean, f.std, f.cv, f.max, f.median, f.missing_ratio, f.zero_ratio,
                 f.max_zero_run, f.max_missing_run, f.trend, f.drop_ratio, f.min_month_ratio, f.volatility];
    return {raw: raw.map(v => Number.isFinite(v) ? v : NaN), monthly: mon};
  }

  // impute with the TRAINING medians, then standardise with the TRAINING mean and std
  const scale = raw => raw.map((v, j) => ((Number.isFinite(v) ? v : M.impute[j]) - M.mean[j]) / M.scale[j]);

  const [W1, b1, W2, b2, W3, b3] = M.W;
  function forward(x) {
    const dense = (inp, W, b, act) => b.map((bj, j) => { let z = bj; for (let i = 0; i < inp.length; i++) z += inp[i] * W[i][j]; return act(z); });
    const relu = z => z > 0 ? z : 0, sigmoid = z => 1 / (1 + Math.exp(-z));
    return dense(dense(dense(x, W1, b1, relu), W2, b2, relu), W3, b3, sigmoid)[0];
  }
  const calibrated = p => { const q = Math.min(Math.max(p, 1e-6), 1 - 1e-6), z = M.platt[0] * Math.log(q / (1 - q)) + M.platt[1]; return 1 / (1 + Math.exp(-z)); };

  // occlusion reason codes: risk drop when one feature is set to the average customer (0 after scaling)
  function reasons(x, p) {
    return x.map((_, j) => { const y = x.slice(); y[j] = 0; return {j, f: M.features[j], d: p - forward(y)}; })
            .filter(r => r.d > 0.005).sort((a, b) => b.d - a.d).slice(0, 4);
  }

  function score(daily) {
    const {raw, monthly} = features(daily), x = scale(raw), p = forward(x);
    return {p, cal: calibrated(p), x, raw, monthly, reasons: reasons(x, p)};
  }
  return {features, scale, forward, calibrated, score};
};
if (typeof module !== "undefined") module.exports = MeterModel;
