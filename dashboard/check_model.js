// Checks that meter_model.js gives the same features and risk as the Python notebook.
// Run after the notebook:  node dashboard/check_model.js
const fs = require("fs"), path = require("path");
const dir = __dirname;
const D = JSON.parse(fs.readFileSync(path.join(dir, "dashboard_data.json"), "utf8"));
const refs = JSON.parse(fs.readFileSync(path.join(dir, "model_check.json"), "utf8"));
const model = require(path.join(dir, "meter_model.js"))(D.model);
let worstF = 0, worstP = 0;
refs.forEach((r, k) => {
  const s = model.score(r.daily);
  r.features.forEach((v, j) => {
    const a = s.raw[j], same = (v === null && Number.isNaN(a)) || Math.abs(a - v) < 1e-6 * Math.max(1, Math.abs(v));
    if (!same) worstF = Math.max(worstF, Math.abs(a - v));
    if (!same) console.log(`meter ${k} feature ${D.model.features[j]}: js=${a} py=${v}`);
  });
  worstP = Math.max(worstP, Math.abs(s.p - r.p));
  console.log(`meter ${k}: python risk ${r.p.toFixed(5)}  browser risk ${s.p.toFixed(5)}`);
});
console.log(`largest feature difference: ${worstF}, largest risk difference: ${worstP.toExponential(2)}`);
process.exit(worstP < 1e-4 && worstF === 0 ? 0 : 1);
