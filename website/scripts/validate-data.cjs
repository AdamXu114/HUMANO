// Run from any directory with Node.js. No dependencies. Checks local structure, not scientific validity.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const context = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, '..', 'public', 'benchmark-data.js'), 'utf8'), context, { timeout: 2000 });
const data = context.window.HUMANO_LEADERBOARD_DATA;
if (!data) throw new Error('HUMANO_LEADERBOARD_DATA missing');
const errors = [], warnings = [];
const err = (label, text) => errors.push(`${label}: ${text}`);
const warn = (label, text) => warnings.push(`${label}: ${text}`);
const validScore = x => typeof x === 'number' && Number.isFinite(x) && x >= 0 && x <= 100;
const validDate = x => typeof x === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(x) && !Number.isNaN(Date.parse(x)) && new Date(x).toISOString().slice(0,10) === x;
const nonempty = x => typeof x === 'string' && x.trim().length > 0;
const expected = { id: ['Basic','Advanced','Spatial','Object','Movement','Goal','Long','Conditional'], ood: ['Distractor','Lighting','Background','Camera','Language','Sensor','Robot Init.'] };
const boards = {
  'per-suite': { id: data.published?.idResults, ood: data.published?.oodResults },
  joint: data.benchmark?.joint || {}
};
let count = 0;
for (const [protocol, splits] of Object.entries(boards)) {
  for (const split of ['id','ood']) {
    const board = splits[split], label = `${protocol}/${split}`;
    if (!board || !Array.isArray(board.columns) || !Array.isArray(board.rows)) { err(label,'missing columns or rows'); continue; }
    if (JSON.stringify(board.columns) !== JSON.stringify(expected[split])) err(label,'columns differ from current published schema/order');
    const names = new Set();
    for (const [i, row] of board.rows.entries()) {
      count++;
      const key = `${label} row ${i+1} (${row?.model || '?'})`;
      if (!row || typeof row !== 'object') { err(key,'invalid row'); continue; }
      if (!nonempty(row.model)) err(key,'missing model');
      if (names.has(row.model)) err(key,'duplicate model name');
      names.add(row.model);
      if (!Array.isArray(row.scores) || row.scores.length !== board.columns.length) err(key,`expected ${board.columns.length} scores`);
      else if (row.scores.some(s => s !== null && !validScore(s))) err(key,'scores must be numbers 0–100 or null');
      if (row.reportedAverage !== null && !validScore(row.reportedAverage)) err(key,'reportedAverage must be a number 0–100 or null');
      if (row.suiteAverage !== undefined && !validScore(row.suiteAverage)) err(key,'suiteAverage must be a number 0–100');
      if (row.submissionId && !Object.hasOwn(data.submissions || {},row.submissionId)) err(key,'unknown submissionId');
      const meta = { ...(data.submissions?.[row.submissionId] || {}), ...row };
      if (!nonempty(meta.organization)) warn(key,'missing contributor');
      if (!nonempty(data.modelOrigins?.[row.model]?.name)) warn(key,'missing model origin (optional, shown only when supplied)');
      if (meta.date && !validDate(meta.date)) err(key,'invalid date');
    }
  }
}
if (!Array.isArray(data.updatesFeed)) err('updatesFeed','expected array');
else for (const [i, update] of data.updatesFeed.entries()) {
  const label = `updatesFeed[${i}]`;
  if (!update || typeof update !== 'object') { err(label,'invalid update'); continue; }
  if (!validDate(update.date)) err(label,'invalid publication date');
  if (!nonempty(update.title) && !nonempty(update.displayTitle) && !nonempty(update.model)) err(label,'missing display title');
  if (!['NEW MODEL','RESULTS UPDATE','BENCHMARK UPDATE','PROTOCOL RELEASE','BASELINE RELEASE'].includes(String(update.type).toUpperCase())) warn(label,'nonstandard update type');
  if (update.protocol && !Object.hasOwn(boards, update.protocol)) err(label,'unknown protocol');
  const splits = update.splits || [];
  if (!Array.isArray(splits) || splits.some(s => !['id','ood'].includes(s)) || new Set(splits).size !== splits.length) { err(label,'invalid splits'); continue; }
  if (update.averages !== undefined) {
    if (!update.averages || typeof update.averages !== 'object' || Array.isArray(update.averages)) err(label,'averages must be an object');
    else for (const [s, value] of Object.entries(update.averages)) {
      if (!splits.includes(s)) err(label,`snapshot split ${s} not in splits`);
      if (!validScore(value)) err(label,`invalid ${s} snapshot`);
    }
  }
  if (update.model) {
    if (!update.protocol || !splits.length) err(label,'model link requires protocol and splits');
    for (const s of splits) if (!boards[update.protocol]?.[s]?.rows?.some(r => r?.model === update.model)) warn(label,`historical target not found: ${update.model} / ${s} (will render text)`);
  }
}
if (data.projectNews !== undefined && !Array.isArray(data.projectNews)) err('projectNews','expected array');
else for (const [i, item] of (data.projectNews || []).entries()) {
  const label = `projectNews[${i}]`;
  if (!item || typeof item !== 'object') { err(label,'invalid news item'); continue; }
  if (!validDate(item.date)) err(label,'invalid publication date');
  if (!nonempty(item.title)) err(label,'missing title');
  if (!['PROJECT RELEASE','CODE UPDATE','DATASET UPDATE','DOCUMENTATION UPDATE'].includes(String(item.type).toUpperCase())) warn(label,'nonstandard project news type');
  if (item.url !== undefined) { try { if (!['http:','https:'].includes(new URL(item.url).protocol)) throw Error(); } catch { err(label,'invalid source URL'); } }
}
for (const w of warnings) console.warn(`WARN ${w}`);
for (const e of errors) console.error(`ERROR ${e}`);
console.log(`${count} result rows checked; ${errors.length} errors, ${warnings.length} warnings.`);
process.exitCode = errors.length ? 1 : 0;
