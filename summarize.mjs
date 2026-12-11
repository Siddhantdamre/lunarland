// Aggregate docs/results/seed*.json (written by dqn_lunar.py) into docs/results/summary.json.
//   node summarize.mjs
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { mean, median, iqm, bootstrapCI } from './docs/stats.mjs';

const dir = new URL('./docs/results/', import.meta.url);
const files = readdirSync(dir).filter((f) => /^seed\d+\.json$/.test(f)).sort((a, b) => parseInt(a.slice(4)) - parseInt(b.slice(4)));
const runs = files.map((f) => JSON.parse(readFileSync(new URL(f, dir), 'utf8')));
if (!runs.length) throw new Error('no docs/results/seed*.json; run dqn_lunar.py first');

const r2 = (x) => Math.round(x * 100) / 100;
const seeds = runs.map((r) => ({
  seed: r.seed,
  solvedAt: r.solved_at_episode,
  trainAvgAtStop: r.train_window_avg_at_stop,
  evalMean: r.eval.mean,
  evalShareGe200: r.eval.share_ge_200,
  outcomes: r.eval.outcomes,
  gap: r2(r.train_window_avg_at_stop - r.eval.mean),
}));
const solved = seeds.filter((s) => s.solvedAt != null);
const evalMeans = seeds.map((s) => s.evalMean);
const gaps = seeds.map((s) => s.gap);
const pooled = runs.flatMap((r) => r.eval.scores);
const outcomes = { landed: 0, crashed: 0, timeout: 0 };
for (const s of seeds) for (const k in outcomes) outcomes[k] += s.outcomes[k];

const summary = {
  seeds: seeds.length,
  solvedSeeds: solved.length,
  solvedAt: { median: median(solved.map((s) => s.solvedAt)), min: Math.min(...solved.map((s) => s.solvedAt)), max: Math.max(...solved.map((s) => s.solvedAt)) },
  evalEpisodesPerSeed: runs[0].eval.episodes,
  evalMeanAcrossSeeds: { mean: r2(mean(evalMeans)), ci95: bootstrapCI(evalMeans).map(r2), min: Math.min(...evalMeans), max: Math.max(...evalMeans) },
  seedsWithEvalMeanGe200: seeds.filter((s) => s.evalMean >= 200).length,
  trainMinusEvalGap: { mean: r2(mean(gaps)), ci95: bootstrapCI(gaps, mean, { seed: 2 }).map(r2) },
  pooledEval: { episodes: pooled.length, iqm: r2(iqm(pooled)), shareGe200: r2(pooled.filter((x) => x >= 200).length / pooled.length), outcomes },
  perSeed: seeds,
  versions: runs[0].versions,
};
writeFileSync(new URL('summary.json', dir), JSON.stringify(summary, null, 2) + '\n');
console.log(JSON.stringify({ ...summary, perSeed: undefined }, null, 2));
