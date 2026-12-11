import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { mean, median, iqm, bootstrapCI, rolling } from '../docs/stats.mjs';

test('mean, median, IQM', () => {
  assert.equal(mean([1, 2, 3, 4]), 2.5);
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([4, 1, 3, 2]), 2.5);
  // IQM drops the bottom and top quarter: outliers do not move it
  assert.equal(iqm([1, 2, 3, 4, 5, 6, 7, 8]), 4.5);
  assert.equal(iqm([-1000, 2, 3, 4, 5, 6, 7, 1000]), 4.5);
});

test('bootstrap CI is reproducible and brackets the mean', () => {
  const xs = [138.16, 211.91, 167.53, 194.32, 201.3, 214.86, 189.11, 205.28];
  const a = bootstrapCI(xs), b = bootstrapCI(xs);
  assert.deepEqual(a, b);
  assert.ok(a[0] < mean(xs) && mean(xs) < a[1]);
  assert.deepEqual(bootstrapCI([5, 5, 5]), [5, 5]);
});

test('rolling mean matches the notebook deque(maxlen=100) window', () => {
  const xs = Array.from({ length: 150 }, (_, i) => i);
  const r = rolling(xs, 100);
  assert.equal(r[0], 0);
  assert.equal(r[99], mean(xs.slice(0, 100)));
  assert.equal(r[149], mean(xs.slice(50, 150)));
});

test('committed results are consistent with the notebook stopping rule', () => {
  const p = new URL('../docs/results/summary.json', import.meta.url);
  if (!existsSync(p)) return;
  const s = JSON.parse(readFileSync(p, 'utf8'));
  for (const seed of s.perSeed) {
    const run = JSON.parse(readFileSync(new URL(`../docs/results/seed${seed.seed}.json`, import.meta.url), 'utf8'));
    if (run.solved_at_episode == null) continue;
    const last100 = run.train_scores.slice(-100);
    // the run stopped at the first episode whose 100-episode training average reached 200
    assert.ok(mean(last100) >= 199.995, `seed ${seed.seed}`);
    const before = rolling(run.train_scores, 100).slice(99, -1);
    assert.ok(before.every((v) => v < 200.005), `seed ${seed.seed} crossed earlier`);
    assert.equal(run.eval.scores.length, run.eval.episodes);
  }
});
