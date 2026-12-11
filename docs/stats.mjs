// Small, dependency-free statistics used by summarize.mjs and the demo page.

export function mean(xs) { return xs.reduce((a, b) => a + b, 0) / xs.length; }

export function median(xs) {
  const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Interquartile mean: mean of the middle 50% (Agarwal et al. 2021, "rliable"). */
export function iqm(xs) {
  const s = [...xs].sort((a, b) => a - b), n = s.length;
  const lo = Math.floor(n * 0.25), hi = Math.ceil(n * 0.75);
  return mean(s.slice(lo, hi));
}

export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Percentile bootstrap CI of stat(xs), resampling xs. Seeded, so reproducible. */
export function bootstrapCI(xs, stat = mean, { reps = 10000, level = 0.95, seed = 1 } = {}) {
  const r = rng(seed), n = xs.length, vals = new Float64Array(reps), buf = new Array(n);
  for (let i = 0; i < reps; i++) {
    for (let j = 0; j < n; j++) buf[j] = xs[Math.floor(r() * n)];
    vals[i] = stat(buf);
  }
  vals.sort();
  const a = (1 - level) / 2;
  return [vals[Math.floor(a * reps)], vals[Math.min(reps - 1, Math.floor((1 - a) * reps))]];
}

/** Rolling mean over the last w values (shorter at the start), as the notebook's deque(maxlen=100). */
export function rolling(xs, w = 100) {
  const out = [];
  let s = 0;
  for (let i = 0; i < xs.length; i++) {
    s += xs[i];
    if (i >= w) s -= xs[i - w];
    out.push(s / Math.min(i + 1, w));
  }
  return out;
}
