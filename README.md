# "Solved" is not a landing rate: DQN on LunarLander, 10 seeds

The notebook trains a DQN on Gymnasium's `LunarLander-v3`. It stops as soon as the 100-episode **training** average reaches 200, then prints "Environment solved". I ran the same agent on 10 seeds and evaluated every saved checkpoint as it would be used: greedy, on 100 fresh episodes it never trained on.

| | result (10 seeds × 100 held-out episodes) |
|---|---|
| runs that print "solved" | 10 / 10, at training episodes 560–853 (median 684.5) |
| greedy score of the saved checkpoint, mean over seeds | **195.5** (95% bootstrap CI 179–209; per-seed range 138–218) |
| checkpoints that average ≥ 200 on fresh episodes | **6 / 10** |
| fresh episodes scoring ≥ 200 | **65%** |
| fresh episodes that end landed / hovering until the 1,000-step timeout / crashed or off-screen | 83.2% / **12.7%** / 4.1% |

Every number is in `docs/results/summary.json`, built by `node summarize.mjs` from the per-seed files `docs/results/seed0..9.json`.

**What this shows**

- "Solved" is a statement about an average during training. It is not a success rate. A checkpoint that "solved" the task still fails about one fresh episode in three by the 200-point bar, and the per-seed means range from 138 to 218.
- The main failure is not crashing but **hovering**: 12.7% of fresh episodes reach the 1,000-step limit without landing. Hovering avoids the −100 crash penalty, and an average reward hides this failure. The flight recorder in the demo replays real examples.
- I expected the stopping rule to overstate the checkpoint, since it stops on a lucky streak (winner's curse). It does not, measurably: training average at stop minus greedy mean = +5.2, 95% CI −7.9 to +21.8. Reported as a negative result.

## Demo

`npm run demo`, then open http://localhost:8080. The page shows the training curves of all seeds, every held-out episode per seed, and a **flight recorder** that replays recorded landings, hovers and crashes from the real runs (world coordinates from Box2D). No Python needed to view it.

## Reproduce

```bash
pip install -r requirements.txt     # gymnasium 1.4.0 + box2d 2.3.10 + torch 2.15 (CPU is fine)
python dqn_lunar.py --seed 0 --out docs/results/seed0.json   # ~20 min on one CPU core; repeat for seeds 0-9
node summarize.mjs                  # rebuilds docs/results/summary.json
npm test                            # 4 tests: stats helpers + consistency of the committed runs
```

`dqn_lunar.py` is the notebook's network, hyperparameters, replay memory, agent and training loop, copied as they are. What it adds:
- seeds for Python, NumPy, PyTorch and every environment reset;
- after the notebook's stopping rule fires, a greedy evaluation on 100 episodes (environment seeds 10000–10099, never used in training);
- an outcome for each evaluation episode, and a few recorded trajectories for the demo.

The only behavioural change is the replay memory: a `deque(maxlen=...)` instead of `list` + `del memory[0]`. It holds the same contents and is O(1).

## Notes on the original notebook

- `Copy_of_Deep_Q_Learning_for_Lunar_Landing_Completedcode.ipynb` is unchanged. Its one run "solved" at episode 600 (training average 200.96) and printed "solved in 500 episodes", because the message subtracts the 100-episode window. Episode 600 falls inside the 560–853 range seen here.
- `Network(seed=42)` calls `torch.manual_seed(42)` inside the constructor. Every network therefore starts from the same weights, whatever seed is chosen elsewhere. The 10 seeds here vary exploration, replay sampling and the environment, but not initialisation, so the true seed-to-seed spread is probably wider than reported.
- The notebook never evaluates without exploration noise, and never on episodes it did not train on.

## Limitations

- 10 seeds and 100 evaluation episodes per seed. The across-seed CI is about ±15 points.
- Network initialisation is fixed (see above).
- Outcomes are classified from the final reward (+100 at rest, −100 crash or off-screen) and the time limit. "Landed" means the lander came to rest, not necessarily on the pad.
- One algorithm with the notebook's hyperparameters; nothing was tuned.

MIT License.
