"""Block-incremental use with update accounting on synthetic data (no biological meaning)."""
import numpy as np
from iermt import IERMTStream
from iermt.metrics import balanced_accuracy, jaccard, transition

rng = np.random.default_rng(42)
model = IERMTStream("persistent_replay", random_state=42001, min_generations=50, patience=20)
probe_x = rng.normal(size=(300, 12))
label = lambda x: ((x[:, 0] > x[:, 1]) ^ (rng.random(len(x)) < 0.15)).astype(int)      # 15% label noise
probe_y = label(probe_x)
before, pairs = None, None
print("block  balanced_accuracy  harmful  repaired  pair_continuity  inputs  replayed_rows")
for block in range(4):
    x = rng.normal(size=(40, 12)) + 0.5 * block * rng.normal(size=12)       # inputs drift, the rule does not
    y = label(x)
    model.partial_fit(x, y)
    now, relations = model.predict(probe_x), model.relations()
    change = transition(probe_y, before, now) if block else dict(harmful=0, repaired=0)
    print(f"{block:5}  {balanced_accuracy(probe_y, now):17.3f}  {change['harmful']:7.3f}  {change['repaired']:8.3f}  "
          f"{jaccard(pairs, relations) if block else float('nan'):15.2f}  {model.n_features_used_:6}  {len(model.learner_.replay_y):13}")
    before, pairs = now, relations
print(model.export_rules())
