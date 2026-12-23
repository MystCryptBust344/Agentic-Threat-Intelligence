"""diagnose_saga_convergence.py: diagnostic only, not part of the pipeline.
Refits the SAME pipeline (make_pipeline) on the SAME saved train split with a different
saga max_iter, and reports overall and "contains" results. Nothing is saved; the
production model is not changed. Usage: python -X utf8 diagnose_saga_convergence.py 1000 5000
(the 5000-iteration fit takes about 33 minutes on a laptop CPU)."""
import sys, time, warnings
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from collections import Counter
from sklearn.exceptions import ConvergenceWarning
from features import *
from features import relation_scores
from train_relation_extractor import make_pipeline
raw = load_tire(); sk = load_split_membership(); which = {k: n for n, ks in sk.items() for k in ks}
parts = {"train": [], "val": [], "test": []}
for i in iter_tire_instances(raw):
    parts[which[text_key(i.text)]].append(i)
X = {n: [instance_feature(i) for i in p] for n, p in parts.items()}
y = {n: [i.label for i in p] for n, p in parts.items()}
for it in [int(a) for a in sys.argv[1:]]:
    pipe = make_pipeline(); pipe.set_params(clf__max_iter=it)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(X["train"], y["train"])
    conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    cl = list(pipe.classes_); clf = pipe.named_steps["clf"]
    print(f"\nmax_iter={it}: n_iter={clf.n_iter_[0]} converged={conv} fit {time.time()-t0:.0f}s; "
          f"intercept(contains)={clf.intercept_[cl.index('contains')]:.2f}")
    for n in ("train", "val", "test"):
        pred = pipe.predict(X[n]); gold = np.array(y[n]); m = gold == "contains"
        f1 = relation_scores(y[n], list(pred))
        tp = int(((pred == "contains") & m).sum()); fp = int(((pred == "contains") & ~m).sum())
        print(f"  {n}: acc {np.mean(pred == gold):.4f} macroF1 {f1.get('macro_f1', f1)}; contains "
              f"{tp}/{int(m.sum())} correct, {fp} false positives; predicted as "
              f"{dict(Counter(pred[m]).most_common(4))}", flush=True)
