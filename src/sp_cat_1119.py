"""sp_cat_1119.py — CatBoost members for the spaceship-titanic single-stack rebuild.

Group-disjoint 5-fold OOF (companion fold IDs). Config chosen honestly by prvsiyan's
inner-CV protocol: per outer fold, pick the config by mean accuracy on the other four
folds, refit on the outer-train, predict the held fold. Two members:
  cat_base : base FE only
  cat_grp  : base FE + the group-graph features
Writes cat_base/cat_grp OOF + test npy + meta json.
"""
import argparse
import time

import numpy as np
from sklearn.metrics import accuracy_score

import sp_fe

sp_fe.set_root(os.environ.get("SP_ROOT", "."))

CONFIGS = [
    {"depth": 4, "learning_rate": 0.06, "iterations": 1500, "l2_leaf_reg": 3.0},
    {"depth": 6, "learning_rate": 0.04, "iterations": 2000, "l2_leaf_reg": 3.0},
    {"depth": 8, "learning_rate": 0.03, "iterations": 2500, "l2_leaf_reg": 5.0},
]


def run_member(member, X, XT, y, folds, cat_cols, threads):
    from catboost import CatBoostClassifier, Pool

    n = len(X)
    use_grp = member == "cat_grp"
    oof = np.zeros(n)
    test_pred = np.zeros(len(XT))
    picks = {}
    for outer in range(1, 6):
        hold = folds == outer
        tr = ~hold
        scores = {}
        for cfg in CONFIGS:
            accs = []
            for inner in range(1, 6):
                if inner == outer:
                    continue
                fit = tr & (folds != inner)
                val = folds == inner
                m = CatBoostClassifier(**cfg, loss_function="Logloss", eval_metric="Accuracy",
                                       random_seed=42, thread_count=threads, verbose=0)
                m.fit(Pool(X[fit], y[fit], cat_features=cat_cols),
                      eval_set=Pool(X[val], y[val], cat_features=cat_cols),
                      use_best_model=True, verbose=0)
                accs.append(accuracy_score(y[val], m.predict(Pool(X[val], cat_features=cat_cols))))
            scores[cfg["depth"]] = float(np.mean(accs))
        best_cfg = max(CONFIGS, key=lambda c: (scores[c["depth"]], -c["depth"]))
        picks[outer] = {"depth": best_cfg["depth"], "inner_acc": scores[best_cfg["depth"]]}
        m = CatBoostClassifier(**best_cfg, loss_function="Logloss", eval_metric="Accuracy",
                               random_seed=42, thread_count=threads, verbose=0)
        m.fit(Pool(X[tr], y[tr], cat_features=cat_cols))
        oof[hold] = m.predict_proba(Pool(X[hold], cat_features=cat_cols))[:, 1]
        test_pred += m.predict_proba(Pool(XT, cat_features=cat_cols))[:, 1] / 5.0
        print("outer %d cfg depth=%d inner %.5f hold %.5f" % (
            outer, best_cfg["depth"], scores[best_cfg["depth"]],
            accuracy_score(y[hold], (oof[hold] >= 0.5).astype(bool) if False else oof[hold] >= 0.5)),
            flush=True)
    return oof, test_pred, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    train = sp_fe.read_csv("train.csv")
    test = sp_fe.read_csv("test.csv")
    y = train["Transported"].astype(bool).values
    oof_c = sp_fe.load_companion()[0]
    fold = oof_c["fold"].astype(int).values
    ok, ngrp = sp_fe.group_disjoint_check(train, oof_c.set_index("PassengerId")["fold"])
    print("group-disjoint folds ok=%s groups=%d" % (ok, ngrp), flush=True)

    Xtr, Xte, feats = sp_fe.base_features(train, test)
    cat_cols = [c for c in ("HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side")
                if c in feats]
    t0 = time.time()
    for member, use in (("cat_base", False), ("cat_grp", True)):
        drop = [c for c in feats if (not use and c.startswith("Grp"))] if False else None
        cols = feats if use else [c for c in feats if not c.startswith("Grp")]
        Xa, Xb = Xtr[cols].copy(), Xte[cols].copy()
        for d in (Xa, Xb):
            for c in d.select_dtypes("object").columns:
                if c not in cat_cols:
                    d[c] = d[c].astype("float32")
        oof, tp, picks = run_member(member, Xa, Xb, y, fold, cat_cols, args.threads)
        acc = accuracy_score(y, oof >= 0.5)
        sp_fe.save_json("%s/%s_meta.json" % (args.out, member),
                        {"member": member, "oof_acc": float(acc), "minutes": (time.time() - t0) / 60,
                         "picks": picks, "n_feats": len(cols)})
        import numpy as np2
        with sp_fe.gopen("%s/%s_oof.npy" % (args.out, member), "wb") as f:
            np.save(f, oof.astype("float32"))
        with sp_fe.gopen("%s/%s_test.npy" % (args.out, member), "wb") as f:
            np.save(f, tp.astype("float32"))
        print("%s OOF acc %.6f (%.1f min)" % (member, acc, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
