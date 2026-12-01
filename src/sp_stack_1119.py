"""sp_stack_1119.py — nested arm selection + candidate file (spaceship-titanic 1119).

Members: the 4 companion TabPFN members (group-disjoint folds, prvsiyan's replay base)
+ our cat_base / cat_grp members. Stack = LR on member logits (prvsiyan config).
Arms are compared by NESTED 5-fold accuracy (fit on 4 folds, score held fold);
the winner is refit on all rows for the test side.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import sp_fe

sp_fe.set_root(os.environ.get("SP_ROOT", "."))
MEMBERS = ["frozen", "ft", "ftrefit", "ft_long_ne2"]


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def load_all(n_train):
    oof_c, tst_c = sp_fe.load_companion()
    fold = oof_c["fold"].astype(int).values
    train = sp_fe.read_csv("train.csv")
    y = train["Transported"].astype(bool).values
    Z = np.column_stack([logit(oof_c[m].values) for m in MEMBERS])
    ZT = np.column_stack([logit(tst_c[m].values) for m in MEMBERS])
    members = {m: (Z[:, j], ZT[:, j]) for j, m in enumerate(MEMBERS)}

    import os
    for nm in ("cat_base", "cat_grp"):
        p = "out/%s_oof.npy" % nm
        if os.path.exists(sp_fe._check(p)):
            with sp_fe.gopen(p, "rb") as f:
                o = np.load(f).astype(float)
            with sp_fe.gopen(p.replace("_oof", "_test"), "rb") as f:
                t = np.load(f).astype(float)
            members[nm] = (logit(o), logit(t))
    return y, fold, members


def nested_acc(keys, members, y, fold, C=1.0):
    cols = [members[k][0] for k in keys]
    Z = np.column_stack(cols)
    pred = np.full(len(y), np.nan)
    for f in range(1, 6):
        fit = fold != f
        hold = fold == f
        lr = LogisticRegression(C=C, max_iter=1000)
        lr.fit(Z[fit], y[fit])
        pred[hold] = lr.predict_proba(Z[hold])[:, 1]
    return float(accuracy_score(y, pred >= 0.5))


def main():
    train = sp_fe.read_csv("train.csv")
    test = sp_fe.read_csv("test.csv")
    y, fold, members = load_all(len(train))
    print("members:", list(members), flush=True)

    arms = {
        "companion4": ["frozen", "ft", "ftrefit", "ft_long_ne2"],
        "plus_cat_grp": ["frozen", "ft", "ftrefit", "ft_long_ne2", "cat_grp"],
        "plus_both_cats": ["frozen", "ft", "ftrefit", "ft_long_ne2", "cat_base", "cat_grp"],
    }
    results = {}
    for nm, keys in arms.items():
        results[nm] = nested_acc(keys, members, y, fold)
        print("arm %s nested %.6f" % (nm, results[nm]), flush=True)

    best_nm = max(results, key=results.get)
    best_keys = arms[best_nm]
    C_nested = None
    if results[best_nm] >= results["companion4"]:
        cands = [0.1, 0.3, 1.0, 3.0, 10.0]
        scores = []
        for C in cands:
            scores.append(nested_acc(best_keys, members, y, fold, C=C))
        results.update({"%s_C%s" % (best_nm, c): s for c, s in zip(cands, scores)})
        C_nested = cands[int(np.argmax(scores))]
        print("nested C pick", C_nested, flush=True)

    print("BEST", best_nm, "C", C_nested or 1.0, flush=True)
    sp_fe.save_json("out/stack_report.json", {"arms": results, "best": best_nm,
                                              "C": C_nested or 1.0, "keys": best_keys})
    keys = best_keys
    Z = np.column_stack([members[k][0] for k in keys])
    ZT = np.column_stack([members[k][1] for k in keys])
    lr = LogisticRegression(C=C_nested or 1.0, max_iter=1000).fit(Z, y)
    prob = lr.predict_proba(ZT)[:, 1]
    sub = test[["PassengerId"]].copy()
    sub["Transported"] = prob >= 0.5
    with sp_fe.gopen("out/submission_sp1119.csv", "w") as f:
        sub.to_csv(f, index=False)
    print("wrote out/submission_sp1119.csv", sub.shape, "positives", int(sub["Transported"].sum()))


if __name__ == "__main__":
    main()
