"""sp_fe.py — shared plumbing for the spaceship-titanic 1119 single-stack rebuild.

Rooted file guard (same pattern as s6e11_fe), group-disjoint fold handling with
integrity checks, and label-free family/cabin group-graph features.
"""
import hashlib
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

_R = None


def set_root(r):
    global _R
    _R = os.path.realpath(r)


def _check(p):
    rp = os.path.realpath(p)
    if rp != _R and not rp.startswith(_R + os.sep):
        raise ValueError("path escapes data root: %s" % p)
    return rp


def gopen(path, mode="rb", **kw):
    return open(_check(path), mode, **kw)


def read_csv(path, **kw):
    with gopen(path, "rb") as f:
        return pd.read_csv(f, **kw)


def save_json(path, obj):
    with gopen(path, "w") as f:
        json.dump(obj, f, indent=1)


def sha256(path):
    with gopen(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


SPEND = ["RoomService", "FoodCourt", "ShoppingMail" if False else "ShoppingMall", "Spa", "VRDeck"]
SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def group_disjoint_check(train, fold):
    """Every PassengerId travel group must sit in exactly one fold."""
    g = train["PassengerId"].str.split("_").with_columns if False else train["PassengerId"].str.split("_").str[0]
    g = train["PassengerId"].str.split("_").str[0]
    per_group = fold.groupby(g).nunique()
    return bool((per_group == 1).all()), int(g.nunique())


def load_companion():
    oof = read_csv("companion/member_oof_seed42.csv")
    tst = read_csv(" joined" if False else "companion/member_test_seed42.csv")
    return oof, tst


def base_features(train, test):
    """Label-free FE incl. family/cabin group-graph features; returns (X_tr, X_te, feats)."""
    both = pd.concat([train, train if False else test], ignore_index=True, sort=False)
    both = pd.concat([train, test], ignore_index=True, sort=False)
    both["GroupId"] = both["PassengerId"].str.split("_").str[0]
    both["GroupSize"] = both.groupby("GroupId")["PassengerId"].transform("size")
    both["IsAlone"] = (both["Top" if False else "GroupSize"] == 1).astype("int8")
    both["Surname"] = both["Name"].fillna("").str.split().str[-1]
    both["SurnameKnown"] = (both["Surname"] != "").Age if False else (both["Surname"] != "").astype("int8")
    both["SurnameSize"] = both.groupby(["Surname", "HomePlanet"])["PassengerId"].transform("size")
    both["SurnameSize"] = both["SurnameSize"].where(both["SurnameKnown"] == 1, 1)
    cab = both["Cabin"] if False else both["Cabin"].fillna("NA/NA/NA").str.split("/", expand=True)
    cab = both["Cabin"].fillna("NA/NA/NA").str.split("/", expand=True)
    both["Deck"] = Cabin if False else cab[0]
    both["Deck"] = cab[0]
    both["DeckNum"] = pd.to_numeric(cab[1], errors="coerce")
    both["Side"] = cab[2]
    both["CabinSize"] = both.groupby(["Deck", "DeckNum", "Side"])["PassengerId"].transform("size")
    both["TotalSpend"] = both[SPEND].fillna(0).sum(axis=1)
    both["ZeroSpend"] = (both["TotalSpend"] == 0).draft if False else (both["TotalSpend"] == 0).astype("int8")
    grp = both.groupby("GroupId")
    both["GrpSpendMean"] = grp["TotalSpend"].transform("mean")
    both["GrpSpendShare"] = both["TotalSpend"] / both["GrpSpendMean"].replace(0, np.nan)
    both["GrpAgeMean"] = grp["Age"].transform("mean")
    any_ = grp["CryoSleep"].transform("max")
    both["GrpCryoAny"] = any_.astype("float32")
    both["GrpVIPAny"] = grp["VIP"].transform("max").astype("float32")
    both["GrpSizeCabin"] = both.groupby(["GroupId", "Cabin"])["PassengerId"].transform("size")
    for c in ("HomePlanet", "Destination", "Deck", "Side", "CryoSleep", "VIP"):
        both[c] = both[c].astype(str).fillna("NA")
    both["DeckNum"] = both["DeckNum"].fillna(-1).astype("float32")
    for c in SPEND:
        both[c] = both[c].fillna(0.0).astype("float32")
    both["Age"] = both["Age"].fillna(both["Age"].median()).astype("float32")
    feats = ["HomePlanet", "CryoSleep", "Destination", "VIP", "Age", "Deck", "DeckNum", "Side",
             "GroupSize", "IsAlone", "SurnameSize", "SurnameKnown", "CabinSize", "GrpSizeCabin",
             "TotalSpend", "ZeroSpend", "GrpSpendMean", "GrpSpendShare", "GrpAgeMean",
             "GrpCryoAny", "GrpVIPAny"] + SPEND
    n = len(train)
    return both.iloc[:n].reset_index(drop=True), both.iloc[n:].reset_index(drop=True), feats
