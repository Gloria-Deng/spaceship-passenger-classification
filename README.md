<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# Spaceship Titanic — Passenger Dimensional Transport Classification

An independent engineering solution for the **Kaggle Spaceship Titanic** binary classification competition. Using pre-boarding passenger spending records, cabin spatial topology encoding (deck / cabin number / port-or-starboard side), and travel-group / family structure, the pipeline predicts whether a passenger was transported to another dimension, evaluated by **Classification Accuracy**.

---

## Key Results & Validation

| Pipeline Stage | Strict Group-Disjoint Local CV OOF | Public LB Accuracy | Notes |
|---|---|---|---|
| **Primary Ensemble Pipeline (Sub `58028707`)** | — | **0.82604** | Full-feature travel-group topology + multi-model thresholded ensemble |
| **5-Fold Strict Group-Disjoint Stacking (Sub `58524847`)** | **0.831704** | **0.82511** | Strictly isolated by passenger group ID to prevent cabin/family leakage across folds |

---

## Technical Approach

1. **Group & Cabin Spatial Topology Feature Engineering (`src/sp_fe.py`)**:
   - Decomposes `PassengerId` (group ID + member index) and `Cabin` (`Deck / Num / Side`) into exact physical coordinate features;
   - Computes leak-free same-group and same-surname party sizes, solo-traveler indicators, total and fractional spending across amenities (`RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`), and interaction features with zero-spend `CryoSleep` indicators;
   - Builds group-level aggregate means and within-group spending deviations to capture coordinated family/group cryo-sleep purchasing patterns.
2. **Group-Disjoint CatBoost + Diverse Stacking Ensemble (`src/sp_cat_1119.py`, `src/sp_stack_1119.py`)**:
   - Uses `StratifiedGroupKFold` keyed by passenger group ID for strictly leak-free validation;
   - Combines CatBoost with native categorical handling for high-order categorical interactions, alongside gradient-boosted trees and a regularized meta-learner in OOF probability space with calibrated classification threshold tuning.

---

## Repository Structure

```text
spaceship-passenger-classification/
├── src/
│   ├── sp_fe.py          # Cabin spatial decomposition, spending distributions, and group aggregation features
│   ├── sp_cat_1119.py    # Group-disjoint 5-fold CatBoost training and validation
│   └── sp_stack_1119.py  # Out-of-fold multi-base-learner stacking meta-model and submission export
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run group-disjoint 5-fold CatBoost baseline
SP_ROOT=data python src/sp_cat_1119.py --out outputs

# 2. Train stacking meta-model and export submission
SP_ROOT=data python src/sp_stack_1119.py --out outputs
```
