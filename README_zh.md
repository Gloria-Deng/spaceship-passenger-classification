<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# 太空泰坦尼克号乘客异象传送预测（Spaceship Titanic）

**Kaggle Spaceship Titanic** 二分类预测竞赛独立工程方案。根据乘客登船前消费记录、船舱空间拓扑编码（甲板/房号/左右舷）与家庭同行群体结构，预测乘客是否被异次元传送，核心指标为 **Classification Accuracy**。

---

## 核心成绩与验证表现

| 方案阶段 | 本地严格分组交叉验证 OOF | 公开榜 Accuracy | 说明 |
|---|---|---|---|
| **主集成预测管线（Sub `58028707`）** | — | **0.82604** | 全特征群体图谱 + 多模型阈值协同分类 |
| **5 折严格群组隔离 Stacking（Sub `58524847`）** | **0.831704** | **0.82511** | 按旅客团体 ID 完全隔离划分，杜绝同船舱/家庭成员跨越训练集泄漏 |

---

## 原创技术方案

1. **团体与船舱拓扑结构特征工程（`src/sp_fe.py`）**：
   - 将 `PassengerId`（组编号-成员序号）与 `Cabin`（`Deck / Num / Side`）精确拆解为物理坐标特征；
   - 在不泄漏标签的前提下统计同组/同姓氏乘客人数、孤立旅伴标识、以及星际消费明细（`RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`）总量与占比与零消费低温休眠指示交叉特征；
   - 构造组级聚合均值与组内消费偏差，捕捉家庭/团队协同购买低温舱模式。
2. **组隔离 CatBoost + 多样化 Stacking 集成（`src/sp_cat_1119.py`、`src/sp_stack_1119.py`）**：
   - 使用 `StratifiedGroupKFold` 以旅客群体 ID 为组键实施严格零泄漏验证；
   - 针对分类高交互特征启用原生类别处理的 CatBoost 分类器，并与梯度提升树及元学习器在 OOF 概率空间实施正则化 Stacking 与精确分类阈值校正。

---

## 仓库结构

```text
spaceship-passenger-classification/
├── src/
│   ├── sp_fe.py          # 船舱空间拆分、消费结构分布与群体聚集特征工程
│   ├── sp_cat_1119.py    # 组隔离 5 折 CatBoost 模型训练与验证
│   └── sp_stack_1119.py  # 多基学习器折叠外 Stacking 元模型训练与提交导出
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 运行组隔离 5 折 CatBoost 基线
SP_ROOT=data python src/sp_cat_1119.py --out outputs

# 2. 训练 Stacking 元模型并导出提交
SP_ROOT=data python src/sp_stack_1119.py --out outputs
```
