import pandas as pd
from project import build_catalogue, generate_data, to_basket, recommend_items


def test_catalogue_and_synthetic_data_scale():
    tx, cat = generate_data()
    assert len(cat) >= 50
    assert cat["category"].nunique() >= 5
    assert tx["order_id"].nunique() >= 5000


def test_to_basket_one_hot_and_support():
    tx = pd.DataFrame([
        {"order_id": "O1", "product_id": "P101"},
        {"order_id": "O1", "product_id": "P111"},
        {"order_id": "O2", "product_id": "P101"},
        {"order_id": "O3", "product_id": "P111"},
    ])
    basket = to_basket(tx)
    assert basket.shape == (3, 2)
    support_p101 = (basket["P101"] > 0).mean()
    assert round(float(support_p101), 4) == round(2 / 3, 4)


def test_recommendations_exclude_seen_items():
    cat = build_catalogue()
    rules = pd.DataFrame([
        {
            "antecedents": frozenset({"P101"}),
            "consequents": frozenset({"P101", "P111"}),
            "support": 0.05,
            "confidence": 0.70,
            "lift": 3.0,
        }
    ])
    pids = list(cat["product_id"])
    sim_df = pd.DataFrame(0.1, index=pids, columns=pids)
    recs = recommend_items(["P101"], rules, sim_df, pids, cat, is_sale=True, top_k=5)
    rec_ids = [r["product_id"] for r in recs]
    assert "P101" not in rec_ids
    assert len(recs) == 5


def test_sale_period_blocks_sale_only_items():
    cat = build_catalogue()
    rules = pd.DataFrame([
        {
            "antecedents": frozenset({"P101"}),
            "consequents": frozenset({"P108"}),
            "support": 0.05,
            "confidence": 0.80,
            "lift": 4.0,
        }
    ])
    pids = list(cat["product_id"])
    sim_df = pd.DataFrame(0.0, index=pids, columns=pids)
    safe_pop = [p for p in pids if p not in {"P108", "P116", "P128", "P106", "P115", "P124"}]
    recs = recommend_items(["P101"], rules, sim_df, safe_pop, cat, is_sale=False, top_k=5)
    rec_ids = [r["product_id"] for r in recs]
    assert "P108" not in rec_ids


def test_top_k_respects_limit():
    cat = build_catalogue()
    rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    pids = list(cat["product_id"])
    sim_df = pd.DataFrame(0.2, index=pids, columns=pids)
    recs = recommend_items(["P101"], rules, sim_df, pids, cat, is_sale=True, top_k=3)
    assert len(recs) == 3