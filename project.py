import os
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from sklearn.metrics.pairwise import cosine_similarity

SEED = 42
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
MODEL_DIR = os.path.join(BASE, "models")
REPORT_DIR = os.path.join(BASE, "reports")
SALE_MONTHS = {6, 7, 11, 12}


def build_catalogue():
    rng = np.random.default_rng(SEED)
    cats = {
        "Tops": ["Kurta", "Tee", "Blouse", "Tank", "Shirt", "Tunic", "Hoodie", "Chiffon", "Polo", "Wrap"],
        "Bottoms": ["Jeans", "Trousers", "Skirt", "Cargo", "Shorts", "Palazzo", "Chinos", "Leggings", "Midi", "Joggers"],
        "Accessories": ["Belt", "Scarf", "Tote", "Glasses", "Watch", "Earrings", "Cap", "Bag", "Claw", "Ring"],
        "Outerwear": ["Jacket", "Blazer", "Cardigan", "Coat", "Bomber", "Shawl", "Vest", "Shacket", "Bolero", "Kimono"],
        "Footwear": ["Sneakers", "Heels", "Loafers", "Sandals", "Slides", "Boots", "Flats", "Mules", "Shoes", "Clogs"],
        "Loungewear": ["Pajama", "Robe", "ShortsSet", "ThermalTop", "ThermalBot", "Slippers", "Modal", "Mask", "HoodRobe", "Socks"],
    }
    rows = []
    pid = 101
    for cat, names in cats.items():
        for name in names:
            row = {
                "product_id": "P" + str(pid),
                "product_name": cat + " " + name,
                "category": cat,
                "price": round(float(rng.uniform(800, 7500)), 2),
            }
            rows.append(row)
            pid += 1
    return pd.DataFrame(rows)


def get_bundles():
    return [
        ("Casual Set", ["P101", "P111", "P121"], 0.14, False),
        ("Office Set", ["P103", "P112", "P125"], 0.11, False),
        ("Street Set", ["P102", "P114", "P127"], 0.10, False),
        ("Winter Set", ["P105", "P131", "P141"], 0.09, False),
        ("Sale Festive", ["P108", "P116", "P128"], 0.22, True),
        ("Sale Resort", ["P106", "P115", "P124"], 0.18, True),
    ]


def generate_data(n_baskets=6000, n_customers=350):
    rng = np.random.default_rng(SEED)
    cat = build_catalogue()
    pids = cat["product_id"].to_numpy()
    prices = dict(zip(cat["product_id"], cat["price"]))
    weights = rng.dirichlet(np.ones(len(pids)) * 1.8)
    custs = ["C" + str(i) for i in range(n_customers)]
    start = pd.Timestamp("2026-01-01 09:00:00")
    times = [start + pd.Timedelta(seconds=int(s)) for s in np.sort(rng.integers(0, 240 * 86400, size=n_baskets))]

    rows = []
    for i in range(n_baskets):
        oid = "O" + str(10000 + i)
        ts = times[i]
        is_sale = ts.month in SALE_MONTHS
        items = set()
        for _, b_items, prob, sale_only in get_bundles():
            p = 0.01 if (sale_only and not is_sale) else prob * (1.35 if is_sale else 1.0)
            if rng.random() < min(p, 0.45):
                items.update(b_items)
        noise_n = int(rng.integers(2, 6) if is_sale else rng.integers(1, 4))
        noise = rng.choice(pids, size=noise_n, replace=False, p=weights)
        items.update(noise.tolist())
        for item in items:
            rows.append({
                "order_id": oid,
                "timestamp": ts,
                "customer_id": custs[int(rng.integers(0, n_customers))],
                "product_id": item,
                "quantity": 1,
                "unit_price": prices[item],
                "is_sale_period": is_sale,
            })
    return pd.DataFrame(rows), cat


def to_basket(tx):
    return tx.groupby(["order_id", "product_id"])["product_id"].count().unstack(fill_value=0) > 0


def mine_rules(basket, min_sup=0.015, min_conf=0.25):
    t0 = time.perf_counter()
    ap_items = apriori(basket, min_support=min_sup, use_colnames=True)
    ap_sec = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    fp_items = fpgrowth(basket, min_support=min_sup, use_colnames=True)
    fp_sec = round(time.perf_counter() - t0, 4)

    rules = association_rules(fp_items, metric="confidence", min_threshold=min_conf) if not fp_items.empty else pd.DataFrame()
    if not rules.empty:
        rules = rules[rules["lift"] > 1.0].sort_values("lift", ascending=False).reset_index(drop=True)
    return rules, ap_sec, fp_sec, len(ap_items), len(fp_items)


def recommend_items(basket_items, rules, sim_df, pop_index, cat_df, is_sale=False, top_k=5):
    seen = set(basket_items)
    price_map = dict(zip(cat_df["product_id"], cat_df["price"]))
    name_map = dict(zip(cat_df["product_id"], cat_df["product_name"]))
    avg_price = float(np.mean([price_map.get(i, 2500.0) for i in basket_items])) if basket_items else 2500.0
    sale_only_ids = {"P108", "P116", "P128", "P106", "P115", "P124"}
    recs = {}

    if not rules.empty:
        for _, r in rules.iterrows():
            ants, cons = set(r["antecedents"]), set(r["consequents"])
            if ants.issubset(seen) and r["lift"] >= 1.5 and r["confidence"] >= 0.30:
                for item in cons:
                    if item in seen or (not is_sale and item in sale_only_ids):
                        continue
                    if price_map.get(item, 0.0) > avg_price * 2.5:
                        continue
                    score = float(r["lift"] * r["confidence"])
                    if item not in recs or score > recs[item]["score"]:
                       lift_val = float(r["lift"])
                       conf_val = float(r["confidence"])
                       ev_text = "Rule lift=" + format(lift_val, ".2f") + ", conf=" + format(conf_val, ".2f")
                       recs[item] = {
                         "product_id": item,
                         "product_name": name_map.get(item, item),
                         "score": round(score, 4),
                         "evidence": ev_text,
                }

    valid = [i for i in basket_items if i in sim_df.index]
    if valid:
        sim_scores = sim_df.loc[valid].mean(axis=0).drop(labels=list(seen), errors="ignore").sort_values(ascending=False)
        for item, val in sim_scores.items():
            if item in recs or price_map.get(item, 0.0) > avg_price * 2.5:
                continue
            sim_val = float(val)
            recs[item] = {
                    "product_id": item,
                    "product_name": name_map.get(item, item),
                    "score": round(sim_val, 4),
                    "evidence": "Similarity=" + format(sim_val, ".3f"),
                }

    ranked = sorted(recs.values(), key=lambda x: x["score"], reverse=True)
    for item in pop_index:
        if len(ranked) >= top_k:
            break
        if item not in seen and all(r["product_id"] != item for r in ranked):
            ranked.append({"product_id": item, "product_name": name_map.get(item, item), "score": 0.0, "evidence": "Popularity fallback"})
    return ranked[:top_k]


def main():
    
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)   
    os.makedirs(REPORT_DIR, exist_ok=True) 
    tx, cat = generate_data()
    tx.to_csv(os.path.join(DATA_DIR, "clothing_transactions.csv"), index=False)
    cat.to_csv(os.path.join(DATA_DIR, "product_catalogue.csv"), index=False)

    order_times = tx.groupby("order_id")["timestamp"].min().sort_values()
    cut = int(len(order_times) * 0.8)
    train_b = to_basket(tx[tx["order_id"].isin(set(order_times.iloc[:cut].index))])
    test_b = to_basket(tx[tx["order_id"].isin(set(order_times.iloc[cut:].index))]).reindex(columns=train_b.columns, fill_value=False)

    sens = []
    for sup in [0.05, 0.02, 0.015]:
        r, ap_s, fp_s, ap_n, fp_n = mine_rules(train_b, min_sup=sup)
        sens.append({"support": sup, "ap_sec": ap_s, "fp_sec": fp_s, "ap_itemsets": ap_n, "fp_itemsets": fp_n, "rules": len(r)})
    sens_df = pd.DataFrame(sens)
    sens_df.to_csv(os.path.join(REPORT_DIR, "support_sensitivity.csv"), index=False)
    print(sens_df.to_string(index=False))

    rules, _, _, _, _ = mine_rules(train_b, min_sup=0.015, min_conf=0.25)
    sim_df = pd.DataFrame(cosine_similarity(train_b.astype(float).T), index=train_b.columns, columns=train_b.columns)
    pop_index = list(train_b.sum(axis=0).sort_values(ascending=False).index)

    test_pairs = [
        ([c for c, f in row.items() if f][:-1], [c for c, f in row.items() if f][-1])
        for _, row in test_b.iterrows() if row.sum() >= 2
    ][:400]
    eval_rows = []
    for k in [1, 3, 5]:
        pop_hits, sim_hits, seen_items = 0, 0, set()
        for ctx, target in test_pairs:
            pop_recs = [x for x in pop_index if x not in ctx][:k]
            sim_recs = [r["product_id"] for r in recommend_items(ctx, rules, sim_df, pop_index, cat, top_k=k)]
            seen_items.update(sim_recs)
            pop_hits += int(target in pop_recs)
            sim_hits += int(target in sim_recs)
        n = max(len(test_pairs), 1)
        eval_rows.append({"K": k, "Pop_Hit_K": round(pop_hits / n, 4), "Rec_Hit_K": round(sim_hits / n, 4), "Coverage": round(len(seen_items) / len(train_b.columns), 4)})
    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(os.path.join(REPORT_DIR, "offline_evaluation.csv"), index=False)
    print(eval_df.to_string(index=False))

    plt.figure(figsize=(6, 4))
    tx.groupby("order_id")["product_id"].nunique().hist(bins=12)
    plt.savefig(os.path.join(REPORT_DIR, "eda_basket_size.png"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 4))
    tx["product_id"].value_counts().head(10).plot(kind="bar")
    plt.savefig(os.path.join(REPORT_DIR, "eda_top10.png"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 4))
    pd.to_datetime(tx["timestamp"]).dt.month.value_counts().sort_index().plot(kind="bar")
    plt.savefig(os.path.join(REPORT_DIR, "eda_monthly.png"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    tx.merge(cat, on="product_id")["category"].value_counts().plot(kind="bar")
    plt.savefig(os.path.join(REPORT_DIR, "eda_categories.png"), bbox_inches="tight")
    plt.close()

    joblib.dump({"rules": rules, "sim_df": sim_df, "pop_index": pop_index, "cat": cat}, os.path.join(MODEL_DIR, "artifact.joblib"))
    print("DONE")


if __name__ == "__main__":
    main()