import os
import joblib
import pandas as pd
import streamlit as st
from project import recommend_items

st.set_page_config(page_title="Outfit Recommender", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
ART_PATH = os.path.join(BASE, "models", "artifact.joblib")
REPORT_DIR = os.path.join(BASE, "reports")

st.title("Online Clothing Store — Smart Outfit Recommender")
st.caption("Product recommendation and association rule explorer tailored to customer basket items.")

if not os.path.exists(ART_PATH):
    st.error("models/artifact.joblib not found. Please run `py project.py` first.")
    st.stop()

art = joblib.load(ART_PATH)
cat = art["cat"]
rules = art["rules"]
sim_df = art["sim_df"]
pop_index = art["pop_index"]

price_map = dict(zip(cat["product_id"], cat["price"]))
cat_map = dict(zip(cat["product_id"], cat["category"]))
name_map = dict(zip(cat["product_id"], cat["product_name"]))
options = {f"{r.product_name} ({r.product_id})": r.product_id for r in cat.itertuples()}
option_keys = list(options.keys())
default_items = [k for k in option_keys if k.startswith("Tops Kurta")][:1] or option_keys[:1]

if "basket_selection" not in st.session_state:
    st.session_state["basket_selection"] = default_items

tab1, tab2, tab3, tab4 = st.tabs([
    "Customer View",
    "Store Insights",
    "Rules Explorer",
    "UCI Validation",
])

with tab1:
    col_l, col_r = st.columns([2, 1])
    with col_l:
     def _reset_basket():
        st.session_state["basket_selection"] = default_items

    def _clear_basket():
        st.session_state["basket_selection"] = []

    with col_l:
        selected = st.multiselect(
            "Select Basket Items",
            option_keys,
            key="basket_selection",
        )
        b1, b2, _ = st.columns([1, 1, 2])
        b1.button("Reset to Default", on_click=_reset_basket)
        b2.button("Clear Basket", on_click=_clear_basket)
    with col_r:
        is_sale = st.checkbox("Sale Period Active", value=True)
        top_k = st.slider("Number of Recommendations", 3, 8, 5)

    if st.button("Recommend Outfit", type="primary"):
        basket_ids = [options[x] for x in selected]
        basket_total = sum(price_map.get(i, 0.0) for i in basket_ids)

        recs = recommend_items(
            basket_ids,
            rules,
            sim_df,
            pop_index,
            cat,
            is_sale=is_sale,
            top_k=top_k,
        )
        addon_total = sum(price_map.get(r["product_id"], 0.0) for r in recs)
        bundle_total = basket_total + addon_total

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Basket Items", len(basket_ids))
        m2.metric("Current Basket Total", f"PKR {basket_total:,.0f}")
        m3.metric("Add-On Suggestions Total", f"PKR {addon_total:,.0f}")
        m4.metric("Estimated Bundle Total", f"PKR {bundle_total:,.0f}")

        st.caption(f"Active Mode: {'Sale Season' if is_sale else 'Regular Season'}")
        st.subheader("Recommended Items (Customers Also Buy)")

        if not recs:
            st.info("No recommendations available for the current basket.")
        else:
            cols = st.columns(min(3, len(recs)))
            for idx, r in enumerate(recs):
                pid = r["product_id"]
                ev = r["evidence"]
                is_rule = ev.startswith("Rule ")
                badge = "Strong Pair (Rule)" if is_rule else "Similar Shoppers"
                price = price_map.get(pid, 0.0)
                category = cat_map.get(pid, "Clothing")

                with cols[idx % len(cols)]:
                    with st.container(border=True):
                        st.markdown(f"**{idx + 1}. {r['product_name']}**")
                        st.caption(f"{category}  |  PKR {price:,.0f}  |  {badge}")
                        st.write(f"Evidence: {ev}")

with tab2:
    st.subheader("Store Data Overview (EDA Charts)")
    charts = [
        ("eda_top10.png", "Top 10 Most Purchased Products"),
        ("eda_categories.png", "Sales Share by Category"),
        ("eda_monthly.png", "Monthly Transaction Volume"),
        ("eda_basket_size.png", "Basket Size Distribution"),
    ]
    c1, c2 = st.columns(2)
    for i, (fname, title) in enumerate(charts):
        fpath = os.path.join(REPORT_DIR, fname)
        with (c1 if i % 2 == 0 else c2):
            if os.path.exists(fpath):
                st.image(fpath, caption=title, use_container_width=True)

    st.divider()
    st.subheader("Evaluation & Sensitivity Tables")
    eval_path = os.path.join(REPORT_DIR, "offline_evaluation.csv")
    sens_path = os.path.join(REPORT_DIR, "support_sensitivity.csv")

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Offline Evaluation (`offline_evaluation.csv`)**")
        if os.path.exists(eval_path):
            st.dataframe(pd.read_csv(eval_path), use_container_width=True)
        else:
            st.info("offline_evaluation.csv not found.")
    with t2:
        st.markdown("**Support Sensitivity (`support_sensitivity.csv`)**")
        if os.path.exists(sens_path):
            st.dataframe(pd.read_csv(sens_path), use_container_width=True)
        else:
            st.info("support_sensitivity.csv not found.")

with tab3:
    st.subheader("Association Rules Explorer")
    if rules is None or rules.empty:
        st.info("No rules available.")
    else:
        s1, s2 = st.columns(2)
        min_sup = s1.slider("Minimum Support", 0.015, 0.10, 0.015, step=0.005)
        min_conf = s2.slider("Minimum Confidence", 0.10, 0.95, 0.25, step=0.05)
        filtered = rules[(rules["support"] >= min_sup) & (rules["confidence"] >= min_conf)].copy()
        filtered["If Customer Buys"] = filtered["antecedents"].apply(
            lambda s: ", ".join(name_map.get(x, x) for x in s)
        )
        filtered["Also Buys"] = filtered["consequents"].apply(
            lambda s: ", ".join(name_map.get(x, x) for x in s)
        )
        show_cols = ["If Customer Buys", "Also Buys", "support", "confidence", "lift"]
        st.dataframe(filtered[show_cols].head(50), use_container_width=True)

with tab4:
    st.subheader("External Validation — UCI Online Retail")
    st.caption("Citation: Chen, D. (2015). Online Retail. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33")

    log_path = os.path.join(REPORT_DIR, "uci_cleaning_log.csv")
    top_rules_path = os.path.join(REPORT_DIR, "uci_top_rules.csv")

    if os.path.exists(log_path):
        log_df = pd.read_csv(log_path)
        raw_rows = int(log_df.iloc[0]["Remaining_Rows"]) if len(log_df) > 0 else 0
        final_rows = int(log_df.iloc[-1]["Remaining_Rows"]) if len(log_df) > 0 else 0
        u1, u2, u3 = st.columns(3)
        u1.metric("Raw UCI Rows", f"{raw_rows:,}")
        u2.metric("Rows After Cleaning & UK Filter", f"{final_rows:,}")
        u3.metric("Total Removed Rows", f"{max(0, raw_rows - final_rows):,}")

        st.markdown("**Cleaning Pipeline Log (`uci_cleaning_log.csv`)**")
        st.dataframe(log_df, use_container_width=True)
    else:
        st.info("uci_cleaning_log.csv not found.")

    st.markdown("**Top Extracted Rules (`uci_top_rules.csv`)**")
    if os.path.exists(top_rules_path):
        st.dataframe(pd.read_csv(top_rules_path).head(25), use_container_width=True)
    else:
        st.info("uci_top_rules.csv not found.")