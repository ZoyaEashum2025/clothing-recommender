import argparse
import os
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth


def clean_online_retail(df: pd.DataFrame, country: str = "United Kingdom"):
    logs = []
    start_rows = len(df)
    logs.append(("Raw rows", start_rows, 0))

    df = df.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()

    before = len(df)
    df = df[~df["InvoiceNo"].str.startswith("C")]
    logs.append(("Remove cancelled invoices (InvoiceNo starts with C)", len(df), before - len(df)))

    before = len(df)
    df = df.dropna(subset=["Description"])
    df["Description"] = df["Description"].astype(str).str.strip()
    df = df[df["Description"] != ""]
    logs.append(("Remove missing/empty descriptions", len(df), before - len(df)))

    before = len(df)
    df = df[df["Quantity"] > 0]
    logs.append(("Remove zero or negative quantities", len(df), before - len(df)))

    if "Country" in df.columns:
        before = len(df)
        df = df[df["Country"] == country]
        logs.append((f"Filter country == {country}", len(df), before - len(df)))

    return df, logs


def main():
    parser = argparse.ArgumentParser(description="Validate basket pipeline on UCI Online Retail")
    parser.add_argument("--input", required=True, help="Path to Online Retail .csv or .xlsx")
    parser.add_argument("--country", default="United Kingdom", help="Country filter")
    parser.add_argument("--min-support", type=float, default=0.02, help="Minimum support")
    parser.add_argument("--min-confidence", type=float, default=0.30, help="Minimum confidence")
    args = parser.parse_args()

    if args.input.lower().endswith(".xlsx"):
        raw = pd.read_excel(args.input)
    else:
        raw = pd.read_csv(args.input, encoding="ISO-8859-1")

    cleaned, logs = clean_online_retail(raw, country=args.country)

    log_df = pd.DataFrame(logs, columns=["Step", "Remaining_Rows", "Removed_Rows"])
    base = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base, "reports")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "uci_cleaning_log.csv")
    log_df.to_csv(log_path, index=False)
    print(log_df.to_string(index=False))

    sample = cleaned[["InvoiceNo", "Description"]].drop_duplicates().head(5000)
    basket = (
        sample.assign(val=1)
        .pivot_table(index="InvoiceNo", columns="Description", values="val", fill_value=0)
    )
    basket = basket.loc[:, (basket > 0).sum() >= 20] > 0

    if basket.shape[1] > 0 and len(basket) > 0:
        freq = fpgrowth(basket, min_support=args.min_support, use_colnames=True)
        if not freq.empty:
            rules = association_rules(freq, metric="confidence", min_threshold=args.min_confidence)
            rules = rules[rules["lift"] > 1.0].sort_values("lift", ascending=False)
            rules.head(50).to_csv(os.path.join(out_dir, "uci_top_rules.csv"), index=False)
            print(f"UCI baskets: {len(basket)}, items: {basket.shape[1]}, rules (lift>1): {len(rules)}")
        else:
            print("No frequent itemsets at chosen support.")
    else:
        print("Basket matrix too sparse for sample.")


if __name__ == "__main__":
    main()