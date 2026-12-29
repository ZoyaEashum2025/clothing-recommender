import argparse
import os
import joblib
from project import recommend_items


def main():
    parser = argparse.ArgumentParser(description="CLI Outfit Recommender")
    parser.add_argument("--items", nargs="+", default=["P101"], help="Product IDs, e.g. P101 P111")
    parser.add_argument("--sale", action="store_true", help="Enable sale period filter")
    parser.add_argument("--top-k", type=int, default=5, help="Number of recommendations")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    art_path = os.path.join(base, "models", "artifact.joblib")
    art = joblib.load(art_path)

    recs = recommend_items(
        args.items,
        art["rules"],
        art["sim_df"],
        art["pop_index"],
        art["cat"],
        is_sale=args.sale,
        top_k=args.top_k,
    )

    print(f"Basket: {args.items} | Sale period: {args.sale}")
    for i, r in enumerate(recs, 1):
        print(f"{i}. {r['product_name']} ({r['product_id']}) - {r['evidence']}")


if __name__ == "__main__":
    main()