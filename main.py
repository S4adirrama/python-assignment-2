"""
Market Basket Analysis on Groceries
Declaration of Original Work:
I declare that this assignment is my own work and that I have not copied in part or whole or
otherwise plagiarised the work of other students and/or persons.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

RANDOM_SEED = 42
MIN_COUNT = 20
TOP_K = 10
MIN_PRICE = 0.50
MAX_PRICE = 15.00


def load_raw_transactions(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            value = line.strip()
            if value:
                rows.append(value)
    df = pd.DataFrame({"Items": rows})
    return df


def parse_transactions(df_raw):
    baskets = []
    all_items = []
    for _, row in df_raw.iterrows():
        parts = str(row["Items"]).split(",")
        cleaned = []
        for part in parts:
            item = part.strip()
            if item:
                cleaned.append(item)
                all_items.append(item)
        baskets.append(cleaned)
    df_trans = pd.DataFrame(
        {
            "TransactionID": range(1, len(baskets) + 1),
            "Items": baskets,
        }
    )
    df_trans["BasketSize"] = df_trans["Items"].apply(len)
    return df_trans, all_items


def describe_data(df_raw, df_trans, all_items):
    print("=== DATA DICTIONARY ===")
    print("Rows:", len(df_raw))
    print("Columns:", list(df_raw.columns))
    print("Types:", df_raw.dtypes.to_dict())
    print("Meaning: single column with comma-separated items per row")
    if len(df_raw) > 0:
        print("Sample transaction:", df_raw.iloc[0]["Items"])

    print("\n=== EDA ===")
    print("Number of transactions:", len(df_trans))
    print("Number of unique products:", len(set(all_items)))

    sizes = sorted(df_trans["BasketSize"].tolist())
    if sizes:
        print("Basket size min:", sizes[0])
        print("Basket size median:", sizes[len(sizes) // 2])
        pct_index = min(len(sizes) - 1, int(len(sizes) * 0.95))
        print("Basket size 95th percentile:", sizes[pct_index])

    counts = Counter(all_items)
    print("\nTop 20 products:")
    for idx, (item, count) in enumerate(counts.most_common(20), 1):
        print(str(idx).rjust(2) + ". " + item.ljust(30) + " : " + str(count))

    return counts


def standardize_items(items):
    cleaned = []
    for item in items:
        lowered = str(item).lower().strip()
        normalized = lowered.replace(" ", "_")
        if normalized and normalized != "nan":
            cleaned.append(normalized)
    return cleaned


def clean_transactions(df_trans):
    df = df_trans.copy()
    df["Items"] = df["Items"].apply(standardize_items)
    df["BasketSize"] = df["Items"].apply(len)
    before = len(df)
    df = df[df["BasketSize"] > 1].reset_index(drop=True)
    df["TransactionID"] = range(1, len(df) + 1)
    print("Transactions before cleaning:", before)
    print("Transactions after cleaning:", len(df))
    print("Removed:", before - len(df))
    return df


def save_clean_transactions(df_clean):
    try:
        df_clean[["TransactionID", "Items", "BasketSize"]].to_parquet(
            "transactions_clean.parquet", index=False
        )
        print("Saved transactions_clean.parquet")
    except Exception:
        fallback = df_clean[["TransactionID", "Items", "BasketSize"]].copy()
        fallback["Items"] = fallback["Items"].apply(lambda x: ",".join(x))
        fallback.to_csv("transactions_clean.csv", index=False)
        print("Saved transactions_clean.csv")


def assign_prices(df_clean):
    rng = np.random.default_rng(RANDOM_SEED)
    products = sorted({item for basket in df_clean["Items"] for item in basket})
    prices = rng.uniform(MIN_PRICE, MAX_PRICE, size=len(products))
    price_map = dict(zip(products, prices))
    pd.DataFrame({"product": products, "price": prices}).to_csv(
        "product_prices.csv", index=False
    )
    print("Saved product_prices.csv")
    return price_map


def add_basket_totals(df_clean, price_map):
    def basket_total(items):
        total = 0.0
        for item in items:
            total += price_map.get(item, 0.0)
        return total

    df_enriched = df_clean.copy()
    df_enriched["BasketTotal"] = df_enriched["Items"].apply(basket_total)
    export = df_enriched[["TransactionID", "Items", "BasketSize", "BasketTotal"]].copy()
    export["Items"] = export["Items"].apply(lambda x: ",".join(x))
    export.to_csv("transactions_priced.csv", index=False)
    print("Saved transactions_priced.csv")
    return df_enriched


def describe_totals(df_enriched):
    totals = sorted(df_enriched["BasketTotal"].tolist())
    if not totals:
        print("No basket totals to report.")
        return
    mean_total = sum(totals) / len(totals)
    median_total = totals[len(totals) // 2]
    print("\nBasket total stats:")
    print("  Mean:", round(mean_total, 2))
    print("  Median:", round(median_total, 2))
    print("  Min:", round(totals[0], 2))
    print("  Max:", round(totals[-1], 2))


def count_itemsets(df_clean, size):
    counts = Counter()
    for items in df_clean["Items"]:
        sorted_items = sorted(items)
        if len(sorted_items) < size:
            continue
        if size == 2:
            for i in range(len(sorted_items)):
                for j in range(i + 1, len(sorted_items)):
                    counts[(sorted_items[i], sorted_items[j])] += 1
        elif size == 3:
            for i in range(len(sorted_items)):
                for j in range(i + 1, len(sorted_items)):
                    for k in range(j + 1, len(sorted_items)):
                        counts[
                            (
                                sorted_items[i],
                                sorted_items[j],
                                sorted_items[k],
                            )
                        ] += 1
    return counts


def filter_top_itemsets(counter, min_count, limit):
    filtered = [(items, count) for items, count in counter.items() if count >= min_count]
    filtered.sort(key=lambda x: (-x[1], x[0]))
    return filtered[:limit]


def show_itemsets(label, itemsets, total_transactions):
    print("\nTop " + label + ":")
    for idx, (items, count) in enumerate(itemsets, 1):
        support_fraction = count / total_transactions
        print(
            str(idx).rjust(2)
            + ". "
            + " + ".join(items)
            + " | count="
            + str(count)
            + " fraction="
            + str(round(support_fraction, 4))
        )


def plot_top_items(item_counts):
    top_items = item_counts.most_common(15)
    if not top_items:
        return
    labels = [item for item, _ in top_items]
    counts = [count for _, count in top_items]
    plt.figure(figsize=(12, 6))
    plt.barh(range(len(labels)), counts)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Frequency")
    plt.title("Top 15 Items")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("top_15_items.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved top_15_items.png")


def plot_top_pairs(top_pairs, total_transactions):
    if not top_pairs:
        return
    labels = [" + ".join(items) for items, _ in top_pairs]
    supports = [count / total_transactions for _, count in top_pairs]
    plt.figure(figsize=(12, 6))
    plt.barh(range(len(labels)), supports)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Support Fraction")
    plt.title("Top Pairs")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("top_k_pairs.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved top_k_pairs.png")


def plot_heatmap(df_clean, item_counts):
    top_items = [item for item, _ in item_counts.most_common(25)]
    if not top_items:
        return
    index_map = {item: idx for idx, item in enumerate(top_items)}
    matrix = np.zeros((len(top_items), len(top_items)))
    for items in df_clean["Items"]:
        included = [item for item in items if item in index_map]
        for i in range(len(included)):
            for j in range(len(included)):
                if i == j:
                    continue
                row = index_map[included[i]]
                col = index_map[included[j]]
                matrix[row, col] += 1
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        matrix,
        xticklabels=top_items,
        yticklabels=top_items,
        cmap="YlOrRd",
        cbar_kws={"label": "Co-occurrence Count"},
    )
    plt.title("Co-Occurrence Heatmap (Top 25 Items)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("cooccurrence_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved cooccurrence_heatmap.png")


def plot_distributions(df_enriched):
    if df_enriched.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df_enriched["BasketSize"], bins=30, edgecolor="black", alpha=0.7)
    axes[0].set_xlabel("Basket Size")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Basket Size Distribution")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(
        df_enriched["BasketTotal"], bins=30, edgecolor="black", alpha=0.7, color="orange"
    )
    axes[1].set_xlabel("Basket Total ($)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Basket Total Distribution")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("basket_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved basket_distributions.png")


def main():
    np.random.seed(RANDOM_SEED)
    sns.set_style("whitegrid")
    print("=" * 60)
    print("Market Basket Analysis on Groceries")
    print("=" * 60)

    raw = load_raw_transactions("groceries.csv")
    transactions, all_items = parse_transactions(raw)
    item_counts = describe_data(raw, transactions, all_items)

    print("\n" + "=" * 60)
    print("Cleaning transactions...")
    clean = clean_transactions(transactions)
    save_clean_transactions(clean)
    print(clean.head())

    print("\n" + "=" * 60)
    print("Assigning prices and computing totals...")
    price_map = assign_prices(clean)
    enriched = add_basket_totals(clean, price_map)
    describe_totals(enriched)

    print("\n" + "=" * 60)
    print("Counting itemsets...")
    pair_counts = count_itemsets(clean, 2)
    triple_counts = count_itemsets(clean, 3)
    top_pairs = filter_top_itemsets(pair_counts, MIN_COUNT, TOP_K)
    top_triples = filter_top_itemsets(triple_counts, MIN_COUNT, TOP_K)
    show_itemsets("pairs", top_pairs, len(clean))
    show_itemsets("triples", top_triples, len(clean))

    print("\n" + "=" * 60)
    print("Creating plots")
    plot_top_items(item_counts)
    plot_top_pairs(top_pairs, len(clean))
    plot_heatmap(clean, item_counts)
    plot_distributions(enriched)

    print("\nAnalysis complete. Outputs:")
    print(" - transactions_clean.parquet (or CSV fallback)")
    print(" - product_prices.csv")
    print(" - transactions_priced.csv")
    print(" - top_15_items.png")
    print(" - top_k_pairs.png")
    print(" - cooccurrence_heatmap.png")
    print(" - basket_distributions.png")


if __name__ == "__main__":
    main()
