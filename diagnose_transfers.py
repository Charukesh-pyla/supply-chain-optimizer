
from pathlib import Path
import pandas as pd

root = Path("/content/supply-chain-optimizer/artifacts/simulation")

transfers = pd.read_csv(root / "rebalanced_transfers.csv")
shortages = pd.read_csv(root / "rebalanced_shortages.csv")
baseline_shortages = pd.read_csv(root / "baseline_shortages.csv")

print("=" * 65)
print("TRANSFER DIAGNOSTICS")
print("=" * 65)

if transfers.empty:
    print("No transfers were performed.")
else:
    print("\n1. TRANSFER SUMMARY BY ROUTE")

    route_summary = (
        transfers.groupby(
            ["from_warehouse", "to_warehouse"]
        )
        .agg(
            transfer_count=("quantity", "count"),
            total_quantity=("quantity", "sum"),
            total_cost=("transfer_cost", "sum")
        )
        .reset_index()
    )

    print(route_summary.to_string(index=False))

    print("\n2. TRANSFERS BY PRODUCT")

    product_summary = (
        transfers.groupby("product_id")
        .agg(
            transfer_count=("quantity", "count"),
            total_quantity=("quantity", "sum"),
            total_cost=("transfer_cost", "sum")
        )
        .reset_index()
    )

    print(product_summary.to_string(index=False))

    print("\n3. FIRST 15 TRANSFERS")

    print(transfers.head(15).to_string(index=False))

print("\n" + "=" * 65)
print("SHORTAGE COMPARISON")
print("=" * 65)

def summarize_shortages(df, label):
    if df.empty:
        print(f"{label}: No shortages")
        return

    print(
        f"{label}: {len(df)} shortage records, "
        f"{df['unmet_demand'].sum():.4f} unmet units"
    )

summarize_shortages(baseline_shortages, "Baseline")
summarize_shortages(shortages, "Rebalanced")

print("\n4. DAILY SHORTAGE COMPARISON")

baseline_daily = pd.read_csv(
    root / "baseline_daily_metrics.csv"
)

rebalanced_daily = pd.read_csv(
    root / "rebalanced_daily_metrics.csv"
)

comparison = baseline_daily[
    ["date", "shortage"]
].merge(
    rebalanced_daily[["date", "shortage"]],
    on="date",
    suffixes=("_baseline", "_rebalanced")
)

comparison["shortage_difference"] = (
    comparison["shortage_rebalanced"]
    - comparison["shortage_baseline"]
)

print(
    comparison[
        comparison["shortage_difference"].abs() > 1e-8
    ].to_string(index=False)
)
