import pandas as pd
import numpy as np

# =========================
# 1. LOAD DATA
# =========================
trades = pd.read_csv("historical_data.csv")
fg = pd.read_csv("fear_greed_index.csv")

# =========================
# 2. BASIC INSPECTION
# =========================
print("Trades Shape:", trades.shape)
print("FG Shape:", fg.shape)

print("\nMissing values (Trades):\n", trades.isnull().sum())
print("\nMissing values (FG):\n", fg.isnull().sum())

print("\nDuplicate rows (Trades):", trades.duplicated().sum())

# =========================
# 3. CLEAN TRADING DATA
# =========================

# Convert timestamp to datetime
trades["Timestamp IST"] = pd.to_datetime(trades["Timestamp IST"], errors='coerce')

# Create DATE column
trades["date"] = trades["Timestamp IST"].dt.date

# Drop rows where timestamp failed
trades = trades.dropna(subset=["date"])

# Remove duplicates (if any)
trades = trades.drop_duplicates()

# =========================
# 4. CREATE CORE FEATURES
# =========================

# Ensure numeric columns
trades["Closed PnL"] = pd.to_numeric(trades["Closed PnL"], errors='coerce')
trades["Size USD"] = pd.to_numeric(trades["Size USD"], errors='coerce')

# Win / Loss flag
trades["is_win"] = np.where(trades["Closed PnL"] > 0, 1, 0)

# Long / Short flags
trades["is_long"] = np.where(trades["Side"].str.lower() == "buy", 1, 0)
trades["is_short"] = np.where(trades["Side"].str.lower() == "sell", 1, 0)

# =========================
# 5. DAILY AGGREGATION
# =========================

daily_metrics = trades.groupby(["date", "Account"]).agg(
    daily_pnl=("Closed PnL", "sum"),
    trades=("Closed PnL", "count"),
    win_rate=("is_win", "mean"),
    avg_trade_size=("Size USD", "mean"),
    total_long=("is_long", "sum"),
    total_short=("is_short", "sum")
).reset_index()

# Long/Short ratio
daily_metrics["long_short_ratio"] = (
    daily_metrics["total_long"] / daily_metrics["total_short"].replace(0, np.nan)
)

# =========================
# 6. CLEAN FEAR & GREED DATA
# =========================

# Convert date
fg["date"] = pd.to_datetime(fg["date"], errors='coerce').dt.date

# Keep only needed columns
fg = fg[["date", "value", "classification"]]

# Rename for clarity
fg = fg.rename(columns={
    "value": "fear_greed_value",
    "classification": "fear_greed_class"
})

# =========================
# 7. MERGE DATASETS
# =========================

final_df = pd.merge(
    daily_metrics,
    fg,
    on="date",
    how="left"
)

# =========================
# 8. FINAL CLEANUP
# =========================

# Fill missing sentiment if needed
final_df["fear_greed_class"] = final_df["fear_greed_class"].fillna("Unknown")

# =========================
# 9. SAVE OUTPUT
# =========================

final_df.to_csv("final_trader_dataset.csv", index=False)

print("\n✅ DONE: Final dataset saved as 'final_trader_dataset.csv'")
print(final_df.head())


import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")
daily_total = final_df.groupby("date")["daily_pnl"].sum().reset_index()

plt.figure()
plt.plot(daily_total["date"], daily_total["daily_pnl"])
plt.xticks(rotation=45)
plt.title("Daily Total PnL Over Time")
plt.xlabel("Date")
plt.ylabel("PnL")
plt.tight_layout()
plt.show()

plt.figure()
sns.boxplot(x="fear_greed_class", y="daily_pnl", data=final_df)
plt.title("PnL Distribution by Market Sentiment")
plt.xlabel("Market Sentiment")
plt.ylabel("Daily PnL")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure()
sns.histplot(final_df["win_rate"], bins=30, kde=True)
plt.title("Win Rate Distribution")
plt.xlabel("Win Rate")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

plt.figure()
sns.scatterplot(x="trades", y="daily_pnl", data=final_df)
plt.title("Number of Trades vs Daily PnL")
plt.xlabel("Number of Trades")
plt.ylabel("Daily PnL")
plt.tight_layout()
plt.show()

plt.figure()
sns.scatterplot(x="avg_trade_size", y="daily_pnl", data=final_df)
plt.title("Average Trade Size vs PnL")
plt.xlabel("Avg Trade Size")
plt.ylabel("Daily PnL")
plt.tight_layout()
plt.show()

long_short = final_df[["total_long", "total_short"]].sum()

plt.figure()
plt.bar(["Long", "Short"], long_short.values)
plt.title("Total Long vs Short Trades")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

fg_daily = final_df.groupby("date").first().reset_index()

plt.figure()
plt.plot(fg_daily["date"], fg_daily["fear_greed_value"])
plt.xticks(rotation=45)
plt.title("Fear & Greed Index Over Time")
plt.xlabel("Date")
plt.ylabel("Index Value")
plt.tight_layout()
plt.show()

corr = final_df[[
    "daily_pnl",
    "trades",
    "win_rate",
    "avg_trade_size",
    "long_short_ratio",
    "fear_greed_value"
]].corr()

plt.figure()
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

final_df = final_df.replace([np.inf, -np.inf], np.nan)
final_df = final_df.dropna()