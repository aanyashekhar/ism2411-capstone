import pandas as pd
from pathlib import Path

data_path = Path(__file__).resolve().parent / "data" / "capstone_retail.csv"

df = pd.read_csv(data_path)
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

"""
ISM2411 Capstone — Retail Analysis
Author: Aanya Shekhar
Date:  12/6/2026

Business Questions:
  1. what product category brings in the least revenue and how much revenue does it bring in?
  2. which region produces the most revenue and in what quarter did it produce the most revenue?
  3. in each consumer segment, which product category produces the most revenue?

AI Disclosure: Used AI to help debugging
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_retail.csv"   # ← your dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: cannot attribute revenue without an order date
df = df.dropna(subset=["order_date"])

# Parse order_date — coerce bad dates to NaT
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

# Fix unit_price: strip "$" and ",", convert to float
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# Exclude returns (negative unit_price)
# Reason: question focuses on forward sales; returns analyzed separately
df = df[df["unit_price"] >= 0]

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order
df = df[df["quantity_sold"] != 9999]

# Fill missing quantity_sold with median (low %, aggregate impact minimal)
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Remove duplicates
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["yearquarter"] = df["order_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# what product category brings in the least revenue and how much revenue does it bring in?

#sort by revenue, calculate each group total and convert to percentages, finds lowest revenue category and its share of total revenue
categoryrevenue=df.groupby("product_category")["revenue"].sum().sort_values()
categoryshare=(categoryrevenue/categoryrevenue.sum()*100).round(1)
print("\nrevenue by category (lowest first):\n",categoryrevenue.round(2))
print("\nshare of total (%):\n",categoryshare)
print(f"lowest: {categoryrevenue.index[0]} = ${categoryrevenue.iloc[0]:,.2f} ({categoryshare.iloc[0]}% of total)")

#chart code 
plt.figure(figsize=(10,6))
plt.bar(categoryrevenue.index,categoryrevenue.values)
plt.title("Total Revenue by Product Category (Lowest to Highest)")
plt.xlabel("Product Category")
plt.ylabel("Total Revenue ($)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("charts/q1_category_revenue.png",dpi=150,bbox_inches="tight")
plt.close()
# toys brings in the lowest revenue at $49205 (2.4% of total revenue)

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# which region produces the most revenue and in what quarter did it produce the most revenue?

#organizes the revenue by region biggests to smallest, drops unknown region, finds top region
regionrevenue=df.groupby("region")["revenue"].sum().sort_values(ascending=False)
topregion=regionrevenue.drop("Unknown",errors="ignore").idxmax()

#makes pivot table
regionquarter=df.pivot_table(index="yearquarter",columns="region",
                             values="revenue",aggfunc="sum")

#finds the quarter with the highest revenue for the top region
bestquarter=regionquarter[topregion].idxmax()
print(f"\ntop region: {topregion} (${regionrevenue[topregion]:,.2f})")
print(f"its best quarter: {bestquarter} (${regionquarter.loc[bestquarter,topregion]:,.2f})")
print("\nrevenue by quarter and region:\n",regionquarter.round(2))

#chart
regionquarter.plot(kind="bar",figsize=(10,6))
plt.title("Quarterly Revenue by Region")
plt.xlabel("Quarter")
plt.ylabel("Total Revenue ($)")
plt.xticks(rotation=0)
plt.legend(title="Region")
plt.tight_layout()
plt.savefig("charts/q2_region_quarter.png",dpi=150,bbox_inches="tight")
plt.close()

#the top region is south with $620077.10 in revnue. its best quarter was quarter 4 with $189155.90

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# in each consumer segment, which product category produces the most revenue?

#make pivot table, calculate total revenue per segment, find top category and its revenue and share of segment revenue
segmentcategory=df.pivot_table(index="customer_segment",columns="product_category",
                               values="revenue",aggfunc="sum")
segmenttotals=segmentcategory.sum(axis=1)
summary=segmentcategory.idxmax(axis=1).to_frame("topcategory")
summary["topcategoryrevenue"]=segmentcategory.max(axis=1).round(2)
summary["shareofsegmentpct"]=(segmentcategory.max(axis=1)/segmenttotals*100).round(1)
print("\nrevenue by segment and category:\n",segmentcategory.round(2))
print("\ntop category per segment:\n",summary)

#chart
segmentcategorypercent=segmentcategory.div(segmenttotals,axis=0)*100
segmentcategorypercent.plot(kind="bar",figsize=(11,6))
plt.title("Revenue Share by Product Category within Each Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Share of Segment Revenue (%)")
plt.xticks(rotation=0)
plt.legend(title="Product Category",bbox_to_anchor=(1.02,1),loc="upper left")
plt.tight_layout()
plt.savefig("charts/q3_segment_category.png",dpi=150,bbox_inches="tight")
plt.close()

#
# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")