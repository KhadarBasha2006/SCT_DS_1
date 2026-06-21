"""
SkillCraft Technology - Data Science Internship
Task 01: Bar Chart / Histogram - Distribution of a Categorical Variable
Visualizing Total Population by Country (Top 15, latest available year)
Data Source: World Bank - SP.POP.TOTL indicator
(https://data.worldbank.org/indicator/SP.POP.TOTL)

This script processes the RAW World Bank export files directly:
  - API_SP_POP_TOTL_DS2_en_csv_v2_*.csv   (population data, wide format)
  - Metadata_Country_API_SP_POP_TOTL_DS2_en_csv_v2_*.csv (used to filter out
    regional/income-group aggregates like "World", "Africa Eastern and Southern", etc.,
    keeping only actual countries)
"""

import pandas as pd
import matplotlib.pyplot as plt
import glob

# ---- 1. Load raw World Bank files (auto-detect filenames) ----
pop_file = glob.glob("API_SP_POP_TOTL_DS2_en_csv_v2_*.csv")[0]
meta_file = glob.glob("Metadata_Country_API_SP_POP_TOTL_DS2_en_csv_v2_*.csv")[0]

raw = pd.read_csv(pop_file, skiprows=4)
meta = pd.read_csv(meta_file)

# ---- 2. Keep only real countries (drop aggregates like "World", "Euro area") ----
# Real countries have a non-empty Region in the metadata file; aggregates don't.
real_country_codes = meta.loc[meta["Region"].notna(), "Country Code"]
df = raw[raw["Country Code"].isin(real_country_codes)].copy()

# ---- 3. Find the most recent year that actually has data ----
year_cols = [c for c in df.columns if c.strip().isdigit()]
latest_year = max(
    (y for y in year_cols if df[y].notna().sum() > 0),
    key=int,
)
print(f"Using latest available year with data: {latest_year}")

# ---- 4. Build a clean long-format dataframe for that year ----
clean = df[["Country Name", "Country Code", latest_year]].rename(
    columns={latest_year: "Population"}
)
clean = clean.dropna(subset=["Population"])
clean["Population"] = clean["Population"].astype(float)

# Save the cleaned dataset (this is the "sample dataset" used for the chart)
clean.to_csv("population_data_clean.csv", index=False)

# ---- 5. Basic Data Exploration ----
print("Cleaned dataset shape:", clean.shape)
print("\nFirst 5 rows:\n", clean.head())
print("\nSummary statistics:\n", clean["Population"].describe())

# ---- 6. Prepare Data: Top 15 most populous countries ----
top15 = clean.sort_values("Population", ascending=False).head(15).copy()
top15["Population_Millions"] = top15["Population"] / 1_000_000

# ---- 7. Plot Bar Chart ----
plt.style.use("seaborn-v0_8-darkgrid")
fig, ax = plt.subplots(figsize=(12, 7))

norm = (
    (top15["Population_Millions"] - top15["Population_Millions"].min())
    / (top15["Population_Millions"].max() - top15["Population_Millions"].min())
)
bars = ax.bar(
    top15["Country Name"],
    top15["Population_Millions"],
    color=plt.cm.viridis_r(norm),
    edgecolor="black",
    linewidth=0.6,
)

for bar in bars:
    height = bar.get_height()
    ax.annotate(
        f"{height:,.0f}M",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )

ax.set_title(f"Top 15 Most Populous Countries ({latest_year})", fontsize=16, fontweight="bold", pad=15)
ax.set_xlabel("Country", fontsize=12, fontweight="bold")
ax.set_ylabel("Population (Millions)", fontsize=12, fontweight="bold")
plt.xticks(rotation=45, ha="right")
ax.set_axisbelow(True)
fig.text(0.99, 0.01, "Source: World Bank, SP.POP.TOTL", ha="right", fontsize=8, style="italic")

plt.tight_layout()
plt.savefig("population_bar_chart.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nChart saved as population_bar_chart.png")
