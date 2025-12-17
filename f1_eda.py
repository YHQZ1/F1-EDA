# %% [markdown]
# # Exploratory Data Analysis: Formula 1 World Championship (1950–2024)
#
# ## Objective
# The goal of this exploratory data analysis (EDA) is to understand historical performance patterns in Formula 1 across drivers, teams, and seasons.
# This analysis focuses on participation trends, dominance patterns, consistency versus peak performance, and the role of reliability in competitive success.
#
# The purpose of this EDA is not prediction, but to validate data quality, identify meaningful patterns, and understand what insights the dataset can reliably provide.

# %%
import pandas as pd
import matplotlib.pyplot as plt

# %% [markdown]
# ## Data Loading and Initial Inspection
#
# We begin by loading the core datasets required for performance analysis:
# - `results.csv` (race-level performance data)
# - `races.csv` (season and race context)
# - `drivers.csv` (driver identity)
# - `constructors.csv` (team identity)
#
# Before any analysis, we inspect the structure, size, and data types of each dataset to understand how they relate to one another.

# %%
results = pd.read_csv("data/results.csv")
races = pd.read_csv("data/races.csv")
drivers = pd.read_csv("data/drivers.csv")
constructors = pd.read_csv("data/constructors.csv")

# %%
results.info()
races.info()
drivers.info()
constructors.info()

# %% [markdown]
# ## Data Integration
#
# Race results alone contain performance metrics but lack context such as season, driver names, and team names.
# To create an analysis-ready dataset, we merge the results data with race, driver, and constructor information using their respective IDs.
#
# This step ensures that each row represents one driver’s performance in a single race with full contextual information.

# %%
results_races = results.merge(
    races[["raceId", "year", "name"]], on="raceId", how="left"
)

# %%
results_races_drivers = results_races.merge(
    drivers[["driverId", "forename", "surname"]], on="driverId", how="left"
)

# %%
results_races_drivers_constructors = results_races_drivers.merge(
    constructors[["constructorId", "name"]], on="constructorId", how="left"
)

# %%
results_races_drivers_constructors = results_races_drivers_constructors.rename(
    columns={
        "name_x": "race_name",
        "name_y": "constructor_name",
    }
)

# %%
results_races_drivers_constructors.info()

# %% [markdown]
# After merging, the dataset contains one row per driver per race, along with:
# - season year
# - race name
# - driver identity
# - constructor (team) identity
# - performance metrics
#
# Row counts remain unchanged after merging, confirming that no data was lost during integration.

# %% [markdown]
# ## Data Quality and Sanity Checks
#
# Before exploring performance patterns, we validate the reliability of the dataset by checking for:
# - missing values
# - invalid or unexpected values
# - logical consistency of key metrics such as position, points, and laps
#
# These checks help prevent misleading conclusions during analysis.

# %%
results_races_drivers_constructors.isna().sum()

# %%
results_races_drivers_constructors["position"].value_counts().head(10)
results_races_drivers_constructors["positionText"].value_counts().head(10)

# %%
results_races_drivers_constructors["points"].describe()

# %%
results_races_drivers_constructors["laps"].describe()

# %% [markdown]
# The dataset contains no missing values after merging.
# Sanity checks reveal that:
# - A significant number of entries correspond to race retirements (DNFs)
# - Points distribution is highly skewed, with most drivers scoring zero points in most races
# - Laps completed vary widely across eras, reflecting historical differences in race formats
#
# These findings highlight the importance of contextual and era-aware analysis.

# %% [markdown]
# ## Exploratory Insight 1: Driver Participation Over Time
#
# We first examine how the number of participating drivers per season has evolved over time.
# Understanding participation trends provides important context for interpreting competition intensity and structural changes in Formula 1.

# %%
drivers_per_year = results_races_drivers_constructors.groupby("year")[
    "driverId"
].nunique()

# %%
drivers_per_year.describe()

# %%
plt.figure(figsize=(10, 5))
plt.plot(drivers_per_year.index, drivers_per_year.values)
plt.xlabel("Year")
plt.ylabel("Number of Drivers")
plt.title("Driver Participation per Season in Formula 1")
plt.show()

# %% [markdown]
# ### Insight
#
# Driver participation was highly variable in the early decades of Formula 1, with large numbers of drivers appearing in each season.
# Over time, participation steadily declined and stabilized around 20–24 drivers in modern seasons.
#
# This trend reflects increasing professionalization, higher entry barriers, and strict team-based regulations in modern Formula 1.

# %% [markdown]
# ## Exploratory Insight 2: Team Dominance Over Time
#
# Formula 1 history is often described in terms of dominant eras led by specific teams.
# To evaluate this, we identify the constructor that accumulated the most points in each season and examine how often teams dominated across years.

# %%
team_points_per_year = (
    results_races_drivers_constructors.groupby(["year", "constructor_name"])["points"]
    .sum()
    .reset_index()
)

# %%
dominant_team_per_year = (
    team_points_per_year.sort_values(["year", "points"], ascending=[True, False])
    .groupby("year")
    .first()
    .reset_index()
)

# %%
dominance_counts = dominant_team_per_year["constructor_name"].value_counts()

# %%
dominance_counts.plot(kind="bar", figsize=(10, 5))
plt.xlabel("Constructor")
plt.ylabel("Number of Dominant Seasons")
plt.title("Number of Seasons Dominated by Each Constructor")
plt.show()

# %% [markdown]
# ### Insight
#
# Dominance in Formula 1 is highly concentrated among a small number of constructors, with Ferrari leading historically.
# Rather than rotating annually, dominance occurs in multi-year eras, indicating strong compounding advantages driven by resources, regulation stability, and technical continuity.

# %% [markdown]
# ## Exploratory Insight 3: Driver Dominance vs Team Dominance
#
# To understand whether success in Formula 1 is driven more by individual drivers or by teams, we compare cumulative points scored by drivers and constructors.
#
# While Lewis Hamilton emerges as the highest-scoring driver and Ferrari as the highest-scoring constructor, their peak performances occur in different eras.
# This indicates that driver and team dominance are not always synchronized and reinforces the importance of team context and era-specific advantages.

# %%
driver_total_points = (
    results_races_drivers_constructors.groupby(["forename", "surname"])["points"]
    .sum()
    .sort_values(ascending=False)
)

# %%
team_total_points = (
    results_races_drivers_constructors.groupby("constructor_name")["points"]
    .sum()
    .sort_values(ascending=False)
)

# %%
driver_total_points.head(10)
team_total_points.head(10)

# %% [markdown]
# ## Exploratory Insight 4: Consistency vs Peak Performance
#
# Championship success in Formula 1 requires both sustained performance and the ability to capitalize on peak opportunities.
# We compare average points per race (consistency) with maximum points scored in a single race (peak performance) for each driver.

# %%
driver_avg_points = results_races_drivers_constructors.groupby(["forename", "surname"])[
    "points"
].mean()

# %%
driver_peak_points = results_races_drivers_constructors.groupby(
    ["forename", "surname"]
)["points"].max()

# %%
driver_consistency_vs_peak = pd.concat([driver_avg_points, driver_peak_points], axis=1)
driver_consistency_vs_peak.columns = ["avg_points", "peak_points"]

# %%
plt.figure(figsize=(8, 6))
plt.scatter(
    driver_consistency_vs_peak["avg_points"], driver_consistency_vs_peak["peak_points"]
)
plt.xlabel("Average Points per Race (Consistency)")
plt.ylabel("Maximum Points in a Single Race (Peak Performance)")
plt.title("Driver Consistency vs Peak Performance in Formula 1")
plt.show()

# %% [markdown]
# ### Insight
#
# The scatter plot shows that true championship-caliber drivers occupy the region of high consistency and high peak performance.
# Many drivers achieve occasional high-point finishes, but sustained success is primarily driven by consistent point accumulation rather than isolated peaks.

# %% [markdown]
# ## Exploratory Insight 5: Reliability and Race Retirements
#
# Finishing races is a critical factor in long-term success.
# We analyze retirement rates (DNFs) across constructors to assess the role of reliability in competitive performance.

# %%
results_races_drivers_constructors["dnf"] = (
    results_races_drivers_constructors["positionText"] == "R"
)

# %%
team_dnf_rate = (
    results_races_drivers_constructors.groupby("constructor_name")["dnf"]
    .mean()
    .sort_values()
)

# %%
team_dnf_rate.head()
team_dnf_rate.tail()

# %% [markdown]
# ### Insight
#
# Dominant constructors exhibit significantly lower retirement rates compared to weaker teams.
# This demonstrates that reliability is a key competitive advantage in Formula 1, directly contributing to consistent point accumulation and championship success.

# %% [markdown]
# ## Conclusion
#
# This exploratory data analysis highlights how Formula 1 has evolved into a highly structured, team-driven sport where dominance occurs in multi-year eras.
# Success is strongly influenced by team infrastructure, regulatory context, and reliability, with championship outcomes favoring consistency over isolated peak performances.
#
# The findings emphasize that meaningful performance analysis in Formula 1 must be era-aware and team-contextual, as raw totals alone can be misleading without proper exploratory understanding.
