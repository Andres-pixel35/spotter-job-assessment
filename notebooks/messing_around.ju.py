# %% [md]
"""
# Messing around

Me exploring `data/train-test.csv` in a messy way. Nothing here is used by the model;
the clean version is in `train.ju.py`.
"""
# %%
import os
import sys

if os.path.basename(os.getcwd()) == "notebooks":  # paths below are relative to the repo root
    os.chdir("..")
sys.path.insert(0, os.getcwd())  # so transformers.py is found

import geopandas as gpd
import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.base import clone
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

pd.set_option("display.max_rows", 20)
# %% [md]
"""
## Load the data
"""
# %%
df = pd.read_csv(
    "./data/train-test.csv", encoding="utf-8",
    parse_dates=["date"]
)
# %%
df.head(10)
# %% [md]
"""
## Missing values
"""
# %%
df.isna().sum()
# %%
df["weight"].isna().groupby(df["equipment"]).agg(
    missing_rate="mean",
    n="count"
)
# %%
# Rows missing both
len(df[df["weight"].isna() & df["market_index"].isna()])
# %% [md]
"""
## Equipment per day
"""
# %%
# Equipment counts on 5 random days
dates = df["date"].dt.strftime("%m-%d")

sampled_dates = dates.dropna().drop_duplicates().sample(n=5)

summary = (
    df.loc[dates.isin(sampled_dates)]
    .groupby(dates.loc[dates.isin(sampled_dates)].rename("mm_dd"), as_index=False)["equipment"]
    .value_counts()
)

for mm_dd, grp in summary.groupby("mm_dd", sort=False):
    pairs = [f"{r['equipment']}: {r['count']}" for r in grp.to_dict("records")]
    print(f"{mm_dd} - " + ", ".join(pairs))
# %%
# Daily loads by equipment
a = df.groupby(df["date"].dt.strftime("%m-%d"), as_index=False)["equipment"].value_counts()

for i in a["equipment"].unique():
    tmp = a[a["equipment"].eq(i)]

    tmp["count"].hist(label=i)
    plt.legend()
# %% [md]
"""
## Posted rate over time
"""
# %%
a = df.groupby(df["date"], as_index=False)["posted_rate"].agg(
    count="count",
    mean="mean",
    median="median",
    std="std",
    iqr=lambda s: s.quantile(0.75) - s.quantile(0.25),
)
a["date"] = pd.to_datetime(a["date"], format="%m-%d")
# %%
# Mean posted rate per day
plt.figure(figsize=(10,8))

plt.plot(a["date"], a["mean"])
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%m"))

plt.show()
# %% [md]
"""
## Weight

Some weights are negative. Their size looks normal, so I take the absolute value.
"""
# %%
df["weight"].describe()
# %%
df[df["weight"].lt(0)]
# %%
df_f = df.copy()
df_f["weight"] = abs(df["weight"])
df_f["weight"].hist()
# %%
# Missing weights by pickup city
df.groupby("pickup")["weight"].agg(
    missing=lambda s: s.isna().sum(),
    total="count"
).sort_values(by="missing", ascending=False)
# %%
# Weight by equipment, after the fix
for i in df_f["equipment"].unique():
    tmp = df_f[df_f["equipment"].eq(i)]

    tmp["weight"].hist(label=i)
    plt.legend()
# %%
# Weight by equipment, only rows that were already positive
b = df[df["weight"].gt(0)]

for i in b["equipment"].unique():
    tmp = b[b["equipment"].eq(i)]

    tmp["weight"].hist(label=i)
    plt.legend()
# %%
df_f.head(10)
# %% [md]
"""
## Coordinates and distance

The coordinates are valid numbers, but `distance` never matches the straight-line
distance between them.
"""
# %%
cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]

bad = (df_f[[cols[0], cols[2]]].abs() > 90).any(axis=1) | (df_f[[cols[1], cols[3]]].abs() > 180).any(axis=1)

assert len(df_f[bad]) == 0, "Latitude or longitud have incorrect values"
# %%
def haversine(lat1, lon1, lat2, lon2, radius=3958.8):
    """Straight-line distance in miles between two points."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2)**2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2)**2)
    return 2 * radius * np.arcsin(np.sqrt(a))
# %%
cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]

distance = haversine(*(df[c] for c in cols)).round(10)

matches = np.isclose(distance, df_f["distance"], rtol=0, atol=1)

if not matches.all():
    print(f"Error: {(~matches).sum()} rows don't match the "
        "registered distance with the haversine one")
# %% [md]
"""
## Do the coordinates match the city names?

Compared with the US Census places file. Almost none do. Slow cell: it loops over every row twice.
"""
# %%
def check_cities(df, places, lat="pickup_lat", lon="pickup_lon", city="pickup", max_miles=5):
    """Add the miles from each point to the nearest US place with the same city name."""
    places = places.to_crs(5070)
    names = places["NAME"].str.casefold()
    points = gpd.GeoSeries(gpd.points_from_xy(df[lon], df[lat]),
                           index=df.index, crs=4269).to_crs(5070)

    miles, states, counts = [], [], []
    for i, row in df.iterrows():
        cand = places[names == str(row[city]).strip().casefold()]
        counts.append(len(cand))
        if cand.empty or pd.isna(row[lat]) or pd.isna(row[lon]):
            miles.append(float("nan"))
            states.append(None)
        else:
            d = cand.distance(points[i])
            miles.append(d.min() / 1609.344)
            states.append(cand.loc[d.idxmin(), "STUSPS"])

    out = df.copy()
    out["miles_from_city"] = miles
    out["nearest_state"] = states
    out["places_with_name"] = counts
    out["status"] = "mismatch"
    out.loc[out["miles_from_city"] <= max_miles, "status"] = "match"
    out.loc[out["miles_from_city"].isna(), "status"] = "not checked"
    return out
# %%
places = gpd.read_file("./data/cb_2025_us_place_500k.zip")
pickup = check_cities(df_f, places)
delivery = check_cities(df_f, places, lat="delivery_lat", lon="delivery_lon", city="delivery")
# %%
print("pickup that  match:", len(pickup[pickup["status"] == "match"]))
print("delivery that  match:", len(delivery[delivery["status"] == "match"]))
both_match = (pickup["status"] == "match") & (delivery["status"] == "match")
print("both match", len(df_f[both_match]))
# %% [md]
"""
## Market index

The missing values are spread evenly across months and equipment. The index changes
by weekday and by month.
"""
# %%
missing = df_f["market_index"].isna()
print(missing.mean())                                        # share of rows
print(missing.groupby(pd.to_datetime(df_f["date"]).dt.to_period("M")).mean())  # by month
print(missing.groupby(df_f["equipment"]).mean())               # by equipment
display(df_f.groupby(missing)["posted_rate"].describe())
# %%
df_f["market_index"].isna().groupby(df_f["equipment"]).agg(
    share="mean",
    n="count"
)
# %%
# Median by weekday (0 = Monday)
a = df_f.groupby(df_f["date"].dt.to_period("D"))["market_index"].median()
b = a.groupby(a.index.day).median()
a.groupby(a.index.day_of_week).median()
# %%
# Median by month
df_f.groupby(df_f["date"].dt.to_period("M"))["market_index"].median()
# %%
# Median by day of the month
b
# %% [md]
"""
## Cities left after dropping the id and coordinates
"""
# %%
df_f = df_f.drop(
    columns=[
        "load_id", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    ]
)
# %%
df_f["delivery"].unique()
# %%
df_f["pickup"].unique()
# %% [md]
"""
### Cities without a state, and cities in the sea

The places file has no coastline, so this shows how far each city is from the nearest
US place. Compare the farthest ones with a map to see which are in the sea.
"""
# %%
cities = pd.concat([
    df[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    df[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
]).drop_duplicates(ignore_index=True)

states_per_name = places.groupby(places["NAME"].str.casefold())["STUSPS"].nunique()
cities["states_with_name"] = cities["city"].str.casefold().map(states_per_name)
print("Names in more than one state:", cities["states_with_name"].gt(1).sum(), "of", len(cities))
# %%
points = gpd.GeoSeries(gpd.points_from_xy(cities["lon"], cities["lat"]), crs=4269).to_crs(5070)
us_places = places.to_crs(5070)
cities["miles_to_nearest_place"] = [us_places.distance(point).min() / 1609.344 for point in points]
cities.sort_values("miles_to_nearest_place", ascending=False).head(15)
# %% [md]
"""
### Extreme prices

Expected price from a robust linear model, which the extreme loads barely affect.
"""
# %%
features = pd.get_dummies(df["equipment"], dtype=float)
features["log_distance"] = np.log(df["distance"])
features["log_distance_2"] = features["log_distance"] ** 2
features["weight"] = df["weight"].abs().fillna(df["weight"].abs().median())
features["market_index"] = df["market_index"].fillna(df["market_index"].median())
features["quote_signal"] = df["quote_signal"]
features = (features - features.mean()) / features.std()

log_rate = np.log(df["posted_rate"])
expected = HuberRegressor(max_iter=1000).fit(features, log_rate).predict(features)
ratio = np.exp(log_rate - expected)  # posted rate / expected rate

print(pd.cut(ratio, [0, 0.5, 0.8, 1.2, 2, 6]).value_counts(sort=False))
# %% [md]
"""
### Does removing the extreme prices help?

Same settings as the final model, trained on January to August and scored on every
September and October load.
"""
# %%
extreme = ratio.lt(0.5) | ratio.gt(2)
is_train = df["date"] < "2025-09-01"

X = df.drop(columns=["posted_rate"])
X["weight"] = X["weight"].abs()
X["day"] = X["date"].dt.day.astype(str)
X["equipment"] = X["equipment"].str.casefold().str.strip()

tuned = joblib.load("./model/model.joblib")
X = X[tuned.feature_names_in_]

for name, rows in {"All loads": is_train, "Without extreme loads": is_train & ~extreme}.items():
    pred = clone(tuned).fit(X[rows], df.loc[rows, "posted_rate"]).predict(X[~is_train])
    real = df.loc[~is_train, "posted_rate"]
    print(f"{name}: trained on {rows.sum()}, MAE {mean_absolute_error(real, pred):.0f}, "
          f"RMSE {np.sqrt(mean_squared_error(real, pred)):.0f}")
