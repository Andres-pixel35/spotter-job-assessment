# %%
import os
import sys

if os.path.basename(os.getcwd()) == "notebooks":  # paths below are relative to the repo root
    os.chdir("..")
sys.path.insert(0, os.getcwd())  # so transformers.py is found

import pandas as pd
import matplotlib.pyplot as plt
# %% [md]
"""
## Validation
"""
# %%
val = pd.read_csv("./data/validation.csv", encoding="utf-8", parse_dates=["date"])
out = pd.read_csv("./data/validation-predictions-template.csv", encoding="utf-8")
# %%
val = val.drop(
    columns=[
        "load_id", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "pickup", "delivery",
    ]
)

val["weight"] = abs(val["weight"])
# %%
val["day"] = val["date"].dt.day.astype(str).drop(columns=["date"])

str_cols = val.select_dtypes(include="str").columns

for column in str_cols:
    val[column] = val[column].str.casefold().str.strip()
# %%
import joblib

model = joblib.load("./model/model.joblib")

out["predicted_rate"] = model.predict(val)
# %%
assert out["predicted_rate"].notna().all()
out.to_csv("./data/validation_predictions.csv", index=False, encoding="utf-8")
# %% [md]
"""
## Decemebr
"""
# %%
dec = pd.read_csv("./data/december_chart_inputs.csv", encoding="utf-8", parse_dates=["date"])
# %%
import numpy as np

tmp = dec.copy()
dec[["market_index", "quote_signal"]] = np.nan
# %%
dec = dec.drop(
    columns=[
        "pickup", "delivery", "predicted_rate"
    ]
)
# %%
dec["day"] = dec["date"].dt.day.astype(str).drop(columns=["date"])

str_cols = dec.select_dtypes(include="str").columns

for column in str_cols:
    dec[column] = dec[column].str.casefold().str.strip()
# %%
tmp["predicted_rate"] = model.predict(dec)
# %%
assert tmp["predicted_rate"].notna().all()
tmp
# %%
tmp.to_csv("./data/december_chart_inputs.csv", index=False, encoding="utf-8") 
