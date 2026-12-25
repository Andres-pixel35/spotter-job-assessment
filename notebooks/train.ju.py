# %%
import os
import sys

if os.path.basename(os.getcwd()) == "notebooks":  # paths below are relative to the repo root
    os.chdir("..")
sys.path.insert(0, os.getcwd())  # so transformers.py is found

import pandas as pd
import matplotlib.pyplot as plt
# %%
df = pd.read_csv(
    "./data/train-test.csv", encoding="utf-8",
    parse_dates=["date"]
)
# %%
df = df.drop(
    columns=[
        "load_id", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "pickup", "delivery",
    ]
)

df["weight"] = abs(df["weight"])
# %% [md]
"""
## Basic preprocessing
"""
# %%
days = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday"
}

df["day"] = df["date"].dt.day.astype(str)

str_cols = df.select_dtypes(include="str").columns

for column in str_cols:
    df[column] = df[column].str.casefold().str.strip()
# %%
dates = df["date"].sort_values().unique()
cutoff = dates[int(len(dates) * 0.8)]

train_df = df[df["date"] < cutoff]
test_df = df[df["date"] >= cutoff]

print("Share of test data", round(len(test_df) / len(df), 3))
# %%
label = train_df.columns.str.contains("posted_rate")

X_train = train_df.loc[:, ~label].drop(columns=["date"])
y_train = train_df.loc[:, label]

X_test = test_df.loc[:, ~label].drop(columns=["date"])
y_test = test_df.loc[:, label]

y_test = y_test.squeeze()
y_train = y_train.squeeze()
# %%
X_train.hist()
# %%
num_cols = train_df.select_dtypes(include="number").columns
num_cols = num_cols[~num_cols.str.contains(r"posted_rate|distance", regex=True)]
# %% [md]
"""
## Base to Beat
"""
# %%
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
import numpy as np

dummy = DummyRegressor(strategy="median")

dummy.fit(X_train,y_train)

dummy_pred = dummy.predict(X_test)
print("Baseline MAE:", mean_absolute_error(y_test, dummy_pred))
print("Baseline RMSE:", np.sqrt(mean_squared_error(y_test, dummy_pred)))
# %%
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from transformers import MedianImputer
# %% [md]
"""
## Preprocessing 2
"""
# %%
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

log_scale = make_pipeline(FunctionTransformer(np.log1p), StandardScaler())

target_transform = make_pipeline(
    FunctionTransformer(np.log1p, inverse_func=np.expm1),
    StandardScaler(),
)

median_imputer = Pipeline(
    [
        ("weight", MedianImputer(column="weight", kind_column="equipment")),
        ("market_index", MedianImputer(column="market_index", kind_column="day")),
        ("quote_signal", MedianImputer(column="quote_signal", kind_column="day"))
    ]
)

linear_encoder = ColumnTransformer(
    [
        ("log_scale", log_scale, ["distance"]),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        str_cols),
        ("scaler", StandardScaler(), num_cols),
    ],
    remainder="passthrough",
    verbose_feature_names_out=False
).set_output(transform="pandas")

tree_encoder = ColumnTransformer(
    [
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         str_cols),
    ],
    remainder="passthrough",
    verbose_feature_names_out=False
).set_output(transform="pandas")
# %% [md]
"""
## Pipelines
"""
# %%
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor

linear_prep = Pipeline(
    [
        ("impute", median_imputer),
        ("encoder", linear_encoder)
    ]
)

linear_pipe = Pipeline(
    [
        ("prep", linear_prep),
        ("model", LinearRegression())
    ]
)

tree_prep = Pipeline(
    [
        ("impute", median_imputer),
        ("encoder", tree_encoder)
    ]
)

tree_pipe = Pipeline(
    [
        ("prep", tree_prep),
        ("model", HistGradientBoostingRegressor(
            random_state=17, categorical_features=list(range(len(str_cols))), early_stopping=False)
         )
    ]
)
# %%
linear_model = TransformedTargetRegressor(regressor=linear_pipe, transformer=target_transform)
linear_model.fit(X_train, y_train)
pred = linear_model.predict(X_test)
print("Linear Model MAE:", mean_absolute_error(y_test, pred))
print("Linear Model RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
# %%
assert (pred < 0).sum() == 0, "Linear Model is predicting negative values"
# %%
comparison = pd.DataFrame({
    "real": y_test, "pred": pred, "difference": y_test - pred
})
comparison["difference"].describe()
# %%
a = pd.merge(test_df, comparison, how="left", right_index=True, left_index=True)

q25, q75 = a["difference"].quantile([0.25, 0.75])

bottom = a[a["difference"] <= q25]
top = a[a["difference"] >= q75]
# %%
top[top["difference"].gt(10000)]
# %%
tree_pipe.fit(X_train, y_train)
# %%
pred = tree_pipe.predict(X_test)
print("Tree Model MAE:", mean_absolute_error(y_test, pred))
print("Tree Model RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
# %% [md]
"""
## Grid Search
"""
# %%
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

dates = train_df["date"].to_numpy()
unique = np.unique(dates)
cv = [(np.flatnonzero(np.isin(dates, unique[tr])),
       np.flatnonzero(np.isin(dates, unique[va])))
      for tr, va in TimeSeriesSplit(n_splits=5).split(unique)]

p = "model__"
param_grid = {
    p + "learning_rate": [0.01, 0.03, 0.05],
    p + "max_iter": [300, 400, 500, 600],
    p + "max_leaf_nodes": [2, 4, 8],
    p + "min_samples_leaf": [150, 200, 300, 400],
    p + "l2_regularization": [0.5, 0.7, 1],
}

search = GridSearchCV(tree_pipe, param_grid, cv=cv, n_jobs=-1,
                      scoring="neg_root_mean_squared_error", return_train_score=True)
search.fit(X_train, y_train)
# %%
print(search.best_params_)
print("CV RMSE:", -search.best_score_)
# %% [md]
"""
## Final scores
"""
# %%
tree_pipe.set_params(**search.best_params_)
tree_pipe.fit(X_train, y_train)
# %%
best_pred = tree_pipe.predict(X_test)
print("Tree Model MAE:", mean_absolute_error(y_test, best_pred))
print("Tree Model RMSE:", np.sqrt(mean_squared_error(y_test, best_pred)))
# %%
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score

scores = cross_val_score(tree_pipe, X_train, y_train, cv=cv, scoring="r2")
print(
    "Cross Validation R2:", scores.round(3), "Mean:", scores.mean().round(5), "std:", scores.std().round(5)
)

print("Test R2", r2_score(y_test, tree_pipe.predict(X_test)))
# %% [md]
"""
## Saving the model
"""
# %%
import joblib

# The scores above come from the train/test split; the saved model learns from all the labeled data
tree_pipe.fit(df.loc[:, ~label].drop(columns=["date"]), df["posted_rate"])
joblib.dump(tree_pipe, "./model/model.joblib")
