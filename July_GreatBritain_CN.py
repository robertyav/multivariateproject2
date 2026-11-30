#!/usr/bin/env python
# coding: utf-8

# In[1]:


from pathlib import Path
import xarray as xr

data_dir = Path(r"C:\Users\chris\Documents\MAT 257\Project 2\Data")
nc_files = sorted(data_dir.glob("*.nc"))

# Longitude: 12°W to 4°E
# Latitude: 49°N to 61°N

def select_britain(ds):
    # Handle either ascending or descending latitude
    if ds.lat[0] < ds.lat[-1]:
        lat_slice = slice(49, 61)
    else:
        lat_slice = slice(61, 49)

    return ds.sel(
        lat=lat_slice,
        lon=slice(-12, 4)
    )

ds_gb = xr.open_mfdataset(
    nc_files,
    combine="by_coords",
    preprocess=select_britain,
    parallel=True,
    chunks={"time": 100}
)

print(ds_gb)


# In[2]:


month_data = ds_gb[
    [
        "sea_surface_temperature",
        "wind_speed",
        "water_vapor"
    ]
].sel(
    time=slice("2022-07-01", "2022-07-31T23:59:59")
)

variables = [
    "sea_surface_temperature",
    "wind_speed",
    "water_vapor"
]

points_month = (
    month_data[variables]
    .to_dataframe()
    .reset_index()
    .rename(
        columns={
            "sea_surface_temperature": "temperature"
        }
    )
)


# In[3]:


coarse_data = (
    month_data
    .coarsen(
        lat=2,
        lon=2,
        boundary="trim"
    )
    .mean()
)

points_coarse = (
    coarse_data
    .to_dataframe()
    .reset_index()
    .rename(
        columns={
            "sea_surface_temperature": "temperature"
        }
    )
    .dropna(
        subset=[
            "temperature",
            "wind_speed",
            "water_vapor"
        ]
    )
)

print("Original observations:", len(points_month))
print("Coarsened observations:", len(points_coarse))


# In[4]:


points_month


# In[5]:


points_coarse


# In[6]:


model_variables = [
    "temperature",
    "wind_speed",
    "water_vapor"
]

n_time_records = month_data.sizes["time"]

coverage = (
    points_coarse
    .groupby(["lat", "lon"])[model_variables]
    .count()
    / n_time_records
)

coverage["minimum_coverage"] = coverage.min(axis=1)

coverage.head()


# In[7]:


min_coverage = 0.10

eligible_coords = coverage[
    coverage["minimum_coverage"] >= min_coverage
].reset_index()

print("Eligible coordinates:", len(eligible_coords))


# In[8]:


len(points_coarse[["lat", "lon"]].drop_duplicates())


# In[9]:


coverage["minimum_coverage"].hist(bins=20)


# In[10]:


import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

all_coords = points_coarse[
    ["lat", "lon"]
].drop_duplicates()

coverage_plot = (
    coverage["minimum_coverage"]
    .reset_index()
    .rename(columns={
        "minimum_coverage": "coverage"
    })
)

plot_coords = all_coords.merge(
    coverage_plot,
    on=["lat", "lon"],
    how="left"
)

min_coverage = 0.10

plot_coords["eligible"] = (
    plot_coords["coverage"] >= min_coverage
)

fig, ax = plt.subplots(
    figsize=(10, 8),
    subplot_kw={
        "projection": ccrs.PlateCarree()
    }
)

# Plot non-eligible points first
not_eligible = plot_coords[
    ~plot_coords["eligible"]
]

ax.scatter(
    not_eligible["lon"],
    not_eligible["lat"],
    color="red",
    s=8,
    alpha=0.5,
    transform=ccrs.PlateCarree(),
    label="Not eligible"
)

# Plot eligible points on top
eligible = plot_coords[
    plot_coords["eligible"]
]

ax.scatter(
    eligible["lon"],
    eligible["lat"],
    color="blue",
    s=12,
    alpha=0.8,
    transform=ccrs.PlateCarree(),
    label="Eligible"
)

ax.coastlines()
ax.add_feature(cfeature.BORDERS, linestyle=":")
ax.set_extent(
    [-12, 4, 49, 61],
    crs=ccrs.PlateCarree()
)

ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title(
    "Eligible and Ineligible Spatial Coordinates\n"
    f"Minimum monthly coverage threshold = {min_coverage:.0%}"
)

ax.legend()
plt.tight_layout()
plt.show()


# In[11]:


eligible_coords


# In[12]:


cleaned = points_coarse.merge(eligible_coords[["lat", "lon", "minimum_coverage"]], how="inner", on=["lat", "lon"])
cleaned


# In[13]:


from pyproj import Transformer

transformer = Transformer.from_crs(
    "EPSG:4326",   # longitude/latitude
    "EPSG:3034",   # European Lambert Conformal Conic
    always_xy=True
)

cleaned["x"], cleaned["y"] = transformer.transform(
    cleaned["lon"].to_numpy(),
    cleaned["lat"].to_numpy()
)

cleaned["x_km"] = cleaned["x"] / 1000
cleaned["y_km"] = cleaned["y"] / 1000

# Get the day within the month
cleaned["time_days"] = (
    cleaned["time"] - cleaned["time"].min()
).dt.total_seconds() / (24 * 60 * 60)

cleaned


# In[14]:


import pandas as pd
cleaned = cleaned.reset_index(drop=True).copy()

unique_coords = cleaned[["lat", "lon"]].drop_duplicates()

n_test_coords = max(
    1,
    int(round(0.20 * len(unique_coords)))
)

test_coords = unique_coords.sample(
    n=n_test_coords,
    random_state=1
)

test_keys = pd.MultiIndex.from_frame(test_coords)
df_keys = pd.MultiIndex.from_frame(cleaned[["lat", "lon"]])

cleaned["set"] = np.where(
    df_keys.isin(test_keys),
    "test",
    "train"
)

train = cleaned[cleaned["set"] == "train"].copy()
test = cleaned[cleaned["set"] == "test"].copy()


# In[15]:


train_keys = set(zip(train["lat"], train["lon"]))
test_keys = set(zip(test["lat"], test["lon"]))

print("Train rows:", len(train))
print("Test rows:", len(test))
print("Train coordinates:", len(train_keys))
print("Test coordinates:", len(test_keys))
print("Overlap:", len(train_keys & test_keys))


# Run this code if you need to reduce the number of days per coordinate

# In[20]:


train_small = (
    train
    .groupby(["lat", "lon"], group_keys=False)
    .apply(
        lambda group: group.sample(
            n=min(len(group), 10),
            random_state=1
        )
    )
    .reset_index(drop=True)
)

train_small


# In[21]:


features = [
    "x_km",
    "y_km",
    "time_days",
    "water_vapor",
    "wind_speed"
]

model_columns = features + ["temperature"]

train_model = (
    train
    .replace([np.inf, -np.inf], np.nan)
    .dropna(subset=model_columns)
    .copy()
)

test_model = (
    test
    .replace([np.inf, -np.inf], np.nan)
    .dropna(subset=model_columns)
    .copy()
)

X_train = train_model[features]
y_train = train_model["temperature"]

X_test = test_model[features]
y_test = test_model["temperature"]

print(X_train.isna().sum())
print(y_train.isna().sum())

print("Training observations:", len(train_model))
print("Testing observations:", len(test_model))


# In[22]:


X_train


# In[23]:


plt.figure(figsize=(9, 6))

plt.scatter(
    X_train["x_km"], X_train["y_km"],
    s=8, label="Training points"
)

plt.scatter(
    X_test["x_km"], X_test["y_km"],
    s=20, color="red", label="Testing points"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Random Spatial Train/Test Split")
plt.legend()
plt.show()


# In[24]:


from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

cols_to_scale = ["x_km", "y_km", "time_days", "water_vapor", "wind_speed"]
scaler = StandardScaler()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', scaler, cols_to_scale)
    ],
    remainder='passthrough',
    verbose_feature_names_out=False  # Keeps original column names clean
)

X_train_scaled = preprocessor.fit_transform(X_train)
X_test_scaled = preprocessor.transform(X_test)


# In[25]:


get_ipython().run_line_magic('timeit', '')
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


kernel_specs = {
    "Matern_32": (
        ConstantKernel(
            1.0,
            constant_value_bounds=(1e-3, 1e3)
        )
        * Matern(
            length_scale=1.0,
            length_scale_bounds=(1e-2, 1e2),
            nu=1.5
        )
        + WhiteKernel(
            noise_level=1.0,
            noise_level_bounds=(1e-5, 1e2)
        )
    ),

    "Matern_52": (
        ConstantKernel(
            1.0,
            constant_value_bounds=(1e-3, 1e3)
        )
        * Matern(
            length_scale=1.0,
            length_scale_bounds=(1e-2, 1e2),
            nu=2.5
        )
        + WhiteKernel(
            noise_level=1.0,
            noise_level_bounds=(1e-5, 1e2)
        )
    )
}
#     "RBF": (
#         ConstantKernel(
#             1.0,
#             constant_value_bounds=(1e-3, 1e3)
#         )
#         * RBF(
#             length_scale=1.0,
#             length_scale_bounds=(1e-2, 1e2)
#         )
#         + WhiteKernel(
#             noise_level=1.0,
#             noise_level_bounds=(1e-5, 1e2)
#         )
#     )

#     "DotProduct": (
#         ConstantKernel(
#             1.0,
#             constant_value_bounds=(1e-3, 1e3)
#         )
#         * DotProduct(
#             sigma_0=1.0,
#             sigma_0_bounds=(1e-3, 1e3)
#         )
#         + WhiteKernel(
#             noise_level=1.0,
#             noise_level_bounds=(1e-4, 1e2)
#         )
#     )



models = {}

for kernel_name, kernel in kernel_specs.items():

    model = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-4,
        normalize_y=True,
        n_restarts_optimizer=2,
        random_state=1
    )

    model.fit(
        X_train_scaled,
        y_train
    )

    models[kernel_name] = model

batch_size = 500

all_predictions = {}
all_uncertainties = {}

for kernel_name, model in models.items():

    predictions = []
    uncertainties = []

    for start in range(0, len(test_model), batch_size):
        stop = start + batch_size

        X_batch = X_test_scaled[start:stop]

        pred, std = model.predict(
            X_batch,
            return_std=True
        )

        predictions.extend(pred)
        uncertainties.extend(std)

    all_predictions[kernel_name] = np.array(predictions)
    all_uncertainties[kernel_name] = np.array(uncertainties)

    
prediction_results = test_model.copy()

for kernel_name in models:
    prediction_results[
        f"{kernel_name}_prediction"
    ] = all_predictions[kernel_name]

    prediction_results[
        f"{kernel_name}_uncertainty"
    ] = all_uncertainties[kernel_name]
    

metrics = []

for kernel_name in models:

    y_pred = all_predictions[kernel_name]
    y_true = test_model["temperature"].to_numpy()

    metrics.append({
        "kernel": kernel_name,
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "MAE": mean_absolute_error(y_true, y_pred)
    })

metrics_df = pd.DataFrame(metrics).sort_values("RMSE")

metrics_df

