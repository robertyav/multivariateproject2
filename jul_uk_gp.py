from pathlib import Path
import xarray as xr

#Load data
data_dir = Path.home() / "Documents/sjsu/fall 2026/257/Math257 Project2"
dt = xr.open_dataset(data_dir/"GB_2022_July_new.nc", engine="netcdf4")
print(dt.sizes)

#GB area
#Lon: 12°W to 4°E  Lat: 49°N to 61°N

#Use July data
variables = ["sea_surface_temperature",
             "wind_speed",
             "water_vapor"]
month_data = dt[variables].sel(
    time=slice("2022-07-01","2022-07-31T23:59:59")
)

#original grid spacing
print(month_data.lat.values[1]-month_data.lat.values[0])
print(month_data.lon.values[1]-month_data.lon.values[0])
#Result:0.25°

#Spatial aggregation from 0.25° to 0.5°
coarse_data = (
    month_data
    .coarsen(
        lat=3,
        lon=3,
        boundary="trim"
    )
    .mean()
)

print(coarse_data.sizes)
print(coarse_data.lat.values[1]-coarse_data.lat.values[0])
print(coarse_data.lon.values[1]-coarse_data.lon.values[0])
#Result:0.5°

#aggregation 
#Total observations
#Before:190464 
print(month_data.sizes)
print(month_data["sea_surface_temperature"].size)
#After:47616
print(coarse_data.sizes)
print(coarse_data["sea_surface_temperature"].size)

#non NA obs of each variable
#Before: sst-56795 ws-68271 wv-114238
for var in variables:
    print(var, month_data[var].count().item())
#After: sst-17352 ws-20843 wv-31182
for var in variables:
    print(var, coarse_data[var].count().item())

#Complete observations
#Before:56795
print(month_data.to_dataframe().dropna(subset=variables).shape[0])
#After:17352
print(coarse_data.to_dataframe().dropna(subset=variables).shape[0])

#EDA
#【1】Plot of daily mean of three variables
import matplotlib.pyplot as plt

#daily mean
sst = coarse_data["sea_surface_temperature"]-273.15 #kelvin to celsius
vapor = coarse_data["water_vapor"]
wind = coarse_data["wind_speed"]

sst_daily = sst.resample(time="1D").mean().mean(dim=["lat","lon"])
vapor_daily = vapor.resample(time="1D").mean().mean(dim=["lat","lon"])
wind_daily = wind.resample(time="1D").mean().mean(dim=["lat","lon"])

#Plot
fig, ax = plt.subplots(3,1, figsize=(10,8),sharex=True)
ax[0].plot(sst_daily.time,sst_daily,color="red")
ax[0].set_ylabel("SST (°C)")
ax[1].plot(vapor_daily.time,vapor_daily,color="blue")
ax[1].set_ylabel("Water vapor (kg/m²)")
ax[2].plot(wind_daily.time,wind_daily,color="green")
ax[2].set_ylabel("Wind speed (m/s)")
ax[2].set_xlabel("Date")

fig.suptitle("Daily Mean - July 2022")
plt.tight_layout()
plt.show()

#【2】Plot of spatial distribution
import cartopy.crs as ccrs
import cartopy.feature as cfeature

#Monthly mean
sst_mean = sst.mean(dim="time")
vapor_mean = vapor.mean(dim="time")
wind_mean = wind.mean(dim="time")

data = [sst_mean,vapor_mean,wind_mean]
names = ["SST","Water vapor","Wind speed"]
units = ["°C","kg/m²","m/s"]
cmaps = ["turbo","Blues","viridis"]

#Spatial distribution
fig, ax = plt.subplots(1,3,figsize=(16,6),
    subplot_kw={"projection":ccrs.PlateCarree()},
    constrained_layout=True)

for i in range(3):
    data[i].plot(ax=ax[i], cmap=cmaps[i],
                 cbar_kwargs={"label":units[i],
                              "orientation":"horizontal",
                              "shrink":0.85,
                              "pad":0.08})
    ax[i].coastlines()
    ax[i].add_feature(cfeature.LAND,facecolor="lightgray")
    ax[i].set_extent([-12,4,49,61])
    ax[i].set_title(names[i])
    gl = ax[i].gridlines(draw_labels=True,alpha=0.4)
    gl.top_labels = False
    gl.right_labels = False

fig.suptitle("Monthly Mean Spatial Distribution - July 2022")
plt.show()

#Data coverage and missing values
#Convert to dataframe
points_coarse = coarse_data.to_dataframe().reset_index()
points_coarse = points_coarse.rename(columns={"sea_surface_temperature":"temperature"})
print(points_coarse.head())
print(points_coarse.shape)

#Coverage for each coordinate
model_variables = ["temperature","wind_speed","water_vapor"]
n_time_records = coarse_data.sizes["time"]

coverage = points_coarse.groupby(["lat","lon"])["temperature"].count()/n_time_records

#Count spatial locations with and without SST
print((coverage==0).sum())
print((coverage>0).sum())
#Result: 362 loc w/o SST, 406 loc w/ SST


#【3】Plot of Spatial distribution of SST coverage
sst_coverage_map = coverage.to_xarray()

fig, ax = plt.subplots(figsize=(8,7),
    subplot_kw={"projection":ccrs.PlateCarree()})

sst_coverage_map.plot(ax=ax,cmap="YlGnBu",
                      vmin=0,vmax=1,
                      cbar_kwargs={"label":"SST coverage"})
ax.coastlines()
ax.add_feature(cfeature.LAND,facecolor="lightgray")
ax.set_extent([-12,4,49,61])
ax.set_title("Spatial Distribution of SST Coverage - July 2022")

gl = ax.gridlines(draw_labels=True,alpha=0.4)
gl.top_labels = False
gl.right_labels = False

plt.tight_layout()
plt.show()

#Minimum coverage threshold
min_coverage = 0.10
eligible_coords = coverage[coverage>=min_coverage].reset_index()

#Remove NA values
observed = points_coarse.dropna(subset=model_variables).copy()
observed = observed.merge(eligible_coords[["lat","lon"]],on=["lat","lon"])

print(observed.shape)
print(observed[["lat","lon"]].drop_duplicates().shape[0])

#Count unique spatial locations：406 
n_locations = observed[["lat","lon"]].drop_duplicates().shape[0]
print(n_locations)

from pyproj import Transformer

#Transform coordinates
transformer = Transformer.from_crs("EPSG:4326","EPSG:3035",always_xy=True)
observed["x"], observed["y"] = transformer.transform(
    observed["lon"].values,
    observed["lat"].values
)

print(observed[["lat","lon","x","y"]].head())
print(observed.shape)

#Convert time to days
observed["time_days"] = (
    observed["time"] - observed["time"].min()
).dt.total_seconds() / (24 * 60 * 60)



import pandas as pd
import numpy as np

#train/test split
observed = observed.reset_index(drop=True)
coords = observed[["lat","lon"]].drop_duplicates()
n_test = round(len(coords)*0.2)

test_coords = coords.sample(n=n_test,random_state=0)
test_points = pd.MultiIndex.from_frame(test_coords)
all_points = pd.MultiIndex.from_frame(observed[["lat","lon"]])

observed["set"] = np.where(all_points.isin(test_points),"test","train")
train = observed[observed["set"]=="train"].copy()
test = observed[observed["set"]=="test"].copy()

print(len(train))
print(len(test))

train_locations = set(zip(train["lat"],train["lon"]))
test_locations = set(zip(test["lat"], test["lon"]))
print(len(train_locations))
print(len(test_locations))
print(len(train_locations & test_locations))

# numbers of obs after train/test split
print("Total observations:",len(observed))
print("Training observations:",len(train))
print("Testing observations:",len(test))

print("Total spatial locations:",n_locations)
print("Training spatial locations:",len(train_locations))
print("Testing spatial locations:",len(test_locations))
#Result
# Total observations: 8530
# Training observations: 6799
# Testing observations: 1731
# Total spatial locations: 176
# Training spatial locations: 141
# Testing spatial locations: 35

from sklearn.preprocessing import StandardScaler
#Scale environmental variables
env_variables = ["wind_speed","water_vapor"]

scaler = StandardScaler()
train[env_variables] = scaler.fit_transform(train[env_variables])
test[env_variables] = scaler.transform(test[env_variables])

#【Spatial GP】
train_spatial = train.groupby(["x","y"])["temperature"].mean().reset_index()
test_spatial = test.groupby(["x","y"])["temperature"].mean().reset_index()

print(train_spatial.head())
print(train_spatial.shape)
print(test_spatial.shape)

X_train_spatial = train_spatial[["x","y"]]
y_train_spatial = train_spatial["temperature"]

X_test_spatial = test_spatial[["x","y"]]
y_test_spatial = test_spatial["temperature"]

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

#Spatial GP kernels
kernels = {
    "Matern_32": ConstantKernel(1.0,(1e-3,1e3)) *
    Matern(length_scale=100000,
           length_scale_bounds=(1000,2000000),
           nu=1.5) +
    WhiteKernel(1.0,(1e-5,1e2)),

    "Matern_52": ConstantKernel(1.0,(1e-3,1e3)) *
    Matern(length_scale=100000,
           length_scale_bounds=(1000,2000000),
           nu=2.5) +
    WhiteKernel(1.0,(1e-5,1e2))
}

#Fit Spatial GP models
models = {}
predictions = {}
results = []

for name, kernel in kernels.items():
    model = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-4,
        normalize_y=True,
        n_restarts_optimizer=2,
        random_state=0
    )

    model.fit(X_train_spatial,y_train_spatial)

    y_pred,y_std = model.predict(X_test_spatial,return_std=True)

    rmse = np.sqrt(mean_squared_error(y_test_spatial,y_pred))
    mae = mean_absolute_error(y_test_spatial,y_pred)
    r2 = r2_score(y_test_spatial,y_pred)

    models[name] = model
    predictions[name] = {"prediction":y_pred,"std":y_std}

    results.append({
        "Kernel":name,
        "RMSE":rmse,
        "MAE":mae,
        "R2":r2
    })

    print(name)
    print(model.kernel_)
    print(rmse,mae,r2)

results_spatial = pd.DataFrame(results)
print(results_spatial)
#【Spatial GP RESULTS 0.5】
#      Kernel      RMSE       MAE        R2
#0  Matern_32  0.279504  0.164996  0.979991
#1  Matern_52  0.289899  0.172053  0.978475

#      Kernel      RMSE       MAE        R2
#0  Matern_32  0.430487  0.206445  0.966731
#1  Matern_52  0.462367  0.216403  0.961621

#【Spatiotemporal GP】
X_train_st = train[["x","y","time_days"]]
y_train_st = train["temperature"]

X_test_st = test[["x","y","time_days"]]
y_test_st = test["temperature"]

print(X_train_st.shape)
print(X_test_st.shape)

#Spatiotemporal GP kernels
kernels_st = {
    "Matern_32": ConstantKernel(1.0,(1e-3,1e3)) *
    Matern(length_scale=[100000,100000,5],
           length_scale_bounds=[(1000,2000000),
                                (1000,2000000),
                                (0.1,60)],
           nu=1.5) +
    WhiteKernel(1.0,(1e-5,1e2)),

    "Matern_52": ConstantKernel(1.0,(1e-3,1e3)) *
    Matern(length_scale=[100000,100000,5],
           length_scale_bounds=[(1000,2000000),
                                (1000,2000000),
                                (0.1,60)],
           nu=2.5) +
    WhiteKernel(1.0,(1e-5,1e2))
}

#Fit Spatiotemporal GP models
models_st = {}
predictions_st = {}
results = []

for name, kernel in kernels_st.items():
    model = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-4,
        normalize_y=True,
        n_restarts_optimizer=0,
        random_state=0
    )

    model.fit(X_train_st,y_train_st)

    y_pred,y_std = model.predict(X_test_st,return_std=True)

    rmse = np.sqrt(mean_squared_error(y_test_st,y_pred))
    mae = mean_absolute_error(y_test_st,y_pred)
    r2 = r2_score(y_test_st,y_pred)

    models_st[name] = model
    predictions_st[name] = {"prediction":y_pred,"std":y_std}

    results.append({
        "Kernel":name,
        "RMSE":rmse,
        "MAE":mae,
        "R2":r2
    })

    print(name)
    print(model.kernel_)
    print(rmse,mae,r2)

results_st = pd.DataFrame(results)
print(results_st)

#【Spatiotemporal GP RESULTS 0.75】 took 5mins
#      Kernel      RMSE       MAE        R2
#0  Matern_32  0.607755  0.448761  0.935687
#1  Matern_52  0.608775  0.449023  0.935471

#【Spatiotemporal + Environmental GP】
X_train_env = train[["x","y","time_days","wind_speed","water_vapor"]]
y_train_env = train["temperature"]

X_test_env = test[["x","y","time_days","wind_speed","water_vapor"]]
y_test_env = test["temperature"]

print(X_train_env.shape)
print(X_test_env.shape)


#Spatiotemporal + Environmental GP kernels
kernels_env = {
    "Matern_32": ConstantKernel(1.0,(1e-3,1e3)) *
    Matern(length_scale=[100000,100000,5,1,1],
           length_scale_bounds=[(1000,2000000),
                                (1000,2000000),
                                (0.1,60),
                                (0.01,100),
                                (0.01,100)],
           nu=1.5) +
    WhiteKernel(1.0,(1e-5,1e2)),

    "Matern_52": ConstantKernel(1.0,(1e-3,1e3)) *
    Matern(length_scale=[100000,100000,5,1,1],
           length_scale_bounds=[(1000,2000000),
                                (1000,2000000),
                                (0.1,60),
                                (0.01,100),
                                (0.01,100)],
           nu=2.5) +
    WhiteKernel(1.0,(1e-5,1e2))
}

#Fit Spatiotemporal + Environmental GP models
models_env = {}
predictions_env = {}
results = []

for name, kernel in kernels_env.items():
    model = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-4,
        normalize_y=True,
        n_restarts_optimizer=0,
        random_state=0
    )

    model.fit(X_train_env,y_train_env)

    y_pred,y_std = model.predict(X_test_env,return_std=True)

    rmse = np.sqrt(mean_squared_error(y_test_env,y_pred))
    mae = mean_absolute_error(y_test_env,y_pred)
    r2 = r2_score(y_test_env,y_pred)

    models_env[name] = model
    predictions_env[name] = {"prediction":y_pred,"std":y_std}

    results.append({
        "Kernel":name,
        "RMSE":rmse,
        "MAE":mae,
        "R2":r2
    })

    print(name)
    print(model.kernel_)
    print(rmse,mae,r2)

results_env = pd.DataFrame(results)
print(results_env)

#【Spatiotemporal + Environmental GP results 0.75】took 12mins
#      Kernel      RMSE       MAE        R2
#0  Matern_32  0.414878  0.270982  0.970030
#1  Matern_52  0.475415  0.330291  0.960646

