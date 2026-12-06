import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

columns = [
    "bike_count",
    "hour",
    "temp",
    "humidity",
    "wind",
    "visibility",
    "Dew_point_temp",
    "radiation",
    "rain",
    "snow",
    "functional",
]

df = pd.read_csv("../data/SeoulBikeData.csv").drop(
    ["Date", "Holiday", "Seasons"], axis=1
)
df.columns = columns
df["functional"] = (df["functional"] == "Yes").astype(int)
df = df[df["hour"] == 12]
df = df.drop(["hour", "wind", "visibility", "functional"], axis=1)

for label in df.columns[1:]:
    plt.scatter(df[label], df["bike_count"])
    plt.title("label")
    plt.ylabel("bike count at noon")
    plt.xlabel(label)
    plt.show()

train, temp = train_test_split(df, test_size=0.4, random_state=42)
valid, test = train_test_split(temp, test_size=0.5, random_state=42)


def get_xy(dataframe, ylabel, xlabels=None):
    dataframe = copy.deepcopy(dataframe)
    if xlabels is None:
        x = dataframe[[c for c in dataframe.columns if c != ylabel]].value
    else:
        if len(xlabels) == 1:
            x = dataframe[xlabels[0]].values.reshape(-1, 1)
        else:
            x = dataframe[xlabels].values
    y = dataframe[ylabel].values.reshape(-1, 1)
    data = np.hstack((x, y))
    return data, x, y


_, x_train_temp, y_train_temp = get_xy(train, "bike_count", xlabels=["temp"])
_, x_valid_temp, y_valid_temp = get_xy(valid, "bike_count", xlabels=["temp"])
_, x_test_temp, y_test_temp = get_xy(test, "bike_count", xlabels=["temp"])

temp_reg = LinearRegression()
temp_reg.fit(x_train_temp, y_train_temp)

print(temp_reg.coef_, temp_reg.intercept_, temp_reg.score(x_test_temp, y_test_temp))
# [[19.90862587]] [393.77476482] 0.3883693945086132 means temp has only 0.38 effect on bike_count.
# not 0 so not bad

# Mltiple linear regression


_, x_train, y_train = get_xy(train, "bike_count", xlabels=df.columns[1:])
_, x_valid, y_valid = get_xy(valid, "bike_count", xlabels=df.columns[1:])
_, x_test, y_test = get_xy(test, "bike_count", xlabels=df.columns[1:])

all_reg = LinearRegression()
all_reg.fit(x_train, y_train)

print(all_reg.score(x_test, y_test))  # 0.4598200253856244

# Calculate the MSE.
y_pred_lr = all_reg.predict(x_test)


# MSE manual
def MSE(y_pred, y_real):
    return (np.square(y_pred - y_real)).mean()


MSE(y_pred_lr, y_test)

# ploting

ax = plt.axes(aspect="equal")
plt.scatter(y_test, y_pred_lr, label="Linear regression prediction")
plt.xlabel("True values")
plt.ylabel("Predictions")
limits = [0, 1700]
plt.xlim(limits)
plt.ylim(limits)
_ = plt.plot(limits, limits, c="red")

# XGBoost Regression

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,  # mean_squared_error , #root_mean_squared_error
)
# we can import all kinds of method to calculate the error from xgboost library.

model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)

model.fit(x_train, y_train)

predictions = model.predict(x_test)

mae = mean_absolute_error(y_test, predictions)

print("MAE:", mae)
