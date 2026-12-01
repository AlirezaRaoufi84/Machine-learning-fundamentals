import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import copy
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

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
    if not xlabels:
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
