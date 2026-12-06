import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


columes = [
    "fLength",
    "fWidth",
    "fSize",
    "fConc",
    "fConc1",
    "fAsym",
    "fM3Long",
    "fM3Trans",
    "fAlpha",
    "fDist",
    "class",
]
df = pd.read_csv("../data/magic04.data", names=columes)
df.head(5)

df["class"].unique()
df["class"] = (df["class"] == "g").astype(int)

for label in columes[:-1]:
    plt.hist(
        df[df["class"] == 1][label],
        color="blue",
        label="gamma",
        alpha=0.8,
        density=True,
    )
    plt.hist(
        df[df["class"] == 0][label],
        color="red",
        label="hadron",
        alpha=0.8,
        density=True,
    )
    plt.title(label)
    plt.ylabel("Probability")
    plt.xlabel(label)
    plt.legend()
    plt.show()

# train, validation, testing data


train, temp = train_test_split(df, test_size=0.4, random_state=42)
valid, test = train_test_split(temp, test_size=0.5, random_state=42)


def scale_dataset(df, over_sample=False):
    x = df[df.columns[:-1]].values
    y = df[df.columns[-1]].values

    if over_sample:
        ros = RandomOverSampler()
        x, y = ros.fit_resample(x, y)
    scaler = StandardScaler()
    x = scaler.fit_transform(x)

    data = np.hstack((x, np.reshape(y, (-1, 1))))
    return x, y, data


# before scale
print(len(train[train["class"] == 1]))  # gammas 7396
print(len(train[train["class"] == 0]))  # hadron 4016

x_train, y_train, train = scale_dataset(train, over_sample=True)
x_valid, y_valid, valid = scale_dataset(valid, over_sample=False)
x_test, y_test, test = scale_dataset(test, over_sample=False)

# after scale
sum(y_train == 1)  # 7396
sum(y_train == 0)  # 7396

# Data is now completely formatted and we are now ready to train the model.


# Classification ***
# 1st = kNN
from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(x_train, y_train)

y_pred = knn_model.predict(x_test)

print(classification_report(y_test, y_pred))  # accuracy  0.81


# 2nd = Naive Bayes
from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()
nb_model = nb_model.fit(x_train, y_train)

y_pred = nb_model.predict(x_test)
print(classification_report(y_test, y_pred))  #  accuracy  0.71

# 3rd = Logistic Regression

from sklearn.linear_model import LogisticRegression

lg_model = LogisticRegression()
lg_model = lg_model.fit(x_train, y_train)

y_pred = lg_model.predict(x_test)
print(classification_report(y_test, y_pred))  #  accuracy  0.77

# 4th = Support vector machines (svm)

from sklearn.svm import SVC

svm_model = SVC()
svm_model = svm_model.fit(x_train, y_train)

y_pred = svm_model.predict(x_test)
print(classification_report(y_test, y_pred))  # accuracy  0.85
# 5th: XGBoost

from xgboost import XGBClassifier

XG_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    eval_metric="logloss",
)

XG_model = XG_model.fit(x_train, y_train)

y_pred = XG_model.predict(x_test)

# End of classification.
