import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

col_names = [
    "area",
    "perimeter",
    "compactness",
    "length",
    "width",
    "asymmetry",
    "groove",
    "class",
]
df = pd.read_csv("../../data/seeds_dataset.txt", sep=r"\s+", names=col_names)
df.head(5)


for i in range(len(col_names) - 1):
    for j in range(i + 1, len(col_names) - 1):
        x_label = col_names[i]
        y_label = col_names[j]
        sns.scatterplot(x=x_label, y=y_label, data=df, hue="class")
        plt.show()

# clustering

from sklearn.cluster import KMeans

x = "perimeter"
y = "asymmetry"
z = df[[x, y]].values
kmeans = KMeans(n_clusters=3).fit(z)

cluster = kmeans.labels_

cluster_df = pd.DataFrame(
    np.hstack((z, cluster.reshape(-1, 1))), columns=[x, y, "class"]
)


# K means classes

sns.scatterplot(x=x, y=y, hue="class", data=cluster_df)
plt.show()

# Original classes
sns.scatterplot(x=x, y=y, hue="class", data=df)
plt.show()

# PCA

from sklearn.decomposition import PCA

X = df.drop(["class"], axis=1)

pca = PCA(n_components=2)
transform_x = pca.fit_transform(X)

kmeans_pca_df = pd.DataFrame(
    np.hstack((transform_x, kmeans.labels_.reshape(-1, 1))),
    columns=["pca1", "pca2", "class"],
)

truth_pca_df = pd.DataFrame(
    np.hstack((transform_x, df["class"].values.reshape(-1, 1))),
    columns=["pca1", "pca2", "class"],
)

# pca classes


sns.scatterplot(x="pca1", y="pca2", hue="class", data=kmeans_pca_df)
plt.show()

# truth classes


sns.scatterplot(x="pca1", y="pca2", hue="class", data=truth_pca_df)
plt.show()
