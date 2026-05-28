import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df=pd.read_csv("movie_data.csv")
print(df.isnull().sum())
df["likes"].fillna(df["likes"].mean(),inplace=True)

print("Mean(numpy): ",np.mean(df["rating"]))
print("Mean(pandas): ",df["rating"].mean())
print("Max: ",df["rating"].max())
print("Min: ",df["rating"].min())

#hist
a=df["rating"]
plt.hist(a,color="violet")
plt.title("Rating distribution")
plt.show()

# scatterplot
b=df["popularity"]
sns.scatterplot(x=a,y=b)
plt.xlabel("rating")
plt.ylabel("popularity")
plt.title("Rating vs popularity")
plt.show()

#heatmap
corr=df.corr()
sns.heatmap(corr,annot=True,cmap="coolwarm")
plt.show()

# feature selection
X=df[["rating","watch_time","likes","popularity"]]

#scaling
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

#elbow method
inertia_values=[]
for i in range(1,11):
    model=KMeans(
        n_clusters=i,
        random_state=42
    )
    model.fit(X_scaled)
    inertia_values.append(model.inertia_)
plt.plot(
    range(1,11),
    inertia_values,
    marker="*"
)
plt.title("Movie recommendation system")
plt.show()

#training    
model=KMeans(n_clusters=3,random_state=42)
model.fit(X_scaled)
cluster=model.predict(X_scaled)
df["cluster"]=cluster

#visualization of cluster
sns.scatterplot(
    x=a,
    y=b,
    hue=df["cluster"],
    palette="Set1",
    s=100
)
plt.xlabel("Rating")
plt.ylabel("Popularity")
plt.title("Movie Clusters")
plt.show()

#predict new value
new_movie = pd.DataFrame({
    "rating":[9.1],
    "watch_time":[150],
    "likes":[15000],
    "popularity":[98]
})

new_movie_scaled = scaler.transform(new_movie)
prediction = model.predict(new_movie_scaled)


if(prediction[0]==0):
    print("Highly recommended")
elif prediction[0]==1:
    print("Not Highly recommended")
else:
    print("Long binge-watch movie")
