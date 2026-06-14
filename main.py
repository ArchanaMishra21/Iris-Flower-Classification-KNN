from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

iris = load_iris()

x = iris.data
y = iris.target


x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.2,random_state=42,shuffle=True)


scaler=StandardScaler()

x_train_scaled= scaler.fit_transform(x_train)
x_test_scaled= scaler.transform(x_test)

knn = KNeighborsClassifier(n_neighbors=3)

knn.fit(x_train_scaled,y_train)

predictions= knn.predict(x_test_scaled)
 
cm = confusion_matrix(y_test, predictions)

accuracy= accuracy_score(y_test,predictions)

print("accuracy:", accuracy)

print(cm)

print(classification_report(y_test, predictions))

error_rates = []

for k in range(1, 30):

    knn = KNeighborsClassifier(n_neighbors=k)

    knn.fit(x_train_scaled, y_train)

    pred = knn.predict(x_test_scaled)

    error = 1 - accuracy_score(y_test, pred)

    error_rates.append(error)

print(len(error_rates))

plt.figure(figsize=(8,5))

plt.plot(range(1,30), error_rates, marker='o')

plt.xlabel("K Value")
plt.ylabel("Error Rate")
plt.title("Elbow Method")

plt.show()