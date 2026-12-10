# The Iris dataset is referred to as a “toy dataset” because it has only 150 samples and four features. 
# The dataset describes 50 samples for each of three Iris flower species—Iris setosa, Iris versicolor and Iris 
# virginica. Each sample’s features are the sepal length, sepal width, petal 
# length and petal width, all measured in centimeters. The sepals are the larger outer parts of each flower 
# that protect the smaller inside petals before the flower buds bloom.

#EXERCISE
# load the iris dataset and use classification
# to see if the expected and predicted species
# match up
from sklearn.datasets import load_iris
iris = load_iris()

# display the shape of the data, target and target_names
print(iris.data.shape)      #(150, 4)
print(iris.target.shape)       #(150,)
print(iris.target_names.shape)  #(3,)
print(iris.target_names)

from sklearn.model_selection import train_test_split 
x_train, x_test, y_train, y_test = train_test_split(
    iris.data, iris.target, random_state=11
)

from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier()
knn.fit(X=x_train, y=y_train)
predicted = knn.predict(X=x_test)
expected = y_test

# display the first 10 predicted and expected results using
predicted_names = [str(iris.target_names[p]) for p in predicted]
expected_names = [str(iris.target_names[e]) for e in expected]
print(predicted_names[:10])
print(expected_names [:10])

# the species names not the number (using target_names)
predicted_names = [str(iris.target_names[p]) for p in predicted]
expected_names = [str(iris.target_names[e]) for e in expected]
print(predicted_names[:10])
print(expected_names[:10])

# display the values that the model got wrong
wrong = [(p,e) for (p,e) in zip(predicted_names, expected_names) if p != e]
print(wrong)
print(format(knn.score(x_test, y_test), ".2%"))

# visualize the data using the confusion matrix
from sklearn.metrics import confusion_matrix
confusion = confusion_matrix(y_true=expected, y_pred=predicted)
print(confusion)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt2
confusion_df = pd.DataFrame(confusion, index=iris.target_names, columns=iris.target_names)
figure = plt2.figure(figsize=(7,6))
axes = sns.heatmap(confusion_df, annot=True, cmap=plt2.cm.nipy_spectral_r)
axes.set_xlabel('predicted')
axes.set_ylabel('expected')
plt2.show()
