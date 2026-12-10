''' Using the Diabetes dataset that is in scikit-learn, answer the questions below and create a scatterplot
graph with a regression line '''

import matplotlib.pylab as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn import datasets

diabetes = datasets.load_diabetes()
#how many samples and How many features?
print(diabetes.data.shape) 
print(diabetes.feature_names)


# What does feature s6 represent?
bmi = diabetes.data[:, np.newaxis, 2] 

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(
    bmi, diabetes.target, random_state=11
)
lr = LinearRegression()
lr.fit(X=x_train, y=y_train)


#print out the coefficient
print(lr.coef_)


#print out the intercept
print(lr.intercept_)


# create a scatterplot with regression line
predicted = lr.predict(x_test)
plt.figure(figsize=(9,6))
plt.scatter(x_test, y_test, color='blue', label='Expected')
plt.plot(x_test, predicted, color='red', linewidth=3, label='Regression line')
plt.xlabel('BMI (scaled)')
plt.ylabel('Disease progression one year later')
plt.title('Diabetes: BMI vs Disease Progression')
plt.legend()
plt.show()
