from sklearn.datasets import fetch_california_housing

cal = fetch_california_housing()

#print(cal.DESCR)

print(cal.data.shape)
print(cal.target.shape)
print(cal.feature_names)

import pandas as pd


pd.set_option("display.precision", 4)
pd.set_option("display.max_columns", 9)
pd.set_option("display.width", None)

cal_df = pd.DataFrame(cal.data, columns=cal.feature_names)
print(cal_df.head())

cal_df['MedHouseValue'] = pd.Series(cal.target)
print(cal_df.head())

print(cal_df.describe())

sample_df = cal_df.sample(frac=0.1,random_state=17)

import matplotlib.pyplot as plt
import seaborn as sns

for feature in cal.feature_names:
    plt.figure(figsize=(8,4.5))
    sns.scatterplot(
        data=sample_df,
        x=feature, 
        y='MedHouseValue',
        hue='MedHouseValue',
        palette='cool',
        legend=False
        )

    #plt.show()
    
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    cal.data, cal.target, random_state=11
)

print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

from sklearn.linear_model import LinearRegression

lr = LinearRegression()

lr.fit(X=x_train, y=y_train)

for i, name in enumerate(cal.feature_names):
    print(f"{name}: {lr.coef_[i]}")

predicted = lr.predict(x_test)

expected = y_test

print(predicted[:10])
print(expected[:10])

import matplotlib.pyplot as plt
import seaborn as sns

df = pd.DataFrame()

df['Expected'] = pd.Series(expected)
df['Predicted'] = pd.Series(predicted)

fig = plt.figure(figsize=(9,9))
axes = sns.scatterplot(
    data=df,
    x='Expected',
    y='Predicted',
    hue='Predicted',
    palette='cool',
    legend=False
)

start = min(expected.min(), predicted.min())
end = max(expected.max(), predicted.max())

axes.set_xlim(start,end)
axes.set_ylim(start,end)

line = plt.plot([start,end], [start,end], 'k--')

plt.show()