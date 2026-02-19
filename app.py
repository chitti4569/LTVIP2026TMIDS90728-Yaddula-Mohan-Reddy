import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score
from sklearn import metrics
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
import joblib
warnings.filterwarnings('ignore')

df = pd.read_csv('data/measures_v2.csv')

df.head()

plt.figure(figsize=(15,6))
df['profile_id'].value_counts().sort_values().plot(kind='bar')
plt.show()

df.columns


for i in df.columns:
    sns.histplot(df[i], color='g')
    sns.boxplot(df[i], color='y')
    plt.vlines(df[i].mean(), ymin=-1, ymax=1, color='r')
    plt.show()

fig, axes = plt.subplots(2, 4, figsize=(20, 5), sharey=True)
sns.scatterplot(x=df['ambient'], y=df['pm'], ax=axes[0][0])
sns.scatterplot(x=df['coolant'], y=df['pm'], ax=axes[0][1])
sns.scatterplot(x=df['motor_speed'], y=df['pm'], ax=axes[0][2])
sns.scatterplot(x=df['i_d'], y=df['pm'], ax=axes[0][3])
sns.scatterplot(x=df['u_q'], y=df['pm'], ax=axes[1][0])
sns.scatterplot(x=df['u_d'], y=df['pm'], ax=axes[1][1])
sns.scatterplot(x=df['i_q'], y=df['pm'], ax=axes[1][2])
plt.show()

plt.figure(figsize=(14,7))
sns.heatmap(df.corr(), annot=True)
plt.show()

plt.figure(figsize=(20,5))
df[df['profile_id'] == 20]['stator_yoke'].plot(label='stator yoke')
df[df['profile_id'] == 20]['stator_tooth'].plot(label='stator tooth')
df[df['profile_id'] == 20]['stator_winding'].plot(label='stator winding')
plt.legend()
plt.show()

df = pd.read_csv('data/measures_v2.csv')
df_test = pd.read_csv('data/measures_v2.csv')

df.info()

df.describe()

df.head()

df = df.drop(['stator_yoke', 'stator_tooth', 'stator_winding', 'torque'], axis=1)
df.isnull().sum()

from sklearn.preprocessing import MinMaxScaler

feature_cols = ['ambient', 'coolant', 'u_d', 'u_q', 'motor_speed', 'i_d', 'i_q']

X = df[feature_cols]
X_df_test = df_test[feature_cols]

mm = MinMaxScaler()
X = mm.fit_transform(X)
X_df_test = mm.transform(X_df_test)

y = df['pm']
y_df_test = df_test['pm']

X = pd.DataFrame(X, columns=['ambient', 'coolant', 'u_d', 'u_q', 'motor_speed', 'i_d', 'i_q'])
X_df_test = pd.DataFrame(X_df_test, columns=['ambient', 'coolant', 'u_d', 'u_q', 'motor_speed', 'i_d', 'i_q'])

y.reset_index(drop=True, inplace=True)
y_df_test.reset_index(drop=True, inplace=True)

import joblib
joblib.dump(mm, 'transform.save')

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=3
)


lr = LinearRegression()
dr = DecisionTreeRegressor(random_state=3)
rf = RandomForestRegressor(random_state=3)
svm = SVR()

rf = RandomForestRegressor(
    n_estimators=50,   # default is 100
    max_depth=15,      # limit tree depth
    n_jobs=-1,         # use all CPU cores
    random_state=42
)


# Example predictions
p1, p2, p3, p4 = 0.1, 0.4, 0.3, 0.2
predictions = [p1, p2, p3, p4]

# Example y_test
y_test = [0, 1, 0, 0]

# Calculate R^2 score
score = r2_score(y_test, predictions)
print(score)

y_test_arr = np.array(y_test)
p1_arr = np.array(p1)
from sklearn.tree import DecisionTreeRegressor
import joblib

model = DecisionTreeRegressor()

model.fit(X_train, y_train)   # IMPORTANT

joblib.dump(model, "model.save")
joblib.dump(scaler, "transform.save")

