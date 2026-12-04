import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.linear_model import SGDRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn import svm
from pathlib import Path

path_df = os.path.join(Path.cwd(),"data\\processed\\data_clean_no_nan.csv")

df = pd.read_csv(path_df)
df = df.drop(columns=df.loc[:,'srq_01':'ucla_20'].columns)

X = df[df.loc[:,'sex':'age'].columns].drop(columns=['state'])
X['sex'] = X['sex'].map({'female': 0, 'male': 1})

print(X.columns[X.isna().any()].tolist())

y = df['srq_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sgdr = SGDRegressor()
rf = RandomForestRegressor()
svm_reg = svm.SVR()

sgdr.fit(X_train, y_train)
rf.fit(X_train, y_train)
svm_reg.fit(X_train, y_train)

y_pred_sgdr = sgdr.predict(X_test)
y_pred_rf = rf.predict(X_test)
y_pred_svm = svm_reg.predict(X_test)

mae_sgdr = mean_absolute_error(y_test, y_pred_sgdr)
rmse_sgdr = root_mean_squared_error(y_test, y_pred_sgdr)
r2_sgdr = r2_score(y_test, y_pred_sgdr)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = root_mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

mae_svm = mean_absolute_error(y_test, y_pred_svm)
rmse_svm = root_mean_squared_error(y_test, y_pred_svm)
r2_svm = r2_score(y_test, y_pred_svm)

print(f"MAE SGDR: {mae_sgdr:.2f}")
print(f"RMSE SGDR: {rmse_sgdr:.2f}")
print(f"R2 SGDR: {r2_sgdr:.2f}")
print('-'*30)
print(f"MAE RF: {mae_rf:.2f}")
print(f"RMSE RF: {rmse_rf:.2f}")
print(f"R2 RF: {r2_rf:.2f}")
print('-'*30)
print(f"MAE SVM: {mae_svm:.2f}")
print(f"RMSE SVM: {rmse_svm:.2f}")
print(f"R2 SVM: {r2_svm:.2f}")