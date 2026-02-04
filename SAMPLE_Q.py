from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
from scipy.stats import zscore



#Find outliers on the amount using both z score and IQR, nothing should be removed. How many outliers do you see?
Q1 = df['amount'].quantile(0.25)
Q3 = df['amount'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5*IQR
upper = Q3 + 1.5*IQR

iqr_outliers = df[(df['amount'] < lower) | (df['amount'] > upper)]
print("Number of IQR outliers:", iqr_outliers.shape[0])
#Using z score
'''from scipy.stats import zscore
df['zscore'] = zscore(df['amount'])
zscore_outliers = df[(df['zscore'] < -3) | (df['zscore'] > 3)]
print("Number of Z-score outliers:", zscore_outliers.shape[0])
df.drop('zscore', axis=1, inplace=True)'''

'''or do 
Find outliers on the amount using both z score and IQR, nothing should be removed. How many outliers do you see?
For the given dataset, use three different classifiers (SVM, DT, and Random Forest), each having 3 different hyperparameter combinations.
Each model should be trained on 10 different folds.
Print accuracy on each fold for each model.
Print the best combinations of hyperparameters for each model.
Test each best model on the test set, and comment on the model that performed the best.'''

#For the given dataset, use three different classifiers (SVM, DT, and Random Forest), each having 3 different hyperparameter combinations.

#Each model should be trained on 10 different folds.

#Print accuracy on each fold for each model.

#Print the best combinations of hyperparameters for each model.

#Test each best model on the test set, and comment on the model that performed the best.

df = pd.get_dummies(df, drop_first=True)

X = df.drop("target", axis=1)
y = df["target"]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X = scaler.fit_transform(X)
svm1 = SVC(kernel='linear')
svm1_scores = cross_val_score(svm1, X_train, y_train, cv=10)
print("SVM Linear:", svm1_scores, "Avg:", svm1_scores.mean())

svm2 = SVC(kernel='rbf')
svm2_scores = cross_val_score(svm2, X_train, y_train, cv=10)
print("SVM RBF:", svm2_scores, "Avg:", svm2_scores.mean())

svm3 = SVC(kernel='rbf', C=2)
svm3_scores = cross_val_score(svm3, X_train, y_train, cv=10)
print("SVM RBF2:", svm3_scores, "Avg:", svm3_scores.mean())



dt1 = DecisionTreeClassifier(max_depth=3)
dt1_scores = cross_val_score(dt1, X_train, y_train, cv=10)
print("DT depth=3:", dt1_scores, "Avg:", dt1_scores.mean())

dt2 = DecisionTreeClassifier(max_depth=5)
dt2_scores = cross_val_score(dt2, X_train, y_train, cv=10)
print("DT depth=5:", dt2_scores, "Avg:", dt2_scores.mean())

dt3 = DecisionTreeClassifier(max_depth=None)
dt3_scores = cross_val_score(dt3, X_train, y_train, cv=10)
print("DT depth=None:", dt3_scores, "Avg:", dt3_scores.mean())


rf1 = RandomForestClassifier(n_estimators=50)
rf1_scores = cross_val_score(rf1, X_train, y_train, cv=10)
print("RF 50:", rf1_scores, "Avg:", rf1_scores.mean())

rf2 = RandomForestClassifier(n_estimators=100)
rf2_scores = cross_val_score(rf2, X_train, y_train, cv=10)
print("RF 100:", rf2_scores, "Avg:", rf2_scores.mean())

rf3 = RandomForestClassifier(n_estimators=200)
rf3_scores = cross_val_score(rf3, X_train, y_train, cv=10)
print("RF 200:", rf3_scores, "Avg:", rf3_scores.mean())


best_model = rf3   # selct the one with the best avergae this is an example
best_model.fit(X_train, y_train)
pred_test = best_model.predict(X_test)
print("Best Model Test Accuracy:", accuracy_score(y_test, pred_test))

#What changes can you make in the model that performed the worst compared to the other two?


#Most of the fraudulent transactions that you see are using which payment method?
print(df[df['is_fraud']==1]['payment_method'].value_counts())


#============================code practise====================

import pandas as pd
import numpy as np
from scipy.stats import zscore
from sklearn.model_selection import train_test_split , cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler

#load dataset
df=pd.read_csv('transactions.csv')
df.head()


#find outliers
Q1=df['target'].quantile(0.25)
Q3=df['target'].quantile(0.75)
IQR=Q3-Q1
lower=Q1-1.5*IQR
upper=Q3+1.5*IQR

IQR_outliers=df[(df['target']<lower) | (df['target']>upper)]
print("Number of IQR outliers:", IQR_outliers.shape[0]) 

#using z-score
df['zscore']=zscore(df['target'])
zscore_outliers=df[(df['zscore']<-3) | (df['zscore']>3)]
print("Number of Z-score outliers:", zscore_outliers.shape[0])


'''For the given dataset, use three different classifiers (SVM, DT, and Random Forest), each having 3 different hyperparameter combinations.
Each model should be trained on 10 different folds.
Print accuracy on each fold for each model.
Print the best combinations of hyperparameters for each model.
Test each best model on the test set, and comment on the model that performed the best.'''

df=pd.get_dummies(df,drop_first=True)
X=df.drop('target',axis=1)
y=df['target']
#train test split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

#svm use linear,rbf,poly and ue 10 folds
svm1=SVC(kernel='linear')
svm1_scores=cross_val_score(svm1,X_train,y_train,cv=10)
print("SVM Linear:",svm1_scores.mean())

svm2=SVC(kernel='rbf',C=1)
svm2_scores=cross_val_score(svm2,X_train,y_train,cv=10)
print("SVM RBF:",svm2_scores.mean())

svm3=SVC(kernel='poly',C=1,gamma=5)
svm3_scores=cross_val_score(svm3,X_train,y_train,cv=10)
print("SVM Poly:",svm3_scores.mean())   


#dt max_depth 3,5,None crieterion we can take gini or entropy or min_samples_split=2 or 5 or 10
#  and use 10 folds

dt1=DecisionTreeClassifier(max_depth=3,min_samples_split=2)
dt1_scores=cross_val_score(dt1,X_train,y_train,cv=10)

dt2=DecisionTreeClassifier(max_depth=5,criterion='entropy')
dt2_scores=cross_val_score(dt2,X_train,y_train,cv=10)

dt3=DecisionTreeClassifier(max_depth=None)
dt3_scores=cross_val_score(dt3,X_train,y_train,cv=10)

#rf n_estimators 50,100,200 or max_depth= none 5 or 10 , max_features=sqrt , min_samples_leaf=1 or 2 or 4
# #and use 10 folds
rf=RandomForestClassifier(n_estimators=50,max_depth=None)
rf1_scores=cross_val_score(rf,X_train,y_train,cv=10)
rf2=RandomForestClassifier(n_estimators=100,max_depth=5)
rf2_scores=cross_val_score(rf2,X_train,y_train,cv=10)
rf3=RandomForestClassifier(n_estimators=200,max_depth=10)
rf3_scores=cross_val_score(rf3,X_train,y_train,cv=10)
print("RF 50:",rf1_scores.mean())
print("RF 100:",rf2_scores.mean())
print("RF 200:",rf3_scores.mean())  

best_model=rf3
best_model.fit(X_train,y_train)
pred_test=best_model.predict(X_test)
print("Best Model Test Accuracy:",accuracy_score(y_test,pred_test))



#REGULARIZATION - Ridge, Lasso, ElasticNet
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, r2_score

# Ridge Regression (L2 Regularization)
ridge1 = Ridge(alpha=0.1)
ridge1.fit(X_train, y_train)
pred_ridge1 = ridge1.predict(X_test)
print("Ridge (alpha=0.1) R2:", r2_score(y_test, pred_ridge1))

ridge2 = Ridge(alpha=1.0)
ridge2.fit(X_train, y_train)
pred_ridge2 = ridge2.predict(X_test)
print("Ridge (alpha=1.0) R2:", r2_score(y_test, pred_ridge2))

ridge3 = Ridge(alpha=10.0)
ridge3.fit(X_train, y_train)
pred_ridge3 = ridge3.predict(X_test)
print("Ridge (alpha=10.0) R2:", r2_score(y_test, pred_ridge3))

# Lasso Regression (L1 Regularization)
lasso1 = Lasso(alpha=0.1)
lasso1.fit(X_train, y_train)
pred_lasso1 = lasso1.predict(X_test)
print("Lasso (alpha=0.1) R2:", r2_score(y_test, pred_lasso1))

lasso2 = Lasso(alpha=1.0)
lasso2.fit(X_train, y_train)
pred_lasso2 = lasso2.predict(X_test)
print("Lasso (alpha=1.0) R2:", r2_score(y_test, pred_lasso2))

lasso3 = Lasso(alpha=10.0)
lasso3.fit(X_train, y_train)
pred_lasso3 = lasso3.predict(X_test)
print("Lasso (alpha=10.0) R2:", r2_score(y_test, pred_lasso3))
