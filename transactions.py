import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("transactions.csv", parse_dates=["transaction_time"])

amount = df["amount"].dropna()
z_scores = np.abs(stats.zscore(amount))
z_outliers = amount[z_scores > 3]

Q1 = amount.quantile(0.25)
Q3 = amount.quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
iqr_outliers = amount[(amount < lower) | (amount > upper)]

print("Z-score outliers:", len(z_outliers))
print("IQR outliers:", len(iqr_outliers))

df_model = df.copy()
cat = ["channel","merchant_category","country","bin_country"]
for c in cat:
    d = pd.get_dummies(df_model[c], prefix=c)
    df_model = pd.concat([df_model, d], axis=1)

df_model = df_model.drop(columns=["transaction_id","user_id","transaction_time"])

y = df_model["is_fraud"].astype(int)
X = df_model.drop(columns=["is_fraud"])

imp = SimpleImputer(strategy="median")
X = pd.DataFrame(imp.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

min_class = max(2, y_train.value_counts().min())
n_splits = min(10, min_class)
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

svm_params = [
    {"C":0.1,"kernel":"rbf","gamma":"scale"},
    {"C":1.0,"kernel":"rbf","gamma":"scale"},
    {"C":5.0,"kernel":"rbf","gamma":"auto"}
]

dt_params = [
    {"max_depth":5,"min_samples_split":10},
    {"max_depth":10,"min_samples_split":5},
    {"max_depth":None,"min_samples_split":2}
]

rf_params = [
    {"n_estimators":50,"max_depth":5},
    {"n_estimators":100,"max_depth":10},
    {"n_estimators":200,"max_depth":None}
]

svm_results = []
dt_results = []
rf_results = []

for i,p in enumerate(svm_params):
    accs = []
    fold = 1
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]
        model = make_pipeline(StandardScaler(), SVC(C=p["C"], kernel=p["kernel"], gamma=p["gamma"], random_state=42))
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        accs.append(acc)
        print("SVM combo", i+1, "fold", fold, "acc:", acc)
        fold += 1
    svm_results.append((p, np.mean(accs)))

for i,p in enumerate(dt_params):
    accs = []
    fold = 1
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]
        model = DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_split=p["min_samples_split"], random_state=42)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        accs.append(acc)
        print("DT combo", i+1, "fold", fold, "acc:", acc)
        fold += 1
    dt_results.append((p, np.mean(accs)))

for i,p in enumerate(rf_params):
    accs = []
    fold = 1
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]
        model = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], random_state=42)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        accs.append(acc)
        print("RF combo", i+1, "fold", fold, "acc:", acc)
        fold += 1
    rf_results.append((p, np.mean(accs)))

best_svm = max(svm_results, key=lambda x: x[1])
best_dt = max(dt_results, key=lambda x: x[1])
best_rf = max(rf_results, key=lambda x: x[1])

print("Best SVM params:", best_svm)
print("Best DT params:", best_dt)
print("Best RF params:", best_rf)

svm = make_pipeline(StandardScaler(), SVC(**best_svm[0], random_state=42))
svm.fit(X_train, y_train)
svm_acc = accuracy_score(y_test, svm.predict(X_test))

dt = DecisionTreeClassifier(**best_dt[0], random_state=42)
dt.fit(X_train, y_train)
dt_acc = accuracy_score(y_test, dt.predict(X_test))

rf = RandomForestClassifier(**best_rf[0], random_state=42)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))

print("SVM test acc:", svm_acc)
print("DT test acc:", dt_acc)
print("RF test acc:", rf_acc)

best_model = max({"SVM":svm_acc,"DT":dt_acc,"RF":rf_acc}, key={"SVM":svm_acc,"DT":dt_acc,"RF":rf_acc}.get)
worst_model = min({"SVM":svm_acc,"DT":dt_acc,"RF":rf_acc}, key={"SVM":svm_acc,"DT":dt_acc,"RF":rf_acc}.get)

print("Best model:", best_model)
print("Worst model:", worst_model)

if "channel" in df.columns:
    print(df[df["is_fraud"]==1]["channel"].value_counts())
