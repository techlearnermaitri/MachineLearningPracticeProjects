import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score,f1_score, roc_curve, auc, classification_report

#1 Load Iris dataset and restrict to Class 0 & Class 1


iris = load_iris()
X = iris.data[iris.target != 2]
y = iris.target[iris.target != 2]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


#2 GridSearchCV


param_grid = {
    'n_estimators': [10, 50, 100],
    'max_depth': [1, 2, 5],
    'criterion': ['gini', 'entropy'],
    'min_samples_split': [10, 20, 30]
}

rf = RandomForestClassifier(random_state=42)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_


#3 

print("#3 Best Hyperparameters:")
print(grid_search.best_params_)
print()

#4 

plt.figure(figsize=(20, 10))
plot_tree(
    best_model.estimators_[0]
)
plt.title("First Decision Tree in Random Forest")
plt.show()

#5 


y_pred_rf = best_model.predict(X_test)
y_prob_rf = best_model.predict_proba(X_test)[:, 1]

fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
auc_rf = auc(fpr_rf, tpr_rf)

print("#5 Random Forest Classification Report:")
print(classification_report(y_test, y_pred_rf))
print("AUC Score:", auc_rf)
print()

plt.figure(figsize=(8, 6))
plt.plot(fpr_rf, tpr_rf)
plt.plot([0, 1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.show()

#6 Individual predictions from each tree (single sample)

sample = X_test[0].reshape(1, -1)

tree_predictions = [
    tree.predict(sample)[0]
    for tree in best_model.estimators_
]

print("#6 Individual Tree Predictions:")
print(tree_predictions)
print()


#7 

cv_scores = cross_val_score(best_model, X, y, cv=5)

print("#7 Cross-validation Scores:")
print(cv_scores)
print("Mean CV Score:", cv_scores.mean())
print()

#8 
unique, counts = np.unique(tree_predictions, return_counts=True)
vote_counts = unique, counts

print("#8 Majority Voting Count:")
print(vote_counts)
print()

#9 Decision Tree stump

stump = DecisionTreeClassifier(max_depth=1, random_state=42)

ada = AdaBoostClassifier(
    estimator=stump,
    n_estimators=50,
    random_state=42
)

ada.fit(X_train, y_train)

#10 

y_pred_ada = ada.predict(X_test)
y_prob_ada = ada.predict_proba(X_test)[:, 1]

fpr_ada, tpr_ada, _ = roc_curve(y_test, y_prob_ada)
auc_ada = auc(fpr_ada, tpr_ada)

print("#10 AdaBoost Classification Report:")
print(classification_report(y_test, y_pred_ada))
print("AUC Score:", auc_ada)
print()

plt.figure(figsize=(8, 6))
plt.plot(fpr_ada, tpr_ada)
plt.plot([0, 1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - AdaBoost")
plt.show()

#11 

estimators = [10, 20, 30, 50, 80, 100]
accuracies = []

for n in estimators:
    ada_temp = AdaBoostClassifier(
        estimator=stump,
        n_estimators=n,
        random_state=42
    )
    ada_temp.fit(X_train, y_train)
    acc = accuracy_score(y_test, ada_temp.predict(X_test))
    accuracies.append(acc)

plt.figure(figsize=(8, 6))
plt.plot(estimators, accuracies, marker='o')
plt.xlabel("Number of Estimators")
plt.ylabel("Accuracy")
plt.title("AdaBoost Accuracy vs Number of Estimators")
plt.show()

#12 Feature importance 

plt.figure(figsize=(8, 6))
plt.bar(iris.feature_names, ada.feature_importances_)
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.title("Feature Importance - AdaBoost")
plt.show()


#13


print("""
Random Forest:
- Uses bagging and feature randomness
- More robust to overfitting
- Harder to interpret due to many trees

AdaBoost:
- Combines weak learners sequentially
- Sensitive to noisy data
- Easier to interpret due to decision stumps

Conclusion:
- Both perform well on the binary Iris dataset
- Random Forest offers better stability
- AdaBoost provides clearer interpretability
""")
