import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
#credit score datasets and use naives bayes to classify defaulter or not
#use two feature combinations and find which feature combination is giving you higher accuracy 
#plot the data points (selected best features) and based on their classes color them

data=pd.read_csv('/Users/maitridushyantmore/Desktop/atlas/Machine Learning/credit_data.csv')
print(data.head())

#model1
#with features income and age
features1=data[["income","age"]]
target=data.default


print(features1.corr())

feature_train1, feature_test1, target_train1, target_test1 = train_test_split(features1, target, test_size=0.3, random_state=42) 

#model1
model1=  GaussianNB()
model1.fit(feature_train1,target_train1)
y_pred1=model1.predict(feature_test1)
accuracy_score1=accuracy_score(target_test1,y_pred1)
confusion_matrix1=confusion_matrix(target_test1,y_pred1)
print("Accuracy with all features:", accuracy_score1)
print("confusion matrix " , confusion_matrix1)



#model2
#model with features income and loan
features2=data[["income","loan"]]
target=data.default

model2=  GaussianNB()
model2.fit(feature_train1,target_train1)
y_pred2=model2.predict(feature_test1)
accuracy_score2=accuracy_score(target_test1,y_pred2)
confusion_matrix2=confusion_matrix(target_test1 ,y_pred2)
print("Accuracy with all features:", accuracy_score2)
print("confusion matrix " , confusion_matrix2)


#model 3 
#model with features age and loan
features3=data[["age","loan"]]
target=data.default

feature_train3, feature_test3, target_train3, target_test3 = train_test_split(features3, target, test_size=0.3, random_state=42)    
model3=  GaussianNB()
model3.fit(feature_train3,target_train3)
y_pred3=model3.predict(feature_test3)
accuracy_score3=accuracy_score(target_test3,y_pred3)
confusion_matrix3=confusion_matrix(target_test3 ,y_pred3)
print("Accuracy with all features:", accuracy_score3)
print("confusion matrix " , confusion_matrix3)  





print("accuracy 1:", accuracy_score1)
print("accuracy 2:", accuracy_score2)
print("accuracy 3:", accuracy_score3)
#----------------------------------------
#credit score datasets and use naives bayes to classify defaulter or not
#use two feature combinations and find which feature combination is giving you higher accuracy 
#plot the data points (selected best features) and based on their classes color them
#using forloop



import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


data=pd.read_csv('/content/credit_data.csv')
print(data.head())

all_features=data[["income", "age", "loan" , "LTI"]]
target=data.default
accuracy_scores = {}

for i in range(len(all_features.columns)):
    for j in range(i + 1, len(all_features.columns)):

        f1 = all_features.columns[i]
        f2 = all_features.columns[j]

        X = data[[f1, f2]]
        y = target

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = GaussianNB()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        key = f1 + " & " + f2
        accuracy_scores[key] = acc

        print("Features:", key)
        print("Accuracy:", acc)
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

best_features = max(accuracy_scores, key=accuracy_scores.get)
print("\nBest Feature Combination:", best_features)
print("Best Accuracy:", accuracy_scores[best_features])