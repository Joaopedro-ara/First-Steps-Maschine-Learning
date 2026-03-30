# k-Fold-Cross validation
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
data=pd.read_csv("Bremsdaten.csv",sep=";")

x_Gewicht=data["Gewicht (Kg)"].values
y_bremsweg=data["Bremsweg (m)"].values
print(data.dtypes)

print("\n Lineere regression vorbereiten ")
x_gewichte=np.array(x_Gewicht).reshape(-1,1)
y_bremswege=np.array(y_bremsweg)
print(f"Erste 3 datenpunkte {x_gewichte[:3]}")

#k-fold-Objekt erzeugen
# stellen wir den k=5 fest wir wollen 5 folds
k=5
kf=KFold(n_splits=k,shuffle=True,random_state=42)
mse_scores=[]
r2_scores=[]
print("Test scores")
for train_index,test_index in kf.split(x_gewichte):
    X_Train=x_gewichte[train_index]
    X_Test=x_gewichte[test_index]
    Y_train=y_bremswege[train_index]
    Y_Test=y_bremswege[test_index]


    #Model aufstellen
    model=LinearRegression()
    #Model Tranieren
    model.fit(X_Train,Y_train)
    #vorhersagen
    Y_vorhersage=model.predict(X_Test)
    #R2 metriken
    r2=r2_score(Y_Test,Y_vorhersage)
    r2_scores.append(r2)
    r2_durchnitt=round(np.mean(r2_scores),2)
    mse=mean_squared_error(Y_Test,Y_vorhersage)
    mse_scores.append(mse)
    mse_durchnitt=round(np.mean(mse_scores),2)

print("Traningsindex: ",train_index)
print("Testindex: ",test_index)
print("\n MSE für jedes Tabele für jedes einezelne error und mse  Durschnit")
print("MSE Tabelle für jeden MSe einzeln ",mse_scores)
print("Durschnitt von MSE ist:",mse_durchnitt)
print("\n R2 scores")
print("Der R2 scores für jede einzelnen wert ist: ",r2_scores)
print("Durschnitt des R2 scores ist:",r2_durchnitt)
