import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
data=pd.read_csv("Bremsdaten.csv",sep=";")

x_Gewicht=data["Gewicht (Kg)"].values
y_bremsweg=data["Bremsweg (m)"].values
print(data.dtypes)
x_Gewichte=np.array(x_Gewicht).reshape(-1,1)
print(f" Erste daten {x_Gewicht[0:3]}")
print(f"Der ersten ydaten Bremswege {y_bremsweg[0:3]}")
#Model Linera regession

model=LinearRegression()
model.fit(x_Gewichte,y_bremsweg) # welche daten das modell benutzen soll , hier lernt das Modell(um die gerade bestmöglich zu finden)
b_steigerung=model.coef_[0] # die steigerung der LR
a=model.intercept_ # Achsenabschnit(bias), den wert der vorhersagt wenn eingabwerte=0 sind/startwert
y_vorhersage=model.predict(x_Gewichte)# vorhersage eine neuses y_wertes

print("\n Linerares Regressions model")
print(f"Die steigerung des Models ist: {b_steigerung:.3f}")
print(f"Das Bias des Models ist:  {a:.3f}")
print(f" Die vorhersage des nächsten bremsweg ist: {y_vorhersage[:3].round(3)}")
print("\n Residuen Berechnen des Unterscheiddes,Zwsichen den wahren y wert und vorhergesagten Wert"
      "um zu bestimmen in wie weit das Modell in diesen punkt danenebn liegt")
residuen=y_bremsweg-y_vorhersage
print(f" Die ersten 3 varianz (Residum) {residuen[:3].round(3)}")
print("\n MSE Berechnen, das MSe misst wie gut das Modell ist, MSE=0 bedeutet"
      "das es ein perfektes perfektes Model.")
mse=mean_squared_error(y_bremsweg,y_vorhersage)
print(f"Das ist MSE(mean squarer Error sind: {mse.__round__(3)} ")

print("\n RMSE  ist Root Mean squared Error, zeigt an wie viel einheoiten  genau  in durschnitt daneben liegt")
RMSE=math.sqrt(mse)
print(f"Die Durschnitt  vorhersagenfehler für jeden datenpunkt von y1 bis yn beträgt: {RMSE.__round__(3)} ")
print("\n R² besagt wie gut ein Modell der Variation der Zielvarieblen erklärt"
      "das heißt wie gut das Modell der Muster der Daten erklären kann ")
r2=r2_score(y_bremsweg,y_vorhersage)
print(f"Das Modell kann den Muster der Datenn zu :{r2.__round__(3)} erklären ")

print("\n Adjustet R² beschreibt wie gut das modell ")
n=len(y_bremsweg)
p=1
adjust_r2=1-(1-r2)*(n-1)/(n-p-1)
print(adjust_r2)
print("\n Feature Scaling, bedeutet das man alle Eingangsvarialblen(features) auf eine skala bringt ")
scaler=StandardScaler()
X_Scaled=scaler.fit_transform(x_Gewichte)
# Neues Modell mit skalierten Daten
model_scaled = LinearRegression()
model_scaled.fit(X_Scaled, y_bremsweg)
#vergleich
print("Vergleich zischen steigerung  und steigerun skaliert ")
print(f"Skaliertes b:{model_scaled.coef_[0]:.3f} ")
print(f"Die steigerung des Models ist (unskaliert): {b_steigerung:.3f}")

