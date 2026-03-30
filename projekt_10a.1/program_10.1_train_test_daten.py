import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
data=pd.read_csv("Bremsdaten.csv",sep=";")

x_Gewicht=data["Gewicht (Kg)"].values
y_bremsweg=data["Bremsweg (m)"].values
print(data.dtypes)

#x=x_Gewicht
#x=y_bremsweg
x_Gewicht =np.array(x_Gewicht).reshape(-1,1)
print(f" Erste daten {x_Gewicht[0:3]}")
x_train,x_test,y_train,y_test=train_test_split(
    x_Gewicht,
    y_bremsweg,
    test_size=0.3,
    random_state=42,
    shuffle=True
)
#print(f"x_traningsdaten:{len(x_train)}")
#print(f" X_testdaten: {len(x_test)}")
#print(f" x_train_daten: {x_train}")
#rint(f" x_ test daten: {x_test}")
#print(f" y_train_daten: {y_train}")
#print(f" y_ test daten: {y_test}")
# Modell aufstellen
model=LinearRegression()
#modell
model.fit(x_train,y_train)
#vorhersagen
y_train_pred=model.predict(x_train)
y_test_pred=model.predict(x_test)
#Mse scores
mse_scores=[]
mse=mean_squared_error(y_test,y_test_pred)
mse_scores.append(mse)
mse_durschintt=round(np.mean(mse_scores),3)
# R²
r2_scores=[]
r2=r2_score(y_test,y_test_pred)
r2_scores.append(r2)
r2_durschnit=round(np.mean(r2_scores),3)
#steigerungb und achsenabschitt
b=model.coef_[0] #gkleiche wie b=numerator/denominator
a=model.intercept_ #gleiche wie a=average_y -b*average_x

print(f"vorhersagen: {y_train_pred}")
print(f"vorsagen test: {y_test_pred}")
print(f"Das ist die durschnitliche quadratische abweichungen zwischen den werden was das Modell aussagt: {mse_durschintt}")
print(f" Der bestimheitsmaß ist: {r2_durschnit}")
print(f"steigerung von b: {b:2f}")
print(f" Achsenabschnitt a: {a:2f}")

# Plot: Trainingsdaten (blau), Testdaten (rot), Regressionslinie (schwarz)
# Plot: Trainingsdaten (blau), Testdaten (rot), Regressionslinie (schwarz)
plt.figure(figsize=(10,6))
plt.scatter(x_train, y_train, color='blue', label='Trainingsdaten', alpha=0.7)
plt.scatter(x_test, y_test, color='red', label='Testdaten', alpha=0.7)
plt.plot(x_test, y_test_pred, color='black', linewidth=2, label='Modellvorhersage')

plt.xlabel('Gewicht (kg)')
plt.ylabel('Bremsweg (m)')
plt.title(f'Bremsweg-Vorhersage (R² Test: {r2_durschnit:.3f})')
plt.legend()
plt.show()

# jetzt zwei sätze schritt 6:
#Obwohl der absolute Fehler (MSE) relativ groß ist, ist das R² sehr hoch.
#Dies zeigt, dass das Modell die Daten relativ zur Gesamtstreuung sehr gut erklärt, auch wenn einzelne Vorhersagen
#deutlich vom tatsächlichen Wert abweichen können.“


