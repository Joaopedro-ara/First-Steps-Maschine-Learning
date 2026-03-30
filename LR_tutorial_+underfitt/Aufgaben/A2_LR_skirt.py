import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
x=[1,4,7,4,5.6,7.8,6,8,9,10,11,13,14,20,22,26,2.3]
y=[2,3,8,4.5,6.7,8.9,6,8.2,2.6,4.7,8.9,5,15,17.9,20.9,21.6,0.3]

x=np.array(x).reshape(-1,1) # hier machen wir die liste zu einen 2d vertikal
model=LinearRegression() # hier erzeugen wir ein leeres Model , das noch keine gelernte daten hat.
model.fit(x,y) #hier geben wir das modell mit x=fewaters y=zielwerte, lerade die beste gerade,achsabaschitt und steigerung

# Ergebnise extrahieren
x_average=np.mean(x) # Mittelwert von x
y_average=np.mean(y) #Mittelwert von Y
b=model.coef_[0] # gleiche b= numerator/determinator also (xi-xMittel)(yi-yMittel)/(xi-xMittel)²
a=model.intercept_ #  #gleiche wie a=average_y -b*average_
y_pred=model.predict(x) #vorhersagen
r2=r2_score(y,y_pred)


print(f" Mitelwert x: {x_average} , Mittelwert y : {y_average}")
print(f"steigerung von b: {b:.3f}")
print(f" Achsenabschnitt a: {a:.3f}")
print("R2: ",r2)

plt.scatter(x, y, label="Datenpunkte")
plt.plot(x, y_pred, label="Regression", linewidth=2)

plt.xlabel("x")
plt.ylabel("y")
plt.title(f"Lineare Regression (R² = {r2:.3f})")
plt.legend()
plt.show()