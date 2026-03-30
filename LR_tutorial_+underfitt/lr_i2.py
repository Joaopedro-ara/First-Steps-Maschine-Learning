import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy import  stats
#1 daten bleiben erstmal gleich
x=[2,3,4,5,7,9]
y=[1,2,5,8,9,10]
#2 Scikit-learn regression(Ersatz für die Schleifen-Berechnung)
x= np.array(x).reshape(-1,1) #für scikit-learn:2D-Arraya, ändert die forma aber verändert die werte nicht
model=LinearRegression() # erzeugung eine leeres Model, noch keine gerlnte werte, wie ein leeres blatt papier
model.fit(x,y)# jetzt lernt das modell x0 eingabedaten(features),y=zielwerte(labels), learnt die beste Gerade es bestimmt steigerung,y acsehen schnitt ounkt

#3 Ergebnisse extrahieren.

average_x=np.mean(x)  # gleiche wie:  average_x=sum(x)/len(x)
average_y=Y=np.mean(y)  #gleiche wie:  average_x=sum(y)/len(y)
b=model.coef_[0] #gkleiche wie b=numerator/denominator
a=model.intercept_ #gleiche wie a=average_y -b*average_x

print(f" Mitelwert x: {average_x} , Mittelwert y : {average_y}")
print(f"steigerung von b: {b}")
print(f" Achsenabschnitt a: {a}")

#4 Vorhesage-Funktion(wie die predict funktion)

def predict(x_value):
    return model.predict([[x_value]])[0] # gleich wie return a+b*x_value
print(f" vorhesage für x=2: {predict(2)}")

#5 Visualisierung
plt.scatter(x,y,color="blue", label="datenpunkte")
plt.axhline(y=average_y,color="Green",linestyle="--",label="Mittelwert y")
plt.axvline(x=average_x,color="yellow",linestyle="--",label="Mittelwert x")

#6 regressionsgerade
x_line=range(int(np.min(x)), int(np.max(x))+1)
y_line=[predict(xi) for xi in x_line] #gleichzusetzen wie a+b*xi
plt.plot(x_line,y_line,color='red',label='Regressionsgerade')
# Diagram schönigen
plt.xlabel('x: Stunden an arbeit')
plt.xlabel('y: Fehlerraten')
plt.title("fehleraten und Artbeitstunden mit scikit-learn")
plt.legend()
plt.show()
