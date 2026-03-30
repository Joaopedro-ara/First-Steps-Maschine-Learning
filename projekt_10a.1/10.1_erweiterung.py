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

print("\n Lineere regression vorbereiten ")
x_gewichte=np.array(x_Gewicht).reshape(-1,1)
y_bremswege=np.array(y_bremsweg)
print(f"Erste 3 datenpunkte {x_gewichte[:3]}")
#Linere regressionmodel
Regressionsgerade_jedeswert=[]
model=LinearRegression()
model.fit(x_gewichte,y_bremswege)
b=model.coef_[0]
a=model.intercept_
y_vorsagen=model.predict(x_gewichte)
for k in y_vorsagen:
    Regressionsgerade_jedeswert.append(round(float(k),3))


print("\n Steigerung ,Achsenabschnit und  die vorsage")
print(f"die steigerung ist: {b:.3f} ")
print(f"Der Achsenabschnit wo die gerade die y-Achse schneidt ist bei {a:.3f}")
print(f" Die Regressiongerade für jeden wert aus x ist:  : {Regressionsgerade_jedeswert}")
print("\n Residuen Berechnen")
residuen=y_bremswege-y_vorsagen
print(f"Jedes Einezlne Residium das heißt für jedes einezelneen unterscheid zwischen y-vorhersage y ist: {residuen}")

print("\n MSE Berechen , messen wie gut das Modell ist")
mse=mean_squared_error(y_bremswege,y_vorsagen)
print(f" Das MSE ist: {mse:.3f}")
print("\n R2 bestimmen: misst relative Erklärungskraft")
r2=r2_score(y_bremswege,y_vorsagen)
print(f"Bestimmungsmaß ist: {r2:.3f} ")

#Schritt 1 hier scatten wir die daten die wir haben(gewicht auf x und Bremswege in metter auf y
#plt.scatter(x_gewichte,y_bremswege,color="b",marker="x",alpha=0.9,label="Datenpunkte")
#Schritt 2 Jetzt regressiongerade(vorsagen) plotten x_gewichte gegen y:vorhersagen
#plt.plot(x_gewichte,y_vorsagen,color="r",linewidth=2,label="Regressiongerade(Vorhersage)")
#Schritt 3 vorhersage punkte scatten
#plt.scatter(x_gewichte,y_vorsagen,color="black",marker="o",label="Vorhersage-Punkte",s=20)
#plt.title("Der Zusamenhang zwischen Bremswege und Gewichte")
#plt.xlabel("Gewicht des Autos in Kg")
#plt.ylabel("Bremsweg in Mettern")
#plt.grid(True,linestyle='--',alpha=0.7)
#plt.legend()
#plt.show()

#Visualisierung mit zwei dieagrammen
# sharex=True sorgt dafür, dass beide die gleiche X-Achse (Gewicht) nutzen
fig,(ax1,ax2)=plt.subplots(2,1,figsize=(10,10),sharex=True)
#Obererr Plot : Regressiongerade
ax1.scatter(x_gewichte,y_bremswege,color="b",marker="x",alpha=0.9,label="Datenpunkte")
ax1.plot(x_gewichte,y_vorsagen,color="r",linewidth=2,label="Regressiongerade(Vorhersage)")
ax1.set_ylabel("Bremsweg in Mettern")
ax1.set_title("Linerer Regression: Gewicht vs Bremsweg")
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend()

#Untere Plot:Residuenplot-Plot,
ax2.scatter(x_gewichte,residuen, color="orange",marker="s",alpha=0.7,label="Resedienfehler")
ax2.axhline(y=0,color="black",linestyle="-",linewidth=1)
ax2.set_xlabel("Gewicht des Autos in Kg")
ax2.set_ylabel("Bremsweg in Mettern")
ax2.set_title("Residuen-plot, in wie weit liegen das prognostiertset wert tatsächlich von den y wert ab")
ax2.grid(True,linestyle="--",alpha=0.5)
ax2.legend()
plt.tight_layout()
plt.show()

