import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
x_data=[1,4,7,4,5.6,7.8,6,8,9,10,11,13,14,20,22,26,2.3]
y_data=[2,3,8,4.5,6.7,8.9,6,8.2,2.6,4.7,8.9,5,15,17.9,20.9,21.6,0.3]

x=np.array(x_data).reshape(-1,1)
y=np.array(y_data)
model=LinearRegression()
model.fit(x,y)
#Mittelwerte von x und y
print("\n Mittelwerte von y und x ")
x_average=np.mean(x)
y_average=np.mean(y)
print(f" Mittelwer von x ist : {x_average:.3f} , Mittelwert von y ist: {y_average:.3f}")
print()
Regressiongerade_werte=[]
b=model.coef_[0] #   hier berechnen wir b also die steigerung
a=model.intercept_ # hier berechnen wir den Achsenabschnitt wo die gerade die y-achse schneidet
y_vorhersage=model.predict(x) # hier wird die regressiongerade berechnet
for wert in y_vorhersage:
    Regressiongerade_werte.append(round(float(wert),3))


print("\n Steigerung ,Achsenabschnit und  die vorsage")
print(f"die steigerung ist: {b:.3f} ")
print(f"Der Achsenabschnit wo die gerade die y-Achse schneidt ist bei {a:.3f}")
print(f" Die Regressiongerade für jeden wert aus x ist:  : {Regressiongerade_werte}")

print("\n Residuen Berechne, Residuen ist ein fehker eine Einzelnes produktes heißt: Er misster den unterschied"
      "zwischen den wahren wert y und vom modell vorhergesagte  wert um zu bestimmen wie weit das modell in diesen  Punkt "
      "danenben liegt")
residuen=y-y_vorhersage
print(f"Wert für jeden einezelnen residuen: {residuen}")
print("\n MSe = Mean square Error, da will ich messen wie gut das Modell ist  ")
mse=mean_squared_error(y,y_vorhersage) #
r2=r2_score(y,y_vorhersage)
rmse=np.sqrt(mse)
print(f" Das MSe ist: {mse:.3f}")
print(f"Die Bestimheitsmaß ist: {r2:.3f}")
print(f" Der RMSE ist: {rmse:.3f}")