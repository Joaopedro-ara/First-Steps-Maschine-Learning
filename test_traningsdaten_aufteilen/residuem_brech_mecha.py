import numpy as np
from sklearn.linear_model import LinearRegression
x_data=[1,4,7,4,5.6,7.8,6,8,9,10,11,13,14,20,22,26,2.3]
y_data=[2,3,8,4.5,6.7,8.9,6,8.2,2.6,4.7,8.9,5,15,17.9,20.9,21.6,0.3]

# punkt 1 Daten vorbeireten 2 d und dazu noch Mittelwerte berechnen
# daten vorbereiten:
x=np.array(x_data).reshape(-1,1)
y=np.array(y_data)
print(f" X datenpunkte {len(x)}")
print(f" Y Datenpunkte {len(y)}")
# hier für wir den Mittelwert von x und y ein
x_average=np.mean(x)
y_average=np.mean(y)
print(f" der Mittelwert von x ist {x_average:.3f}")
print(f" der Mittelwert von y ist {y_average:.3f}")

# punkt 2  Steigerung von b(beta) brechenen
# formel: b (xi-x_average)(yi-y_average)/(xi-x_average)²

numerator=0
denomitator=0

for k in range(len(x)):
    xi=x[k][0]
    yi=y[k]
    numerator+=(xi-x_average)*(yi-y_average)
    denomitator +=(xi-x_average)**2

b=numerator/denomitator
print(f"/n steigerung berechnen")
print(f" die steigetrung ist : {b:.3f}")

#schritt 3 Achsenabschnitt a brechnen a=Y_average-b*x_average
print("\nAchsenabschnitt berechnen")

a=y_average-b*x_average
print(f" der Achsneabschnitt ist {a:.3f}")

# Residuen berechnen
# schritt 1 berechenen der vorhergesagten werte.
# formel= yi=a +b*x
print(f" \n Vorhersagen brechenen  berechnen")
y_predict=[]


for i in range(len(x)):
    x_werte=x[i][0]
    y_i=a+b*x_werte
    y_predict.append(round(float(y_i),3))
print(f" das ist die  vorhesagen liste: ", y_predict)


print("\nResedien berechnen")
resediuen=[]
for d in range(len(y)):
    residium=y[d]-y_predict[d]
    resediuen.append(round(float(residium),3))
print(f" das ist das residuem für jedes einzelne wert: ",resediuen)
prüfung_0=sum(resediuen)
print(f"prüfung ob die Residuen summe  0 ergibt: {prüfung_0:.3f}")

print("\n MSSE  berechen sum of squad Errors")
n=len(resediuen)
mse_sum=0
for r in resediuen:
    mse_sum+=r**2
    mse=mse_sum/n
print(f"MSE: ",round(mse,2))


