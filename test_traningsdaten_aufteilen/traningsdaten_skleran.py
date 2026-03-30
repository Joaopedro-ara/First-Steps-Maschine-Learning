#Manuele aufteilung
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.model_selection import train_test_split

#tabelle daten
x = [1, 4, 7, 4, 5.6, 7.8, 6, 8, 9, 10]
y = [2, 3, 8, 4.5, 6.7, 8.9, 6, 8.2, 2.6, 4.7]
x=np.array(x).reshape(-1,1) #reshape macht es 2D ., ist notwendig für sklearn
y=np.array(y)
#Schritt 1 train_test_split verwenden  diese funktion macht:
#Mischt die daten,teilt in train/test , Erhält die beziehung zwischen x und y
x_train,x_test,y_train,y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42, # seed für reproduizeirbaere Ergebnisse
    shuffle=True  #Daten vor Autteilung mischen
)
print(f"Traningstaden {len(x_train)} Punkte")
print(f"Testdaten {len(x_test)} Punkte")
print(f" Tranings-Y:  {y_train}")
print(f" Testdaten-Y:  {y_test}")
print(f" Traning-X:  {x_train}")
print(f" Test-X:  {x_test}")






#Model tranieren und testen
model = LinearRegression() # Leeres Modell
model.fit(x_train,y_train) #  x und y soll das modell tranieren
# wert progniostisieren
y_train_pred=model.predict(x_train)
y_test_pred=model.predict(x_test)

#r²
train_score=r2_score(y_train,y_train_pred)
test_score=r2_score(y_test,y_test_pred)
print(f" Tranings R²: {train_score:3f}")
print(f" Test R²: {test_score:3f}")
print(f" Geradegleichung: y = {model.intercept_:3f}+{model.coef_[0]:3f} * x")

plt.scatter(x_train,y_train , color='blue', label="Traningsdaten", marker="o")
plt.scatter(x_test,y_test,color='red', label="Testdaten", marker="s")
x_line=np.linspace(x_train.min(),x_train.max(),100).reshape(-1,1)
y_line=model.predict(x_line)
plt.plot(x_line,y_line,color='orange',label="Geradegleichung",linewidth=2)
plt.xlabel("systemassitent")
plt.ylabel("Fehlerraten")
plt.title("Lineare Regression – Training/Test und Gerade")
plt.legend()
plt.grid(True)
plt.show()
