#Manuele aufteilung
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score

#tabelle daten
x = [1, 4, 7, 4, 5.6, 7.8, 6, 8, 9, 10]
y = [2, 3, 8, 4.5, 6.7, 8.9, 6, 8.2, 2.6, 4.7]

# in numpy arrays umwandeln
x=np.array(x).reshape(-1,1) #reshape macht es 2D ., ist notwendig für sklearn
y=np.array(y)
print(f" Gesamtdaten: {len(x)} Datenpunkte")
print(f" X-werte: {x.flatten()}")
print(f" Y-werte: {y}")

#manueleaufteiling methode1 (80% traningsdaten/20 % testdaten
# ist die einfachste Methode aber die beste
print("METHODE 1: MANUELLE AUFTEILUNG")
#schritt 1: bestimme den split-Index(80%der Daten)
split_index=int(round(len(x)*0.8,3))
print(f"Split-index {split_index} ( erste {split_index}  Punkte für Traning)")
#schrit2: Daten manuell aufteilen
#traning: erste 80% der daten
x_train_manual=x[:split_index]
y_train_manual=y[:split_index]
#test: letzer 20%der daten
x_test_manual=x[split_index:]
y_test_manual=y[split_index:]
print(f"\nTrainingsdaten ({len(x_train_manual)} Punkte):")
print(f"X_train: {x_train_manual.flatten()}")
print(f"Y_train: {y_train_manual}")

print(f"\nTestdaten ({len(x_test_manual)} Punkte):")
print(f"X_test: {x_test_manual.flatten()}")
print(f"Y_test: {y_test_manual}")
#schritt 3 Modell tranieren und testen
model=LinearRegression()
model.fit(x_train_manual,y_train_manual) # weil das hier unsere traningsdaten sind
#schritt 4 .vorhesagen treffen
y_train_pred=model.predict(x_train_manual)
y_test_pred=model.predict(x_test_manual)
#Schritt 5: Ergebnisse berechnen
train_score=model.score(x_train_manual,y_train_manual)
test_score=model.score(x_test_manual,y_test_manual)
print(f"Trainings-R²: {train_score:.3f}")
print(f"Test-R²:     {test_score:.3f}")
print(f"Geradengleichung: y = {model.intercept_:.3f} + {model.coef_[0]:.3f} * x")



