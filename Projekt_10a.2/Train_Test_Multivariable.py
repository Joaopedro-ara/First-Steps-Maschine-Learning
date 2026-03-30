import pandas as pd
import numpy as np
import math
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
data=pd.read_excel("Bremsdaten_projekt10a_1.xlsx")
data["KMH_quadrat"] = data["KM/H"] ** 2
x=data[["Gewicht(Kg)","KM/H","Reifenalter(Monate)","KMH_quadrat"]]
y=data["Bremsweg(M)"]
x_train,x_test,y_train,y_test=train_test_split(
    x,y,test_size=0.3,random_state=42,shuffle=True)
print(f"X_trainingdaten {len(x_train)}")
print(f"X_testdaten {len(x_test)}")
print(f"Y_trainingdaten {len(y_train)}")
print(f"Y_testdaten {len(y_test)}")
print(f"x_train shape {x_train.shape}")
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
#mse
mse=mean_squared_error(y_test,y_pred)
mse_durschnitt=round(np.mean(mse),3)
r2=r2_score(y_test,y_pred)
rmse=math.sqrt(mse)
r2_durrchnitt=round(np.mean(r2),3)
b=model.coef_
a=model.intercept_
residuals=y_test-y_pred
relitive_error=np.abs(residuals/y_test)*100
print(f" Die steigerung ist {b}")
print(f" Achsenabschnitt isr {a:.3f} , wenn geweicht, Refenalter und kmh glerich 0 wäre ")
#print(f" die vorhesage ist: {y_pred}")
print(f"Das MSE ist: {mse_durschnitt:.3f}")
print(f" Das R2 ist {r2_durrchnitt:.3f}. sagt das 90,1% der Varainz abgedeckt wird, das Modell ist sehr gut ")
print(f" Rmse ist: {rmse:.3f}")
print("Min fehler ",residuals.min())
print("Max fehler",residuals.max())
print("Mittelwertfehler",residuals.mean())
print("Mittlerer relativer Fehler:", relitive_error.mean(), "%")
