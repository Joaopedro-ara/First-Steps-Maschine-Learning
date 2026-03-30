import pandas as pd
import numpy as np
import math
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
data=pd.read_excel("Bremsdaten_projekt10a_1.xlsx")
x_Gewicht=data["Gewicht(Kg)"].values
k_kmh=data["KM/H"].values
R_Refeinalter=data["Reifenalter(Monate)"].values
Y_bremsweg=data["Bremsweg(M)"].values
x_Gewichte=np.array(x_Gewicht).reshape(-1,1)
# erstmal mit x gewicht auf 2 d bringen mit reshape
print(f" Die Ersten Daten von den Gewicht {x_Gewichte[:3]}")
x_train,x_test,y_train,y_test=train_test_split(
    x_Gewichte,
    Y_bremsweg,
    test_size=0.3,
    random_state=42,
    shuffle=True
)
print(f"x_traningsdaten {len(x_train)}")
print(f"X_testsdaten {len(x_test)}")
print(f"y_traningsdaten {len(y_train)}")
print(f"y_testsdaten {len(y_test)}")
print("Tranings set shape",x_train.shape,y_train.shape)
print("Testdaten shape ",x_test.shape,y_test.shape)
print("\n Lineare  regression")
model=LinearRegression()
model.fit(x_train,y_train)
y_train_pred=model.predict(x_train)
Y_test_pred=model.predict(x_test)
#mse_scores=[]
mse=mean_squared_error(y_test,Y_test_pred)
#mse_scores.append(mse)
mse_durschnitt=round(np.mean(mse),3)
#r2_scores=[]
r2=r2_score(y_test,Y_test_pred)
#r2_scores.append(r2)
r2_durrchnitt=round(np.mean(r2),3)
b=model.coef_[0]
a=model.intercept_
#rmse_scares=[]
rmse=math.sqrt(mse)
#rmse_scares.append(rmse)
rmse_durschnitt=round(np.mean(rmse),2)
print(f" Die steigerung ist {b:.3f}")
print(f"Aschenabschnitt ist {a:.3f}")
print(f" Die voirhersagen ist {Y_test_pred}")
print(f"Das MSE ist: {mse_durschnitt:.3f}")
print(f" Das R2 ist {r2_durrchnitt:.3f}")
print(f" Rmse ist: {rmse_durschnitt}")