import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

#1 Daten
x=np.array([2,3,4,5,7,9]).reshape(-1,1)
y=[1,2,5,8,9,10]

#2 Polynom-features erstllen(idee x,x²,x³,...)
degree=3 # start mit grad 2(x und x²)
poly=PolynomialFeatures(degree=degree)
#tranformiere [2]->[1,2,4] (1= Bias,2=x,4=x²]
#tranformiere y wie vorher
X_poly=poly.fit_transform(x)
print("Bespiel-tranformation für x=2")
print(" vorher: [2]")
print(f"Nacher: {X_poly[0]}")

#3 Linere regression auf polynomielle Features.
model=LinearRegression()
model.fit(X_poly,y)

#4 Vorhersage
x_test=np.linspace(1,10,100).reshape(-1,1)
X_test_poly=poly.transform(x_test)
y_pred=model.predict(X_test_poly)

#5 visualisierung
plt.scatter(x,y,color="blue",label='Datenpunkte',s=100)
plt.plot(x_test,y_pred,"r-",label=f'Polynom Grad {degree}')
plt.ylabel('x: Stunden an arbeit')
plt.xlabel('y: Fehlerraten')
plt.title("fehleraten und Artbeitstunden mit scikit-learn")
plt.legend()
plt.show()
