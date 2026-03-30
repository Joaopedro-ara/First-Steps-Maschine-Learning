import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

#1 Daten
x=np.array([2,3,4,5,7,9]).reshape(-1,1)
y=[1,2,5,8,9,10]

#Vergleichen Verschiedne pollynomgrade
print("Wie wollen die Verscheide polynomgrade vergleichen.")

plt.figure(figsize=(15,10))

for i,degree in enumerate([1,2,3,4,5],1):
    plt.subplot(2,3,i)
    #polynom features:
    poly=PolynomialFeatures(degree=degree)
    X_poly=poly.fit_transform(x)
    #model
    model=LinearRegression()
    model.fit(X_poly,y)
    #vorhersage
    x_plott=np.linspace(1,10,100).reshape(-1,1)
    X_plot_polly=poly.transform(x_plott)
    y_plot=model.predict(X_plot_polly)

    #plot
    plt.scatter(x,y,color='blue')
    plt.plot(x_plott,y_plot,'r-')
    plt.title(f'Polynom Grad {degree}')
    plt.grid(True, alpha=0.3)

plt.legend()
plt.show()
