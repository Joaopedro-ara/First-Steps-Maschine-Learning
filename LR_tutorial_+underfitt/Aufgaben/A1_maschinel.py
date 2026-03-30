import matplotlib.pyplot as plt
x=[1,4,7,4,5.6,7.8,6,8,9,10]
y=[2,3,8,4.5,6.7,8.9,6,8.2,2.6,4.7]

# Mitellwert von x und y bestimmen
average_x=sum(x)/len(x)
average_y=sum(y)/len(y)

print(f" der mittelwert für x ist: {average_x}")
print(f" der mittelwert für y ist: {average_y}")

#steigerung berechnen + zwei smmeln veriablken einfügen
num=0 #zähler
deter=0 # nener
for xi,yi in zip(x,y):
    dx=xi-average_x # hier machen wir die direfezen zwischen xi Mittelwert von x
    dy=yi-average_y #differenf zwischen yi und mittelwert von y
    num+=(dx*dy) # hier beim zähler fügen  wir dx und dy
    deter+=(dx*dx) # zähler fürgen wir dx quadrat

b=num/deter
c=round(b,3)
#Achsenabaschnitt berechenen
a=average_y-b*average_x
a_1=round(a,3)
print(f" die steigerung der Linere regression ist: {c}")
print(f" Der Achsenabschnitt ist: {a_1}")
# Vorhersage
def predict(x_value):
    return a+b*x_value
print(f" die vorhersage für x=2 ist: {predict(2)}")

#R² , das R² R² sagt dir, wie gut die lineare Regression die Variationen in den Daten erklärt.
y_pred=[predict(xi) for xi in x] #vorhersagen für alle x werte
ss_res=sum((yi-ypi)**2 for yi,ypi in zip(y,y_pred)) # summer der fehrgraudrtate
ss_tod=sum((yi-average_y)**2 for yi in y) # gesamtvarianz von y
r2=1-(ss_res/ss_tod)
print(f"R² (Bestimmtheitsmaß) = {r2:.4f}")


# daten visualisieren
plt.scatter(x,y, color='blue', label="Datenpunkte")
plt.axhline(y=average_y,color='Green',linestyle='--',label='Mittelwert y')
plt.axvline(x=average_x,color='yellow',linestyle='--',label='Mittelwert x')
#regressiongerade plotten
x_line=range(min(x),max(x)+1) #x-werte für die gerade
y_line=[predict(xi) for xi in x_line] # y werte  mit der predict funktion
plt.plot(x_line,y_line,color='red',label='Regression gerade')
plt.xlabel('x: Progronostizierte werte')
plt.ylabel('y: Fehlerraten in echtzeit ')
plt.title("Fehlerraten progostnisert und echt ")
plt.legend()
plt.show()



