import matplotlib.pyplot as plt
x=[2,3,4,5,7,9]
y=[1,2,5,8,9,10]

# hier rechnen wir den mittelwert aus.
average_x=sum(x)/len(x)
average_y=sum(y)/len(y)
print(average_x)
print(average_y)
# steigerung ausrechenen
#einfügen zwei sammelvariablen
numerator=0 #zäler
denominator=0
#schleife um durch beiden listen zu gehen
for xi,yi in zip(x,y): # gehe gleichzeitig durch jedes Element von x und y
    dx=xi-average_x #Abstand vom aktuellen x-wert zum Mittelwert x
    dy=yi-average_y # abstand von  akttuelen y-werr zum Mittelwert
    numerator=numerator+(dx*dy) # zähler+=Produkt der abstände
    denominator=denominator+(dx*dx) # nenner+=quadrat des x-abstands
b=numerator/denominator
print(b)
a=average_y-b*average_x
print(a)

def predict(x_value0):
    return a+b*x_value0
print(predict(2))

# Datenpunkte plotten
plt.scatter(x,y, color='blue', label='datenpunkte')
# Mittelwert als linien anzeigen:
plt.axhline(y=average_y,color='Green',linestyle='--',label='Mittelwert y') #axhline → horizontale Linie bei y-Mittelwert
plt.axvline(x=average_x,color='yellow',linestyle='--',label='Mittelwert x')#axvline → vertikale Linie bei x-Mittelwertx
# Regressiongerade plotten:
x_line=range(min(x),max(x)+1) #x-werte für die gerade
y_line=[predict(xi) for xi in x_line] # y werte  mit der predict funktion
plt.plot(x_line,y_line,color='red',label='Regression gerade')
plt.xlabel(' x:Stunden an Arbeit')
plt.ylabel('y: Fehlerraten')
plt.title("Fehlerraten und arbeitsstunden")
plt.legend()
plt.show()