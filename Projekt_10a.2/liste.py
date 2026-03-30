import random
import pandas as pd
import os
import numpy as np
n=200
bremsweg=[]
Gewicht=np.random.randint(800,3000,size=n).tolist()
kmh=np.round(np.random.uniform(10.00,200.00,size=n),2).tolist()
Reifenalter=np.random.randint(0,56,size=n).tolist()
g=9.81
def reibung(Reifenalter):
    return max(0.1,0.9-Reifenalter*0.007)


for speed,gewicht,alter in zip(kmh,Gewicht,Reifenalter):
    v=speed/3.6
    mu=reibung(alter)
    s=(v**2)/(2*mu*g)
    bremsweg.append(round(s,3))
print(f"Gewichte: {Gewicht[:3]}")
print(f"kmh: {kmh [:3]}")
print(f"Refenalter: {Reifenalter [:3]}")
print(f"Bremsweg: {bremsweg[:3]}")

df_daten_a=pd.DataFrame({
    "Gewicht(Kg)":Gewicht,
    "KM/H":kmh,
    "Reifenalter(Monate)":Reifenalter,
    "Bremsweg(M)":bremsweg})

df_daten=df_daten_a[["Gewicht(Kg)","KM/H","Reifenalter(Monate)","Bremsweg(M)"]]
df_daten.to_excel("Bremsdaten_projekt10a_1.xlsx",index=False)
os.startfile("Bremsdaten_projekt10a_1.xlsx")
