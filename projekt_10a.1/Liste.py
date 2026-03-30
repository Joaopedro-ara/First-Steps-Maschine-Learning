import random
import pandas as pd
import numpy as np
import os

n=80
bremsweg=[]
gewicht=np.random.randint(800,3000,size=n).tolist()
for k in gewicht:
    brems=0.02*k+random.uniform(-5,5)
    bremsweg.append(round(brems,3))


df_daten=pd.DataFrame ({
    "Gewicht (Kg)":gewicht,
    "Bremsweg (m)":bremsweg
})
print(df_daten)
df_daten=df_daten[["Gewicht (Kg)","Bremsweg (m)"]]
df_daten.to_csv("Bremsdaten.csv",sep=";", index=False)
os.startfile("Bremsdaten.csv")
