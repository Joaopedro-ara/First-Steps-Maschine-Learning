import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error,r2_score
x = [1, 4, 7, 4, 5.6, 7.8, 6, 8, 9, 10]
y = [2, 3, 8, 4.5, 6.7, 8.9, 6, 8.2, 2.6, 4.7]
x=np.array(x).reshape(-1,1)
y=np.array(y)

#k-fold objekt erzeugen
k=3
kf=KFold(n_splits=k,shuffle=True,random_state=42) #
#
mse_scores=[] # Liste wo später all fehler aller fold gespeichert werden
r2_scores=[]
#k-fold schleife
for train_index,test_index in kf.split(x):
    # aufteilen der daten anahnd der Index Listen
    X_train=x[train_index]
    X_test=x[test_index]
    Y_train=y[train_index]
    Y_test=y[test_index]
    #Modell aufstellen
    model=LinearRegression()
    # Modell tranieren
    model.fit(X_train,Y_train)
    #vorhersagen
    y_pred=model.predict(X_test)
    #metriken r2 und mse
    r2=r2_score(Y_test,y_pred)
    r2_scores.append(r2)
    r2_durch=round(np.mean(r2_scores),3)
    mse=mean_squared_error(Y_test,y_pred)
    mse_scores.append(mse)
    mse_scores_durchschnitt= round(np.mean(mse_scores),3)

print("Traningsindex: ",train_index)
print("Test Index: ",test_index)
print("x-Test: ",X_train)
print("Y_pred: ",y_pred)
print("Y test:",Y_test)
print("Fold-MSE",mse_scores)
print("Durschnitt von  MSE: ", mse_scores_durchschnitt)
print("R2 score: ",r2_scores)
print("R2 Durchnitt",r2_durch)



