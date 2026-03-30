import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ============================================
# METHODE 3: AUFTEILUNG MIT SKLEARN (train_test_split)
# MIT VISUALISIERUNG
# ============================================

print("\n" + "="*60)
print("METHODE 3: AUFTEILUNG MIT SKLEARN (train_test_split)")
print("="*60)

# Originaldaten
x_original = [1, 4, 7, 4, 5.6, 7.8, 6, 8, 9, 10]
y_original = [2, 3, 8, 4.5, 6.7, 8.9, 6, 8.2, 2.6, 4.7]

# In NumPy Arrays umwandeln
x = np.array(x_original).reshape(-1, 1)
y = np.array(y_original)

print("Gesamtdatenpunkte:")
for i in range(len(x)):
    print(f"  Punkt {i+1}: x={x[i][0]:4.1f}, y={y[i]:4.1f}")

# ============================================
# VISUALISIERUNG 1: ALLE ORIGINALDATEN
# ============================================
plt.figure(figsize=(15, 10))

# Plot 1: Alle Originaldaten
plt.subplot(2, 3, 1)  # 2 Zeilen, 3 Spalten, Plot 1
plt.scatter(x, y, color='black', s=100, label='Alle Daten')
plt.title('1. Alle Originaldaten', fontsize=12, fontweight='bold')
plt.xlabel('X-Werte')
plt.ylabel('Y-Werte')
plt.grid(True, alpha=0.3)

# Punkte nummerieren
for i in range(len(x)):
    plt.text(x[i], y[i], f' {i+1}', fontsize=9, verticalalignment='center')

plt.legend()

# ============================================
# DATEN AUFTEILEN MIT train_test_split
# ============================================
x_train, x_test, y_train, y_test = train_test_split(
    x,                    # Features (X)
    y,                    # Labels (Y)
    test_size=0.2,        # 20% Testdaten
    random_state=42,      # Für reproduzierbare Ergebnisse
    shuffle=True          # Daten mischen vor Aufteilung
)

print(f"\nAufteilungsergebnis:")
print(f"  Trainingsdaten: {len(x_train)} Punkte (80%)")
print(f"  Testdaten:      {len(x_test)} Punkte (20%)")

# ============================================
# VISUALISIERUNG 2: TRAIN/TEST AUFTEILUNG
# ============================================
plt.subplot(2, 3, 2)  # Plot 2

# Trainingsdaten plotten (blau)
plt.scatter(x_train, y_train, color='blue', s=100, label='Trainingsdaten', alpha=0.7)

# Testdaten plotten (rot)
plt.scatter(x_test, y_test, color='red', s=150, label='Testdaten', marker='s', alpha=0.7)

plt.title('2. Train/Test Aufteilung', fontsize=12, fontweight='bold')
plt.xlabel('X-Werte')
plt.ylabel('Y-Werte')
plt.grid(True, alpha=0.3)

# Punkte nummerieren
for i, (xi, yi) in enumerate(zip(x_train, y_train)):
    idx = np.where((x == xi) & (y == yi))[0][0] + 1
    plt.text(xi, yi, f' {idx}', fontsize=9, verticalalignment='center', color='blue')

for i, (xi, yi) in enumerate(zip(x_test, y_test)):
    idx = np.where((x == xi) & (y == yi))[0][0] + 1
    plt.text(xi, yi, f' {idx}', fontsize=9, verticalalignment='center', color='red')

plt.legend()

# ============================================
# MODELL TRAINIEREN
# ============================================
model = LinearRegression()
model.fit(x_train, y_train)  # WICHTIG: Nur mit Trainingsdaten trainieren!

# Vorhersagen machen
y_train_pred = model.predict(x_train)
y_test_pred = model.predict(x_test)

# Ergebnisse berechnen
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"\nTrainings-Ergebnisse:")
print(f"  Gleichung: y = {model.intercept_:.3f} + {model.coef_[0]:.3f} * x")
print(f"  R²-Score:  {train_r2:.3f}")

print(f"\nTest-Ergebnisse:")
print(f"  R²-Score:  {test_r2:.3f}")

# ============================================
# VISUALISIERUNG 3: MODELL NUR MIT TRAININGSDATEN
# ============================================
plt.subplot(2, 3, 3)  # Plot 3

# Trainingsdaten plotten
plt.scatter(x_train, y_train, color='blue', s=100, label='Trainingsdaten', alpha=0.7)

# Regressionsgerade berechnen und plotten
x_line = np.linspace(min(x), max(x), 100).reshape(-1, 1)
y_line = model.predict(x_line)
plt.plot(x_line, y_line, 'r-', linewidth=2, label='Regressionsgerade')

plt.title(f'3. Modell trainiert\n(Train-R² = {train_r2:.3f})', fontsize=12, fontweight='bold')
plt.xlabel('X-Werte')
plt.ylabel('Y-Werte')
plt.grid(True, alpha=0.3)
plt.legend()

# ============================================
# VISUALISIERUNG 4: MODELL AUF TESTDATEN ANWENDEN
# ============================================
plt.subplot(2, 3, 4)  # Plot 4

# Testdaten plotten
plt.scatter(x_test, y_test, color='red', s=150, label='Testdaten (echt)', marker='s', alpha=0.7)

# Vorhersagen für Testdaten plotten
plt.scatter(x_test, y_test_pred, color='orange', s=100, label='Vorhersagen', marker='x')

# Dieselbe Regressionsgerade (bereits trainiert)
plt.plot(x_line, y_line, 'r-', linewidth=2, label='Regressionsgerade')

# Fehlerlinien zeigen (Residuen)
for xi, yi_true, yi_pred in zip(x_test, y_test, y_test_pred):
    plt.plot([xi, xi], [yi_true, yi_pred], 'g--', alpha=0.5)

plt.title(f'4. Auf Testdaten anwenden\n(Test-R² = {test_r2:.3f})', fontsize=12, fontweight='bold')
plt.xlabel('X-Werte')
plt.ylabel('Y-Werte')
plt.grid(True, alpha=0.3)
plt.legend()

# ============================================
# VISUALISIERUNG 5: VERGLEICH ALLER VORHERSAGEN
# ============================================
plt.subplot(2, 3, 5)  # Plot 5

# Alle Daten plotten
plt.scatter(x_train, y_train, color='blue', s=80, label='Trainingsdaten', alpha=0.6)
plt.scatter(x_test, y_test, color='red', s=100, label='Testdaten (echt)', marker='s', alpha=0.6)
plt.scatter(x_test, y_test_pred, color='orange', s=100, label='Test-Vorhersagen', marker='x')

# Regressionsgerade
plt.plot(x_line, y_line, 'r-', linewidth=2, label='Regressionsgerade')

# Vorhersagen für Trainingsdaten
plt.scatter(x_train, y_train_pred, color='lightblue', s=60, label='Train-Vorhersagen', alpha=0.6)

plt.title('5. Alle Vorhersagen im Vergleich', fontsize=12, fontweight='bold')
plt.xlabel('X-Werte')
plt.ylabel('Y-Werte')
plt.grid(True, alpha=0.3)
plt.legend()

# ============================================
# VISUALISIERUNG 6: PERFORMANCE-VERGLEICH
# ============================================
plt.subplot(2, 3, 6)  # Plot 6

# Balkendiagramm für R²-Scores
labels = ['Trainings-R²', 'Test-R²']
scores = [train_r2, test_r2]
colors = ['blue', 'red']

bars = plt.bar(labels, scores, color=colors, alpha=0.7)
plt.title('6. Performance-Vergleich', fontsize=12, fontweight='bold')
plt.ylabel('R²-Score')
plt.ylim(0, 1 if max(scores) > 0 else min(scores) - 0.1)

# Werte auf die Balken schreiben
for bar, score in zip(bars, scores):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
             f'{score:.3f}', ha='center', va='bottom', fontsize=11)

plt.grid(True, alpha=0.3, axis='y')

# ============================================
# GESAMTAUSGABE
# ============================================
plt.suptitle('Train/Test Split Visualisierung mit sklearn', fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()

# ============================================
# DETAILLIERTE KONSOLENAUSGABE
# ============================================
print("\n" + "="*60)
print("DETAILLIERTE AUSWERTUNG")
print("="*60)

print("\nTRAININGSDATEN:")
for i in range(len(x_train)):
    idx = np.where((x == x_train[i]) & (y == y_train[i]))[0][0] + 1
    print(f"  Punkt {idx}: x={x_train[i][0]:4.1f}, y={y_train[i]:4.2f}, "
          f"ŷ={y_train_pred[i]:4.2f}, Fehler={y_train[i] - y_train_pred[i]:6.3f}")

print("\nTESTDATEN:")
for i in range(len(x_test)):
    idx = np.where((x == x_test[i]) & (y == y_test[i]))[0][0] + 1
    print(f"  Punkt {idx}: x={x_test[i][0]:4.1f}, y={y_test[i]:4.2f}, "
          f"ŷ={y_test_pred[i]:4.2f}, Fehler={y_test[i] - y_test_pred[i]:6.3f}")

print("\n" + "-"*60)
print("ZUSAMMENFASSUNG:")
print("-"*60)
print(f"Trainingspunkte: {len(x_train)} ({len(x_train)/len(x)*100:.0f}%)")
print(f"Testpunkte:      {len(x_test)} ({len(x_test)/len(x)*100:.0f}%)")
print(f"Train-R²:        {train_r2:.3f}")
print(f"Test-R²:         {test_r2:.3f}")
print(f"Differenz:       {abs(train_r2 - test_r2):.3f}")

# Analyse der Ergebnisse
if test_r2 > train_r2:
    print("\nHINWEIS: Test-R² > Train-R² → Gute Generalisierung oder Glück!")
elif train_r2 - test_r2 > 0.1:
    print("\nWARNUNG: Großer Unterschied → Mögliches Overfitting!")
else:
    print("\nERFOLG: Kleiner Unterschied → Gute Generalisierung!")