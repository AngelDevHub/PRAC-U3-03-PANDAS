# =============================================================================
# PRÁCTICA: PRAC-U3-03-PANDAS
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# =====================================================================
# FASE 3.1 - Configuración de la semilla y parámetros globales
# =====================================================================
SEMILLA = 2026
np.random.seed(SEMILLA)

n = 600                # Número total de muestras
pct_normal = 0.92      # 92% Clase 0 (Operación Normal)
pct_critica = 0.08     # 8%  Clase 1 (Falla Inminente del Rodamiento)
tasa_error = 0.14      # 14% de error de predicción aleatorio

print("=" * 65)
print(" PRAC-U3-03-PANDAS | Detección de Fallas en Motores Industriales")
print("=" * 65)

# =====================================================================
# FASE 3.2 - Generación del dataset sintético desbalanceado
# =====================================================================
# Número de muestras por clase
n_normal  = int(n * pct_normal)   # ~552
n_critica = n - n_normal          # ~48

print(f"\n[FASE 3.2] Generación del dataset sintético")
print(f"  Total de muestras    : {n}")
print(f"  Clase 0 (Normal)     : {n_normal} ({n_normal/n*100:.1f}%)")
print(f"  Clase 1 (Crítica)    : {n_critica} ({n_critica/n*100:.1f}%)")

# --- Generar la variable Clase_Real ---
# Vector con 92% de 0s y 8% de 1s
Clase_Real = np.array([0] * n_normal + [1] * n_critica)

# --- Generar las métricas sensoriales ---
# Metrica_Temp: Temperatura del rodamiento (°C)
#   - Normal:  media ~65°C, desv. est. ~8°C
#   - Crítica: media ~105°C, desv. est. ~12°C
Metrica_Temp = np.where(
    Clase_Real == 0,
    np.random.normal(loc=65, scale=8, size=n),    # Operación normal
    np.random.normal(loc=105, scale=12, size=n)   # Falla inminente
)

# Metrica_Vibracion: Vibración RMS del cojinete (mm/s)
#   - Normal:  media ~2.5 mm/s, desv. est. ~0.8
#   - Crítica: media ~9.0 mm/s, desv. est. ~2.0
Metrica_Vibracion = np.where(
    Clase_Real == 0,
    np.random.normal(loc=2.5, scale=0.8, size=n),  # Operación normal
    np.random.normal(loc=9.0, scale=2.0, size=n)    # Falla inminente
)

# =====================================================================
# FASE 3.3 - Construcción del DataFrame con Pandas
# =====================================================================
df = pd.DataFrame({
    'Metrica_Temp':      np.round(Metrica_Temp, 2),
    'Metrica_Vibracion': np.round(Metrica_Vibracion, 2),
    'Clase_Real':        Clase_Real
})

print(f"\n[FASE 3.3] Primeras 5 filas del DataFrame:")
print(df.head().to_string(index=True))

# =====================================================================
# FASE 3.4 - Simulación de predicciones con error del 14%
# =====================================================================
# Se copia la clase real y se introduce un error aleatorio del 14%
Clase_Predicha = Clase_Real.copy()

# Generar un vector booleano: True en ~14% de las posiciones (error)
mascara_error = np.random.random(n) < tasa_error

# Invertir la clase donde hay error: 0→1, 1→0
Clase_Predicha[mascara_error] = 1 - Clase_Predicha[mascara_error]

df['Clase_Predicha'] = Clase_Predicha

n_errores = mascara_error.sum()
print(f"\n[FASE 3.4] Simulación de predicciones")
print(f"  Tasa de error introducida : {tasa_error*100:.0f}%")
print(f"  Errores reales generados  : {n_errores} de {n} ({n_errores/n*100:.1f}%)")

# =====================================================================
# FASE 3.5 - Matriz de Confusión con pd.crosstab (con márgenes)
# =====================================================================
print(f"\n[FASE 3.5] Matriz de Confusión (pd.crosstab con márgenes)")
print("-" * 55)

tabla_cruzada = pd.crosstab(
    df['Clase_Real'],
    df['Clase_Predicha'],
    rownames=['Clase_Real'],
    colnames=['Clase_Predicha'],
    margins=True,
    margins_name='All'
)
print(tabla_cruzada)

# --- Extraer cuadrantes de la matriz de confusión (sklearn) ---
cm = confusion_matrix(df['Clase_Real'], df['Clase_Predicha'])
TN, FP, FN, TP = cm.ravel()

print(f"\n  Cuadrantes de la Matriz de Confusión:")
print(f"    TN (Verdaderos Negativos) = {TN}")
print(f"    FP (Falsos Positivos)     = {FP}")
print(f"    FN (Falsos Negativos)     = {FN}")
print(f"    TP (Verdaderos Positivos) = {TP}")

# =====================================================================
# FASE 3.6 - Reporte de Clasificación (classification_report)
# =====================================================================
print(f"\n[FASE 3.6] Reporte de Clasificación (classification_report)")
print("-" * 65)
reporte = classification_report(
    df['Clase_Real'],
    df['Clase_Predicha'],
    target_names=['Normal (0)', 'Crítica (1)']
)
print(reporte)

# --- Cálculo manual de Precision y Recall para la Clase 1 ---
print("=" * 65)
print(" AUDITORÍA MATRICIAL - Cálculo Manual (Clase 1: Falla Crítica)")
print("=" * 65)

precision_manual = TP / (TP + FP) if (TP + FP) > 0 else 0
recall_manual    = TP / (TP + FN) if (TP + FN) > 0 else 0

print(f"\n  Precision (Clase 1) = TP / (TP + FP)")
print(f"                      = {TP} / ({TP} + {FP})")
print(f"                      = {TP} / {TP + FP}")
print(f"                      = {precision_manual:.4f}")

print(f"\n  Recall (Clase 1)    = TP / (TP + FN)")
print(f"                      = {TP} / ({TP} + {FN})")
print(f"                      = {TP} / {TP + FN}")
print(f"                      = {recall_manual:.4f}")

print(f"\n{'=' * 65}")
print(" Ejecución completada exitosamente.")
print(f"{'=' * 65}")
