import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio import AlignIO
import math

# --- CONFIGURACIÓN ---
ARCHIVO_ALINEADO = r'output/Arthropoda_aligned.fasta' # El que generó MUSCLE
TAMANO_VENTANA = 20  # Qué tan grande es la "región" para suavizar (ajustable)

def calcular_entropia_shannon(alineamiento):
    """
    Calcula la entropía de Shannon para cada posición del alineamiento.
    Fórmula: H = -sum(p * log2(p))
    """
    largo_alineamiento = alineamiento.get_alignment_length()
    entropias = []

    print(f"Procesando {largo_alineamiento} posiciones...")

    for i in range(largo_alineamiento):
        columna = alineamiento[:, i] # Extrae toda la columna vertical
        
        # Contamos frecuencias de cada base, ignorando gaps si quieres (- o N)
        # Aquí incluimos todo para ver la variabilidad real
        conteo = {}
        total_bases = 0
        
        for base in columna:
            base = base.upper()
            if base in ['A', 'C', 'T', 'G', '-']: # Consideramos gaps como un estado más
                conteo[base] = conteo.get(base, 0) + 1
                total_bases += 1
        
        # Cálculo de Entropía
        entropia = 0
        if total_bases > 0:
            for base in conteo:
                probabilidad = conteo[base] / total_bases
                entropia -= probabilidad * math.log2(probabilidad)
        
        entropias.append(entropia)
        
    return entropias

# --- 1. CARGAR ALINEAMIENTO ---
try:
    print("Cargando alineamiento...")
    # Asegúrate que el formato sea 'fasta'
    alineamiento = AlignIO.read(ARCHIVO_ALINEADO, "fasta")
    print(f"Alineamiento cargado: {len(alineamiento)} secuencias.")

    # --- 2. CALCULAR SEÑAL DE VARIABILIDAD ---
    # Convertimos las letras en números (Entropía)
    señal_entropia = calcular_entropia_shannon(alineamiento)

    # --- 3. PROCESAMIENTO DE SEÑAL (LA LÓGICA DE FOURIER/FILTROS) ---
    # Usamos Pandas para crear una "Ventana Deslizante" (Rolling Mean).
    # Esto actúa como un filtro de paso bajo, eliminando el ruido para ver la tendencia.
    df_signal = pd.DataFrame({'entropia': señal_entropia})
    
    # Calculamos el promedio móvil
    df_signal['suavizado'] = df_signal['entropia'].rolling(window=TAMANO_VENTANA, center=True).mean()

    # --- 4. VISUALIZACIÓN ---
    plt.figure(figsize=(12, 6))
    
    # Graficamos la señal "cruda" en gris clarito (ruido)
    plt.plot(df_signal.index, df_signal['entropia'], color='lightgray', label='Variabilidad por sitio (Cruda)', alpha=0.5)
    
    # Graficamos la señal procesada en color fuerte (La región)
    plt.plot(df_signal.index, df_signal['suavizado'], color='red', linewidth=2, label=f'Tendencia (Ventana {TAMANO_VENTANA} pb)')

    plt.title(f"Perfil de Variabilidad (Entropía de Shannon) - {len(alineamiento)} Secuencias")
    plt.xlabel("Posición en el Alineamiento (pb)")
    plt.ylabel("Entropía (Bits)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Zona de máxima variabilidad
    max_var = df_signal['suavizado'].max()
    pos_max = df_signal['suavizado'].idxmax()
    plt.annotate(f'Pico de Variabilidad\n(Pos: {pos_max})', xy=(pos_max, max_var), xytext=(pos_max, max_var + 0.5),
                 arrowprops=dict(facecolor='black', shrink=0.05))

    print("Generando gráfico...")
    plt.show()
    
    print(f"El pico máximo de variabilidad (centro de región) está en la posición: {pos_max}")

except FileNotFoundError:
    print("❌ Error: No encuentro el archivo alineado. Revisa la ruta.")
except Exception as e:
    print(f"❌ Error inesperado: {e}")