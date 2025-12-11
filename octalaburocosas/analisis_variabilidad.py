import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio import AlignIO
import math

# ================= CONFIGURACIÓN =================
ARCHIVO_ALINEADO = r'output/Arthropoda_aligned.fasta' # <--- REVISA ESTA RUTA
FACTOR_SUAVIZADO = 0.05
RANGO_ZOOM_INICIO = 100
RANGO_ZOOM_FIN = 150

# ================= FUNCIONES (Matemática) =================

print("--- EJECUTANDO VERSIÓN 2.0 CON ZOOM ---")

def calcular_entropia_numerica(alineamiento):
    largo = alineamiento.get_alignment_length()
    señal = []
    print(f"Calculando entropía para {largo} posiciones...")
    for i in range(largo):
        columna = alineamiento[:, i]
        conteo = {}
        total = 0
        for base in columna:
            if base in ['A', 'C', 'T', 'G', '-']:
                conteo[base] = conteo.get(base, 0) + 1
                total += 1
        entropia = 0
        if total > 0:
            for base in conteo:
                prob = conteo[base] / total
                entropia -= prob * math.log2(prob)
        señal.append(entropia)
    return np.array(señal)

def aplicar_filtro_fft(señal, threshold):
    fourier = np.fft.fft(señal)
    frecuencias = np.fft.fftfreq(len(señal))
    fourier[np.abs(frecuencias) > threshold] = 0
    return np.fft.ifft(fourier).real

# ================= EJECUCIÓN =================
try:
    print("--- 1. Cargando y Calculando ---")
    alineamiento = AlignIO.read(ARCHIVO_ALINEADO, "fasta")
    señal_cruda = calcular_entropia_numerica(alineamiento)
    señal_fft = aplicar_filtro_fft(señal_cruda, FACTOR_SUAVIZADO)
    
    # Preparar datos del Zoom
    # Aseguramos que el fin no sea mayor al largo total
    fin_real = min(RANGO_ZOOM_FIN, len(señal_cruda))
    
    eje_x_zoom = np.arange(RANGO_ZOOM_INICIO, fin_real)
    zoom_fft = señal_fft[RANGO_ZOOM_INICIO:fin_real]
    zoom_cruda = señal_cruda[RANGO_ZOOM_INICIO:fin_real]

    # Encontrar pico local en el zoom
    idx_max_local = np.argmax(zoom_fft)
    pos_max_zoom = eje_x_zoom[idx_max_local]
    val_max_zoom = zoom_fft[idx_max_local]

    print("--- 2. Generando Gráfico Doble ---")

    # CREAMOS UNA FIGURA CON 2 PANELES (Subplots)
    # 2 filas, 1 columna
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # --- GRÁFICO 1: VISTA GENERAL ---
    ax1.plot(señal_cruda, color='lightgray', alpha=0.5, label='Variabilidad Cruda')
    ax1.plot(señal_fft, color='purple', linewidth=2, label='Tendencia FFT')
    
    # Dibujamos un rectángulo sombreado mostrando dónde estamos haciendo el zoom
    ax1.axvspan(RANGO_ZOOM_INICIO, fin_real, color='orange', alpha=0.3, label='Zona de Zoom')
    
    ax1.set_title(f"A. Panorama General ({len(señal_cruda)} pb)")
    ax1.set_ylabel("Entropía")
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    # --- GRÁFICO 2: VISTA ZOOM ---
    ax2.plot(eje_x_zoom, zoom_cruda, color='lightgray', marker='.', linestyle='none', alpha=0.5)
    ax2.plot(eje_x_zoom, zoom_fft, color='darkorange', linewidth=2.5, label='Tendencia (Zoom)')
    
    # Marcamos el pico local
    ax2.plot(pos_max_zoom, val_max_zoom, 'ro', markersize=8)
    ax2.annotate(f'Pico Local: {pos_max_zoom}', 
                 xy=(pos_max_zoom, val_max_zoom), 
                 xytext=(pos_max_zoom, val_max_zoom + 0.2),
                 arrowprops=dict(facecolor='black', shrink=0.05))

    ax2.set_title(f"B. Detalle de la Región ({RANGO_ZOOM_INICIO} - {fin_real} pb)")
    ax2.set_xlabel("Posición (pb)")
    ax2.set_ylabel("Entropía")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout() # Ajusta para que no se encimen los textos
    plt.show()

except FileNotFoundError:
    print(f"❌ No encuentro el archivo: {ARCHIVO_ALINEADO}")
    print("Revisa que la ruta sea correcta (ej: 'output/Arthropoda.fasta')")
except Exception as e:
    print(f"❌ Error: {e}")