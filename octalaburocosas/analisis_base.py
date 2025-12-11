import numpy as np
import matplotlib.pyplot as plt
from Bio import AlignIO
import math

# ================= CONFIGURACIÓN =================
# Cambia esto por la ruta real de tu archivo alineado de COI1
ARCHIVO_ALINEADO = r'output/Arthropoda_aligned.fasta' 

# Ajuste de sensibilidad (0.05 es suave, 0.1 muestra más picos)
FACTOR_SUAVIZADO_FFT = 0.05 

# ================= FUNCIONES =================

def calcular_entropia_shannon(alineamiento):
    """
    Recorre el alineamiento columna por columna y calcula la entropía.
    Alta entropía = Alta variabilidad (Bueno para diferenciar especies).
    Baja entropía = Región conservada (Bueno para primers).
    """
    largo = alineamiento.get_alignment_length()
    entropias = []
    
    print(f"🧬 Procesando {largo} posiciones del gen COI1...")
    
    for i in range(largo):
        columna = alineamiento[:, i]
        conteo = {}
        total_bases = 0
        
        # Contamos bases (ignorando gaps para la pureza del cálculo si prefieres)
        # Aquí contamos gaps como un estado más de variabilidad
        for base in columna:
            base = base.upper()
            if base in ['A', 'C', 'T', 'G', '-']:
                conteo[base] = conteo.get(base, 0) + 1
                total_bases += 1
        
        val_entropia = 0
        if total_bases > 0:
            for base in conteo:
                prob = conteo[base] / total_bases
                val_entropia -= prob * math.log2(prob)
        
        entropias.append(val_entropia)
        
    return np.array(entropias)

def aplicar_filtro_fft(señal, threshold):
    """Usa Fourier para limpiar el ruido y mostrar la tendencia."""
    fourier = np.fft.fft(señal)
    frecuencias = np.fft.fftfreq(len(señal))
    # Filtro paso bajo: eliminamos frecuencias altas (ruido)
    fourier[np.abs(frecuencias) > threshold] = 0
    return np.fft.ifft(fourier).real

# ================= BLOQUE PRINCIPAL =================

try:
    # 1. Cargar Alineamiento
    print("--- 1. Cargando alineamiento de secuencias ---")
    alineamiento = AlignIO.read(ARCHIVO_ALINEADO, "fasta")
    n_seqs = len(alineamiento)
    print(f"   -> Se cargaron {n_seqs} secuencias de Artrópodos.")

    # 2. Calcular Variabilidad
    print("--- 2. Calculando Entropía (Variabilidad) ---")
    variabilidad_cruda = calcular_entropia_shannon(alineamiento)
    
    # 3. Suavizar con FFT
    print("--- 3. Detectando tendencias con FFT ---")
    tendencia_fft = aplicar_filtro_fft(variabilidad_cruda, FACTOR_SUAVIZADO_FFT)

    # 4. Hallar el Área de Mayor Variabilidad
    # Buscamos el punto más alto en la curva suavizada
    pos_maximo = np.argmax(tendencia_fft)
    valor_maximo = tendencia_fft[pos_maximo]
    
    # Definimos un "área" de interés (ej. +/- 25 bases alrededor del pico)
    area_inicio = max(0, pos_maximo - 25)
    area_fin = min(len(tendencia_fft), pos_maximo + 25)

    print("\n" + "="*40)
    print(f"🔎 RESULTADO DEL ANÁLISIS TAXONÓMICO")
    print("="*40)
    print(f"📍 Punto de máxima variabilidad: Posición {pos_maximo}")
    print(f"🌊 Valor de Entropía (pico): {valor_maximo:.4f} bits")
    print(f"🎯 Área recomendada para estudio: bases {area_inicio} a {area_fin}")
    print("="*40 + "\n")

    # 5. Graficar
    plt.figure(figsize=(12, 6))
    
    # Fondo: Datos crudos
    plt.plot(variabilidad_cruda, color='lightgray', alpha=0.6, label='Variabilidad por sitio (Cruda)')
    
    # Frente: Tendencia FFT
    plt.plot(tendencia_fft, color='#8A2BE2', linewidth=2.5, label='Tendencia (FFT)')
    
    # Destacar el pico
    plt.plot(pos_maximo, valor_maximo, 'ro', markersize=10, label='Máximo Local')
    
    # Sombrear el área de interés
    plt.axvspan(area_inicio, area_fin, color='yellow', alpha=0.2, label='Área de Interés')

    plt.title(f"Perfil de Variabilidad Gen COI1 - Artrópodos ({n_seqs} seqs)")
    plt.xlabel("Posición en el Alineamiento (pb)")
    plt.ylabel("Entropía de Shannon (Bits)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

except FileNotFoundError:
    print(f"❌ ERROR: No se encontró el archivo '{ARCHIVO_ALINEADO}'.")
    print("   -> Verifica que la ruta sea correcta.")
except Exception as e:
    print(f"❌ Error inesperado: {e}")