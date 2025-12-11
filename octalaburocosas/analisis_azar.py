import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from Bio import AlignIO
from Bio.Align import MultipleSeqAlignment
import math

# ================= CONFIGURACIÓN =================
ARCHIVO_ALINEADO = r'output/Arthropoda_aligned.fasta'  
N_MUESTRAS = 50          # Cantidad de secuencias a tomar
RANGO_INICIO = 150       # Inicio del zoom
RANGO_FIN = 200          # Fin del zoom

# ================= FUNCIONES =================

def calcular_entropia(alineamiento):
    """Calcula la entropía sitio por sitio (Variabilidad)."""
    largo = alineamiento.get_alignment_length()
    entropias = []
    for i in range(largo):
        columna = alineamiento[:, i]
        conteo = {}
        total = 0
        for base in columna:
            base = base.upper()
            if base in ['A', 'C', 'T', 'G', '-']:
                conteo[base] = conteo.get(base, 0) + 1
                total += 1
        entropia = 0
        if total > 0:
            for base in conteo:
                prob = conteo[base] / total
                entropia -= prob * math.log2(prob)
        entropias.append(entropia)
    return entropias

def convertir_alineamiento_a_numeros(alineamiento):
    """Convierte letras en números para poder pintar colores."""
    # Mapa de colores: Gap=0, A=1, C=2, G=3, T=4, Otro=5
    mapa = {'-': 0, 'A': 1, 'C': 2, 'G': 3, 'T': 4}
    
    matriz = []
    for record in alineamiento:
        fila = []
        for base in record.seq:
            # Si es una letra rara (N, R, Y), la ponemos como gris (5)
            fila.append(mapa.get(base.upper(), 5)) 
        matriz.append(fila)
    return np.array(matriz)

# ================= EJECUCIÓN =================
try:
    print(f"--- 1. Cargando datos ---")
    alineamiento_total = AlignIO.read(ARCHIVO_ALINEADO, "fasta")
    
    # --- SELECCIÓN ALEATORIA ---
    if N_MUESTRAS > len(alineamiento_total):
        seleccion = alineamiento_total
    else:
        registros_azar = random.sample(list(alineamiento_total), N_MUESTRAS)
        seleccion = MultipleSeqAlignment(registros_azar)

    # --- RECORTE (ZOOM) ---
    print(f"--- 2. Recortando rango {RANGO_INICIO}-{RANGO_FIN} ---")
    alineamiento_final = seleccion[:, RANGO_INICIO:RANGO_FIN]

    # --- CÁLCULOS ---
    valores_entropia = calcular_entropia(alineamiento_final)
    matriz_visual = convertir_alineamiento_a_numeros(alineamiento_final)

    # ================= GRAFICACIÓN DOBLE =================
    print("--- 3. Generando gráfico comparativo ---")
    
    # Creamos una figura con 2 paneles (Arriba: Alineamiento, Abajo: Curva)
    # gridspec_kw={'height_ratios': [1, 1]} hace que ambos tengan el mismo alto
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True, 
                                   gridspec_kw={'height_ratios': [2, 1]})

    # --- PANEL 1: EL ALINEAMIENTO (Visualización tipo Heatmap) ---
    # Definimos colores personalizados: 
    # 0=Blanco(Gap), 1=Verde(A), 2=Azul(C), 3=Amarillo(G), 4=Rojo(T), 5=Gris(N)
    mis_colores = ListedColormap(['white', '#32CD32', '#4169E1', '#FFD700', '#DC143C', 'lightgray'])
    
    ax1.imshow(matriz_visual, aspect='auto', cmap=mis_colores, interpolation='nearest')
    
    ax1.set_title(f"A. Visualización del Alineamiento ({N_MUESTRAS} secuencias)", fontsize=12)
    ax1.set_ylabel("Individuos (Secuencias)")
    # Quitamos marcas del eje Y porque son muchos nombres
    ax1.set_yticks([]) 
    
    # Truco para la leyenda de colores
    # Creamos "parches" invisibles solo para que aparezcan en la leyenda
    from matplotlib.patches import Patch
    leyenda_colores = [
        Patch(facecolor='#32CD32', edgecolor='black', label='A'),
        Patch(facecolor='#4169E1', edgecolor='black', label='C'),
        Patch(facecolor='#FFD700', edgecolor='black', label='G'),
        Patch(facecolor='#DC143C', edgecolor='black', label='T'),
        Patch(facecolor='white',   edgecolor='black', label='Gap')
    ]
    ax1.legend(handles=leyenda_colores, loc='upper right', bbox_to_anchor=(1.1, 1))

    # --- PANEL 2: LA CURVA DE VARIABILIDAD ---
    eje_x = range(len(valores_entropia))
    
    # Usamos plot simple (sin 'o') para que sea curva y 'fill_between' para pintar debajo
    ax2.plot(eje_x, valores_entropia, color='purple', linewidth=2, label='Entropía (Variabilidad)')
    ax2.fill_between(eje_x, valores_entropia, color='purple', alpha=0.2) # Relleno suave
    
    ax2.set_title("B. Curva de Variabilidad (Entropía)", fontsize=12)
    ax2.set_ylabel("Entropía (Bits)")
    ax2.set_xlabel(f"Posición Relativa en el Rango ({RANGO_INICIO} - {RANGO_FIN})")
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0) # Que empiece en 0

    # Ajustar etiquetas del Eje X para que muestren la posición real (150, 160...)
    # Creamos marcas cada 10 bases
    ticks = np.arange(0, len(valores_entropia), 10)
    labels = np.arange(RANGO_INICIO, RANGO_FIN, 10)
    # Nos aseguramos de no pasarnos
    limit = min(len(ticks), len(labels))
    ax2.set_xticks(ticks[:limit])
    ax2.set_xticklabels(labels[:limit])

    plt.tight_layout()
    plt.show()
    print("✅ Gráfico generado exitosamente.")

except FileNotFoundError:
    print(f"❌ Error: No encuentro el archivo '{ARCHIVO_ALINEADO}'.")
except Exception as e:
    print(f"❌ Error inesperado: {e}")