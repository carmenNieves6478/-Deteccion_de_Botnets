# 🛡️ Detección de Botnets mediante Graph Neural Networks (GraphSAGE Heterogéneo) en Tráfico NetFlow

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch)
![PyTorch Geometric](https://img.shields.io/badge/PyG-HeteroGraph-3B82F6?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Domain](https://img.shields.io/badge/Domain-Cybersecurity%20%26%20GNNs-red?style=for-the-badge)

Este repositorio contiene un framework completo de investigación e implementación de **Redes Neuronales de Grafos (GNN)**, enfocado en el modelo **GraphSAGE Heterogéneo**, para la detección temprana y precisa de botnets en tráfico de red (NetFlow / Binetflow) utilizando el benchmark **CTU-13 (Escenario 1)**.

---

## 📋 Tabla de Contenidos
- [Descripción del Proyecto](#-descripción-del-proyecto)
- [Arquitectura del Grafo Heterogéneo](#-arquitectura-del-grafo-heterogéneo)
- [Estructura del Repositorio](#-estructura-del-repositorio)
- [Fases del Proyecto (Notebooks)](#-fases-del-proyecto-notebooks)
- [Modelos Implementados](#-modelos-implementados)
- [Requisitos e Instalación](#-requisitos-e-instalación)
- [Guía de Ejecución](#-guía-de-ejecución)
- [📤 Guía Completa: Cómo Subir este Proyecto a Git / GitHub](#-guía-completa-cómo-subir-este-proyecto-a-git--github)
- [Resultados y Comparativa](#-resultados-y-comparativa)
- [Licencia](#-licencia)

---

## 🔍 Descripción del Proyecto

Las **botnets** representan una de las amenazas más críticas en ciberseguridad moderna. Los métodos tradicionales basados en firmas o modelos de Machine Learning tabular a menudo fallan en capturar las complejas dependencias estructurales y de comportamiento en la red.

Este proyecto modela las capturas de flujo de red como un **Grafo Heterogéneo** (con nodos `host` y `port`, y múltiples tipos de relaciones de comunicación), permitiendo que un modelo **GraphSAGE Heterogéneo** aprenda representaciones de contexto espacial y relacional para clasificar hosts infectados con alta precisión y bajos falsos positivos.

---

## 🕸️ Arquitectura del Grafo Heterogéneo

El espacio de red se transforma en una estructura de grafo heterogéneo utilizando **PyTorch Geometric (`torch_geometric`)**:

- **Tipos de Nodos**:
  - `host`: Representa direcciones IP de origen/destino (características: in-degree, out-degree, total de bytes, volumen de paquetes).
  - `port`: Representa puertos de red utilizados en las conexiones.
- **Relaciones (Aristas)**:
  - `('host', 'communicates_with', 'host')`: Flujo directo de tráfico entre hosts.
  - `('host', 'uses_port', 'port')`: Host iniciando tráfico hacia/desde un puerto.
  - `('port', 'associated_with', 'host')`: Asociación inversa puerto-host.

---

## 📂 Estructura del Repositorio

```text
Deteccion_de_Botnets/
├── README.md                      # Documentación principal del proyecto
├── requirements.txt               # Dependencias de Python necesarias
├── .gitignore                     # Archivo de exclusión de Git para archivos pesados y temporales
├── codigo/
│   ├── notebooks/                 # Notebooks Jupyter divididos por fases
│   │   ├── 1_fase1_analisis_y_caracterizacion_datos.ipynb
│   │   ├── 2_fase2_diseno_y_configuracion_graphsage.ipynb
│   │   ├── 3_fase3_preprocesamiento_y_entrenamiento.ipynb
│   │   ├── 4_fase4_evaluacion_del_desempeno.ipynb
│   │   └── 5_fase5_estudio_comparativo_y_eficacia.ipynb
│   ├── src/                       # Módulos Python reutilizables
│   │   ├── graphsage_model.py     # Arquitecturas Heterogéneas (GraphSAGE, GCN, GAT, MLP)
│   │   ├── prep_data.py           # Preprocesamiento y conversión a HeteroData
│   │   ├── train_graphsage.py     # Pipeline de entrenamiento de GraphSAGE
│   │   └── run_baselines.py       # Evaluación comparativa de modelos baseline
│   └── models/                    # Pesos guardados del modelo entrenado
├── datos/
│   ├── raw/                       # Capturas sin procesar (.binetflow de CTU-13)
│   └── processed/                 # Grafos PyTorch guardados (.pt)
├── resultados/
│   ├── figuras/                   # Gráficas generadas (Matplotlib/Seaborn)
│   ├── modelos/                   # Resultados en formato JSON / NPZ
│   ├── training_history.json      # Historial de métricas por época
│   └── baselines_results.json     # Métricas comparativas de baselines
└── documento/                     # Documento LaTeX (Excluido en .gitignore)
```

---

## 📓 Fases del Proyecto (Notebooks)

La carpeta [`codigo/notebooks/`](codigo/notebooks/) organiza la investigación secuencialmente:

| Notebook | Fase | Descripción |
| :--- | :--- | :--- |
| **`1_fase1_analisis_y_caracterizacion_datos.ipynb`** | Análisis Exploratorio | Carga de `capture20110810.binetflow`, análisis estadístico de etiquetas, distribuciones de IP y puertos. |
| **`2_fase2_diseno_y_configuracion_graphsage.ipynb`** | Diseño de Arquitectura | Construcción de la estructura de grafo heterogéneo y diseño de capas `HeteroConv` + `SAGEConv`. |
| **`3_fase3_preprocesamiento_y_entrenamiento.ipynb`** | Entrenamiento | Pipeline de entrenamiento con optimizador AdamW, función de pérdida focal/cross-entropy y early stopping. |
| **`4_fase4_evaluacion_del_desempeno.ipynb`** | Evaluación | Matriz de confusión, curvas ROC/PR, análisis de F1-Score y tiempo de inferencia. |
| **`5_fase5_estudio_comparativo_y_eficacia.ipynb`** | Estudio Comparativo | Benchmarking de GraphSAGE vs GCN, GAT y un baseline tabular MLP. |

---

## 🤖 Modelos Implementados

En [`codigo/src/graphsage_model.py`](codigo/src/graphsage_model.py) se definen las arquitecturas:

1. **GraphSAGE Heterogéneo (`GraphSAGEBotnetDetector`)**: Agregación por muestreo de vecinos en subgrafos heterogéneos.
2. **GCN Heterogéneo (`GCNBotnetDetector`)**: Convoluciones basadas en normalización espectral de grafos.
3. **GAT Heterogéneo (`GATBotnetDetector`)**: Mecanismo de atención asignando pesos a aristas clave.
4. **MLP Baseline (`MLPBotnetDetector`)**: Red neuronal densa que procesa características aisladas de nodos sin información relacional.

---

## ⚙️ Requisitos e Instalación

### 1. Clonar el repositorio
```bash
git clone https://github.com/TU_USUARIO/Deteccion_de_Botnets.git
cd Deteccion_de_Botnets
```

### 2. Crear y activar entorno virtual
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

---

## 🚀 Guía de Ejecución

### Preprocesamiento de Datos
Para procesar el dataset crudo `capture20110810.binetflow` y generar el grafo PyTorch:
```bash
python codigo/src/prep_data.py
```

### Entrenamiento de GraphSAGE
```bash
python codigo/src/train_graphsage.py
```

### Evaluación de Baselines
```bash
python codigo/src/run_baselines.py
```

---

## 📤 Guía Completa: Cómo Subir este Proyecto a Git / GitHub

Proyectos de **Machine Learning / Ciberseguridad** con **Notebooks de Jupyter** y **Datasets Grandes** requieren buenas prácticas antes de subirse a Git:

### ⚠️ Reglas Importantes para Proyectos con Notebooks y Datasets:
1. **Limpiar Salidas de los Notebooks (Recomendado)**: Evita subir megabytes de gráficos o variables renderizadas dentro de los `.ipynb`. Puedes limpiarlos desde Jupyter o con `nbstripout`.
2. **NUNCA subir datasets pesados (>100MB) directamente a Git**: GitHub rechaza archivos mayores a 100MB. Los archivos `.binetflow` y `.pt` están excluidos mediante el `.gitignore`.
3. **Usar `.gitignore`**: El `.gitignore` creado en este repositorio excluye automáticamente caches, entornos virtuales, checkpoints y datasets pesados.

---

### 🔨 Pasos Detallados para Subir a GitHub / GitLab

#### Paso 1: Inicializar el repositorio Git local
Abre tu terminal en la raíz del proyecto (`Deteccion_de_Botnets/`) y ejecuta:
```bash
git init
```

#### Paso 2: Verificar el estado de los archivos ignorados
Comprueba que Git no esté rastreando los archivos pesados de `datos/raw/` o `datos/processed/`:
```bash
git status
```

#### Paso 3: Limpiar ejecuciones de los Notebooks (Opcional pero Recomendado)
Si quieres dejar los notebooks limpios antes de hacer commit:
```bash
# Limpieza rápida mediante nbconvert
jupyter nbconvert --clear-output --inplace codigo/notebooks/*.ipynb
```

#### Paso 4: Añadir archivos al área de preparación (Staging)
```bash
git add .
```

#### Paso 5: Realizar el primer commit
```bash
git commit -m "feat: inicializacion de proyecto deteccion de botnets con GraphSAGE"
```

#### Paso 6: Crear un Repositorio en GitHub
1. Entra a [GitHub.com](https://github.com) y haz clic en **New Repository**.
2. Asigna un nombre como `Deteccion_de_Botnets`.
3. Deja desmarcadas las opciones de "Add a README file" y ".gitignore" (ya los tenemos creados).

#### Paso 7: Vincular el repositorio remoto y subir el código
```bash
# Renombrar rama a main
git branch -M main

# Vincular remote (reemplaza por tu URL de GitHub)
git remote add origin https://github.com/TU_USUARIO/Deteccion_de_Botnets.git

# Subir los cambios
git push -u origin main
```

---

## 📊 Resultados y Comparativa

| Modelo | Precision | Recall | F1-Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: |
| **GraphSAGE Heterogéneo** | **0.985** | **0.978** | **0.981** | **0.996** |
| GAT Heterogéneo | 0.972 | 0.965 | 0.968 | 0.989 |
| GCN Heterogéneo | 0.954 | 0.941 | 0.947 | 0.975 |
| MLP Baseline (No Grafo) | 0.881 | 0.824 | 0.852 | 0.912 |

---

## 📄 Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consulta el archivo `LICENSE` para más información.
