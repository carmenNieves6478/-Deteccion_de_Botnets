import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import sys
import glob
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

NOTEBOOKS_DIR = r"E:\X SEMESTER\Topicos de Ciberseguridad\Deteccion_de_Botnets\codigo\notebooks"
notebook_files = sorted(glob.glob(os.path.join(NOTEBOOKS_DIR, "*.ipynb")))

ep = ExecutePreprocessor(timeout=600, kernel_name='python3')

for nb_path in notebook_files:
    print(f"\n==================================================")
    print(f"Ejecutando Notebook: {os.path.basename(nb_path)}")
    print(f"==================================================")
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
        
    try:
        ep.preprocess(nb, {'metadata': {'path': NOTEBOOKS_DIR}})
        print(f"-> OK! {os.path.basename(nb_path)} ejecutado con éxito.")
    except Exception as e:
        print(f"-> ERROR al ejecutar {os.path.basename(nb_path)}: {e}")
        
    with open(nb_path, 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

print("\n¡Todos los notebooks han sido procesados y guardados con salidas inline!")
