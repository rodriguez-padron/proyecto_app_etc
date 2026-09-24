# comprimir_proyecto.py
import os
from pathlib import Path

# La ruta del directorio principal de tu proyecto.
# Usamos el directorio donde está este script para asegurarnos de que la ruta sea correcta.
directorio_base = Path(__file__).resolve().parent

# Nombre del archivo de salida
archivo_salida = directorio_base / 'codigo_proyecto.txt'

print(f"Buscando y combinando todos los archivos .py desde '{directorio_base}'...")

with open(archivo_salida, 'w', encoding='utf-8') as f_out:
    # Recorre el directorio base y todos sus subdirectorios
    for dirpath, dirnames, filenames in os.walk(directorio_base):

        # Ignora la carpeta de modelos para no incluir archivos pesados
        if 'models' in dirnames:
            dirnames.remove('models')

        for filename in filenames:
            # Solo procesa archivos que terminan en .py
            if filename.endswith('.py'):
                full_path = Path(dirpath) / filename
                relative_path = full_path.relative_to(directorio_base)

                print(f"  > Agregando: {relative_path}")

                try:
                    with open(full_path, 'r', encoding='utf-8') as f_in:
                        content = f_in.read()

                        # Escribe un encabezado para cada archivo
                        f_out.write(f"\n\n\n--- INICIO DEL ARCHIVO: {relative_path} ---\n\n")
                        f_out.write(content)
                        f_out.write(f"\n\n--- FIN DEL ARCHIVO: {relative_path} ---\n\n\n")

                except Exception as e:
                    print(f"    - ¡Error! No se pudo leer {relative_path}: {e}")

print("\n\nProceso completado.")
print(f"Todos los archivos .py han sido combinados en: '{archivo_salida}'")