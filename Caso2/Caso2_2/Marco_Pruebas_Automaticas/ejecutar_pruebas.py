import itertools
import subprocess
import sys
import os

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE_SCRIPT = os.path.join(SCRIPT_DIR, "Pruebas_automatico.py")
PYTHON_ENV = "/home/manuel-baez/tf_carpetaDeTrabajo/venv3.11/bin/python"

valores = {
    "ESCALADO"     : [1, 2],
    "ENTRENAMIENTO": [1, 2, 3],
    "CAMARA"       : [1, 2, 3, 4],
    "SAMPLING"     : [1, 2, 3, 4],
    "LBFGS"        : [1, 2],
}

combinaciones = list(itertools.product(*valores.values()))
print(f"Total de pruebas: {len(combinaciones)}")

for i, (esc, ent, cam, samp, lbfgs) in enumerate(combinaciones):
    codigo = f"{esc}{ent}{cam}{samp}{lbfgs}"

    if os.path.exists(os.path.join(SCRIPT_DIR, f"prueba_{codigo}", f"pesos_{codigo}.weights.h5")):
        print(f"[SKIP] {codigo} ya completada.")
        continue

    print(f"\n[{i+1}/{len(combinaciones)}] Ejecutando prueba {codigo}...")

    env = os.environ.copy()
    env["ESCALADO"]      = str(esc)
    env["ENTRENAMIENTO"] = str(ent)
    env["CAMARA"]        = str(cam)
    env["SAMPLING"]      = str(samp)
    env["LBFGS"]         = str(lbfgs)

    subprocess.run([PYTHON_ENV, BASE_SCRIPT], env=env, cwd=SCRIPT_DIR)

print("\n[✓] Todas las pruebas completadas.")