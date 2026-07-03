================================================================================
Redes Neuronales Físicamente Informadas para el Modelado de Deformaciones
Volcánicas: Viabilidad y Limitaciones
Trabajo Fin de Máster (MUIA UPM)
Autor: Manuel Báez de Pablo
================================================================================

Este repositorio contiene el código fuente utilizado para reproducir los
experimentos descritos en el Trabajo Fin de Máster "Redes Neuronales
Físicamente Informadas para el Modelado de Deformaciones Volcánicas:
Viabilidad y Limitaciones".

La organización de las carpetas reproduce la estructura de los casos de estudio
presentados en la memoria. Todos los experimentos están implementados como
cuadernos de Jupyter (.ipynb), excepto el marco de pruebas automáticas del
Caso 2.2, desarrollado mediante scripts de Python (.py).

Los archivos de referencia de la solución analítica de McTigue utilizados para
la validación y comparación de las PINNs se incluyen en el propio repositorio.
--------------------------------------------------------------------------------
ESTRUCTURA DE CARPETAS
--------------------------------------------------------------------------------

Repositorio/
|-- Caso1/
|   |-- Caso1_4capas.ipynb
|   `-- Caso1_2Capas.ipynb
|
|-- Caso2/
    |-- Caso2_1/
    |   `-- Caso2_1.ipynb
    |
    |-- Caso2_2/
    |   |-- Pruebas_Preliminares/
    |   |   |-- MayorU0.ipynb
    |   |   `-- MenorU0.ipynb
    |   |
    |   `-- Marco_Pruebas_Automaticas/
    |       |-- Pruebas_automatico.py
    |       |-- ejecutar_pruebas.py
    |       `-- ux_*.txt, uz_*.txt   (8 ficheros de referencia)
    |
    `-- Descomposicion_Dominio/
        |-- 3Zonas/
        |   |-- Profunda_z3.ipynb
        |   `-- Somera_z3.ipynb
        |
        |-- 4Zonas/
        |   |-- Profunda_Domaindecompz4.ipynb
        |   |-- Profunda_Domaindecompz4_Extended.ipynb
        |   `-- Somera_DomainDecompZ4.ipynb
        |
        `-- ux_*.txt, uz_*.txt   (4 ficheros de referencia)

--------------------------------------------------------------------------------
DEPENDENCIAS DE SOFTWARE
--------------------------------------------------------------------------------

Todos los experimentos se realizaron en Python 3.11 con las siguientes
bibliotecas principales:

Biblioteca                  Versión     Uso
---------------------------------------------------------------------------
TensorFlow                  2.20.0      Construcción y entrenamiento de la PINN
TensorFlow Probability      0.25.0      Optimización mediante L-BFGS
NumPy                       1.26.4      Manipulación de arrays y operaciones numéricas
SciPy                       1.16.3      Optimización numérica mediante L-BFGS
Matplotlib                  3.10.7      Visualización de resultados
--------------------------------------------------------------------------------
CONTACTO
--------------------------------------------------------------------------------

Manuel Báez de Pablo

Correo electrónico:
- manubaez@ucm.es
- m.baez@igeo.ucm-csic.es