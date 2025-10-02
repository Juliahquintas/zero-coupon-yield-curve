# Implementación de métodos de construcción de la curva de rendimiento 

Este repositorio recoge todo el código necesario para la parte técnica del PFG Métodos de construcción de la curva de rendimiento de bonos cupón cero. A continuación, se explica que se encuentra en cada carpeta, a modo de guía informativa. 


---
## Data

En este apartado se pueden encontrar cuatro documentos csv que contienen los conjuntos de datos utilizados para evaluar los modelos. Estos incluyen los bonos del Estado de España, los bonos del Estado de Reino Unido, y los dos conjuntos de datos obtenidos de forma simulada. 

---
## Notebooks

En esta sección podemos encontrar los cuadernos en los que se desarrolla el código del proyecto:

### 1. Implementación de los modelos.

En este notebook encontramos la implementación de cada uno de los modelos que han sido estudiados y analizados en el proyecto. Además de su implementación, se incluye la visualización de las curvas generadas por cada modelo para cada uno de los conjuntos de datos evaluados, así como las métricas calculadas para cada uno de ellos.  

### 1. Gráficos complementarios

En este notebook secundario se encuentra el código implementado para construir las diferentes gráficas explicativas que se han utilizado en el desarrollo del proyecto. Entre ellas se encuentran las gráficas explicativas de la influencia de los parámetros del modelo de Nelson-Siegel, el parámetro tau en las splines de tensión, o la curva monótona convexa.


---
## src - init.py

En este .py aparecen las funciones de implementación de cada uno de los modelos, las cuales también aparecen el el notebook [1. Implementación de los modelos.]


---

