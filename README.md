# Sistema de detección temprana de riesgo de deserción estudiantil (FIE-ESPOCH)

Código del trabajo de titulación «Sistema de detección temprana de riesgo de deserción estudiantil mediante aprendizaje automático para la FIE-ESPOCH».

Autor: Vicente Ignacio Vega López
Director: Ing. Mario Alejandro Paguay Alvarado, Mgs.
Escuela Superior Politécnica de Chimborazo, Facultad de Informática y Electrónica, 2026.

## Contenido

```
notebooks/
├── fase2_comprension_datos.ipynb   Integración del historial con el registro de graduados, anonimización y análisis de la deserción por carrera
├── fase3_preparacion_datos.ipynb   Construcción de las variables, selección de características y conjuntos de datos por semestre
├── fase4_modelado.ipynb            Entrenamiento de regresión logística, Random Forest y XGBoost con validación cruzada
└── fase5_evaluacion.ipynb          Evaluación en el conjunto de prueba, selección de los modelos y validaciones
sistema/
├── app.py, motor.py, almacen.py, usuarios.py, reentrenamiento.py
├── pruebas_sistema.py              Pruebas funcionales P1 a P13
├── modelos/                        Nueve modelos por semestre, calibrador del primer parcial y archivo de configuración
└── LEEME.md                        Instrucciones de instalación, roles y operación del sistema
```

## Datos

El historial académico y el registro de graduados fueron proporcionados por la Dirección de Tecnologías de la Información y Comunicación (DTIC) de la ESPOCH. Por tratarse de información personal de los estudiantes, no se incluyen en este repositorio. Los notebooks y el sistema se ejecutan con esos archivos, que deben solicitarse a la DTIC.

## Ejecución del sistema

```
cd sistema
pip install -r requirements.txt
streamlit run app.py
```
