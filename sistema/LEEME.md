# Sistema de Detección Temprana de Riesgo de Deserción — FIE-ESPOCH

## Estructura de la carpeta

```
sistema/
├── app.py                  Interfaz (Streamlit)
├── motor.py                Motor de predicción: variables, aplicación de los modelos y validación retrospectiva
├── reentrenamiento.py      Reentrenamiento de los modelos (mismo procedimiento de los notebooks de las fases 3, 4 y 5)
├── almacen.py              Historial académico y registro de graduados guardados en el equipo
├── usuarios.py             Usuarios, contraseñas y permisos por rol
├── pruebas_sistema.py      Pruebas funcionales (P1 a P13)
├── generar_demo.py         Genera el archivo de demostración anonimizado
├── requirements.txt        Librerías necesarias
├── historial_demo.json     Archivo de demostración (se genera con generar_demo.py)
├── logo_fie.png            Logo (opcional)
├── .streamlit/config.toml  Configuración visual
├── modelos/
│   ├── modelo_final_semestre_1.pkl … modelo_final_semestre_9.pkl
│   ├── calibrador_primer_parcial.pkl
│   └── modelos_sistema_info.json
└── datos_sistema/          Se crea al usar el sistema
    ├── historial.pkl, historial_info.json      Historial académico guardado
    ├── graduados.pkl, graduados_info.json      Registro de graduados
    ├── usuarios.json                           Usuarios (contraseñas como hash PBKDF2-SHA256)
    ├── respaldos/                              Respaldos del historial (últimos 5)
    ├── modelos_candidatos/                     Modelos reentrenados pendientes de confirmación
    └── respaldos_modelos/                      Modelos anteriores a cada reemplazo
```

Los archivos iniciales de la carpeta `modelos` son los que exporta el notebook `notebooks/fase5_evaluacion.ipynb`.

## Ejecución

```
pip install -r requirements.txt
streamlit run app.py
```

El sistema se abre en el navegador, en http://localhost:8501, y funciona en el equipo local.

En el primer uso existe el usuario `admin` con contraseña `admin`; el sistema pide cambiarla al ingresar.

## Roles

| Permiso | Administrador | Tutor | Visualizador |
|---|---|---|---|
| Ver el análisis de riesgo del período más reciente | Sí | Sí | Sí |
| Ver cédulas completas | Sí | Sí | No (enmascaradas: 061\*\*\*\*\*78) |
| Subir una lista de estudiantes (cédula y nombre) | Sí | Sí | No |
| Descargar resultados en CSV | Sí | Sí | No |
| Evaluar períodos anteriores y ver la validación retrospectiva | Sí | No | No |
| Cargar datos, registro de graduados y reentrenar | Sí | No | No |
| Gestionar usuarios | Sí | No | No |

## Operación durante el semestre

Las notas solo las carga el administrador, con el JSON de la DTIC del período (mismo formato y campos del historial). El tutor solo sube su lista de cédulas para filtrar los resultados.

| Momento | Administrador | Tutor |
|---|---|---|
| Inicio | Sube el JSON del período con la matrícula | Sube su lista y ve quiénes están en riesgo |
| Medio ciclo | Sube el JSON del período con el primer parcial | Vuelve a consultar; la predicción incluye el parcial |
| Fin del semestre | Sube el JSON del período con las notas finales y, si cambió, el registro de graduados | — |

Cada carga reemplaza solo los registros del mismo período y carrera; el resto del historial no cambia y antes se guarda un respaldo. Si a medio ciclo todavía no se cargó el primer parcial, el sistema lo indica y muestra la predicción de inicio.

## Uso del análisis de riesgo

1. Elegir el momento de predicción (inicio del semestre o medio ciclo), el umbral de riesgo alto y, si se desea, una carrera.
2. Opcionalmente, subir una lista en Excel o CSV con la columna `cedula` y, si se desea, `nombre`. Con la casilla «Mostrar solo los estudiantes de mi lista», el dashboard, la tabla y el CSV se calculan solo para ese grupo. Las cédulas se normalizan (guion, cero inicial perdido en Excel, decimales y espacios).
3. Revisar el dashboard, el resumen ejecutivo y la tabla de resultados, y descargarlos en CSV.

## Reglas de aplicación de los modelos

| Momento | Semestre en curso | Modelo aplicado |
|---|---|---|
| Inicio del semestre | 1 | No aplica (sin calificaciones todavía) |
| Inicio del semestre | 2 a 10 | Modelo del semestre anterior, con resultados definitivos |
| Medio ciclo | 1 a 9 | Modelo del semestre en curso, con el semestre estimado a partir del primer parcial |
| Cualquiera | Fuera de esos rangos | Fuera del alcance de los modelos |

Solo se evalúan estudiantes que iniciaron en primer nivel y cursaron su primer período en primera matrícula, que es el perfil con el que se entrenaron los modelos.

Niveles de riesgo: bajo < 50 %, medio de 50 % al umbral de riesgo alto (75 % por defecto) y alto ≥ ese umbral.

Confiabilidad del modelo: adecuada si el AUC de prueba es ≥ 0,80 y hubo al menos 10 desertores en el conjunto de prueba; baja en caso contrario (semestres 8 y 9 con los datos actuales).

## Validación retrospectiva (administrador)

Al elegir un período ya terminado, el sistema compara el riesgo calculado con lo que pasó después:

- Graduado: figura en el registro de graduados de su carrera. Desertó: dos o más períodos consecutivos sin matrícula (SPADIES). Sin confirmar: solo le falta el último período.
- No entran al cálculo los estudiantes de las cohortes de entrenamiento ni los que siguen estudiando.
- Muestra recuperación (recall) de los desertores, especificidad, exactitud balanceada y precisión (con su cálculo), la matriz de confusión, la recuperación según cuándo abandonó el estudiante y según el semestre, y el rendimiento de desertores detectados, no detectados y graduados.
- Si hay menos de 10 desertores o menos de 10 graduados, avisa que los resultados son solo de referencia.

## Reentrenamiento (administrador)

En «Gestión de datos», el botón «Entrenar con los datos actuales» repite el procedimiento del trabajo de titulación:

- Cohortes con al menos 12 períodos de seguimiento hasta el último período con notas finales.
- Conjuntos por semestre (1 a 9), división 70/30 estratificada y selección de variables (redundancia exacta y VIF > 10).
- Regresión Logística, Random Forest y XGBoost con GridSearchCV y validación cruzada de 5 pliegues.
- Selección por AUC de validación cruzada con preferencia por la regresión logística en caso de empate, y regla de confiabilidad.
- Nuevo calibrador del primer parcial con todos los períodos por parciales que ya tienen notas finales.

Los modelos nuevos se muestran junto a los actuales y solo se usan al pulsar «Usar los modelos nuevos». Los anteriores quedan respaldados y se pueden restaurar. Requiere xgboost.

Con el historial hasta P0045, el reentrenamiento reproduce exactamente los conjuntos y los modelos del Objetivo 4 (prueba P13).

## Pruebas

`pruebas_sistema.py` se ejecuta desde Jupyter en la carpeta `sistema`, con las rutas del historial y del registro de graduados configuradas al inicio. Guarda los resultados en `resultados/pruebas_sistema.csv`. La prueba P13 reentrena los modelos y tarda unos minutos.
