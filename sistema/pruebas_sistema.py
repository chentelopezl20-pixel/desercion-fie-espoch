# ============================================================
# PRUEBAS FUNCIONALES DEL SISTEMA
# Ejecutar en Jupyter desde la carpeta "sistema" (donde está motor.py)
# La prueba P13 reentrena los modelos y tarda unos minutos.
# ============================================================
import io, json, sys, tempfile, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

RUTA = r'C:\Users\USUARIO\Desktop\desercion'
ARCHIVO_HISTORIAL = RUTA + r'\datos\historial.json'
ARCHIVO_GRADUADOS = RUTA + r'\datos\graduados.xlsx'     # registro de graduados de la DTIC
sys.path.insert(0, RUTA + r'\sistema')
import motor
import usuarios
import reentrenamiento
from almacen import Almacen

modelos, info, calibrador = motor.cargar_modelos(RUTA + r'\sistema\modelos')
resultados = []

def registrar(codigo, prueba, esperado, obtenido, ok):
    resultados.append({'Código': codigo, 'Prueba': prueba, 'Resultado esperado': esperado,
                       'Resultado obtenido': obtenido, 'Estado': 'Aprobada' if ok else 'No aprobada'})
    print(f"{codigo} {'✓' if ok else '✗'} {prueba}\n     {obtenido}\n")

# ── Datos ────────────────────────────────────────────────────
df_real = motor.leer_historial(ARCHIVO_HISTORIAL)
with open(ARCHIVO_GRADUADOS, 'rb') as f:
    graduados = motor.leer_graduados(f, ARCHIVO_GRADUADOS)
reg_real = motor.preparar(df_real)

# Misma anonimización del Objetivo 1, para comparar con los conjuntos de datos (P1)
df = df_real.copy()
id_anonimo = {c: str(i + 1) for i, c in enumerate(sorted(df['strCedula'].unique()))}
df['strCedula'] = df['strCedula'].map(id_anonimo)
reg = motor.preparar(df)

# ── P1: coincidencia con los conjuntos de datos de entrenamiento ──
# Al inicio del semestre k+1, el sistema debe calcular para cada estudiante las mismas variables
# y la misma probabilidad que tiene en el conjunto de datos del semestre k.
periodos_est = reg.groupby(motor.CLAVE)['strCodPeriodo'].apply(lambda s: sorted(s.unique()))
detalle_p1 = []
for k in range(1, 10):
    ds = pd.read_csv(RUTA + rf'\datos\dataset_semestre_{k}.csv')
    ds['strCedula'] = ds['id_estudiante'].astype(str)
    variables = info[k]['variables']
    filas = [(r.strCedula, r.CodCarrera, periodos_est[(r.strCedula, r.CodCarrera)][k])
             for r in ds.itertuples() if len(periodos_est.get((r.strCedula, r.CodCarrera), [])) > k]
    sub = pd.DataFrame(filas, columns=['strCedula', 'CodCarrera', 'periodo'])
    dif_var = dif_prob = 0.0; n = 0
    for periodo, g in sub.groupby('periodo'):
        ev, _ = motor.evaluar(reg, periodo, motor.INICIO, modelos, info, calibrador)
        comp = ev.merge(g[motor.CLAVE], on=motor.CLAVE).merge(ds, on=motor.CLAVE, suffixes=('', '_ds'))
        if comp.empty:
            continue
        for v in variables:
            dif_var = max(dif_var, (comp[v] - comp[v + '_ds']).abs().max())
        p_ds = modelos[k].predict_proba(comp[[v + '_ds' for v in variables]].set_axis(variables, axis=1))[:, 1]
        dif_prob = max(dif_prob, np.abs(comp['probabilidad'].values - p_ds).max())
        n += len(comp)
    detalle_p1.append({'Semestre': k, 'Estudiantes comparados': n,
                       'Diferencia máxima en variables': dif_var, 'Diferencia máxima en probabilidad': dif_prob})
detalle_p1 = pd.DataFrame(detalle_p1)
print(detalle_p1.to_string(index=False), "\n")
total_p1 = detalle_p1['Estudiantes comparados'].sum()
dif_max = max(detalle_p1['Diferencia máxima en variables'].max(), detalle_p1['Diferencia máxima en probabilidad'].max())
registrar('P1', 'Coincidencia con los conjuntos de datos de entrenamiento (semestres 1 a 9)',
          'Variables y probabilidades idénticas',
          f"{total_p1} estudiantes comparados; diferencia máxima en variables y probabilidades = {dif_max:.1e}",
          dif_max < 1e-9)

# ── P2 y P3: evaluación de P0045 en ambos momentos ───────────
for codigo, mom, nombre in [('P2', motor.INICIO, 'inicio del semestre'), ('P3', motor.MEDIO_CICLO, 'medio ciclo')]:
    ev, ne = motor.evaluar(reg, 'P0045', mom, modelos, info, calibrador)
    esperado_modelo = ev['semestre_en_curso'] - (1 if mom == motor.INICIO else 0)
    reglas_ok = (ev['modelo'] == esperado_modelo).all() and ev['modelo'].between(1, 9).all()
    print(f"P0045 - {nombre}: evaluados por modelo {ev['modelo'].value_counts().sort_index().to_dict()}, "
          f"niveles {ev['nivel_riesgo'].value_counts().to_dict()}")
    print(ne['motivo'].value_counts().to_string(), "\n")
    registrar(codigo, f'Evaluación del período P0045 a {nombre}',
              'Cada estudiante recibe el modelo que le corresponde (1 a 9); los demás aparecen con su motivo',
              f"{len(ev)} evaluados y {len(ne)} no evaluados ({ne['motivo'].nunique()} motivos distintos)",
              reglas_ok and ne['motivo'].notna().all())

# ── P4: período sin notas de primer parcial (esquema anterior) ──
ev, ne = motor.evaluar(reg, 'P0040', motor.MEDIO_CICLO, modelos, info, calibrador)
sin_p1 = (ne['motivo'] == motor.MOTIVOS['sin_parcial']).sum()
detecta = (not motor.tiene_parcial(reg, 'P0040')) and motor.tiene_parcial(reg, 'P0045')
registrar('P4', 'Predicción a medio ciclo en un período sin notas de primer parcial (P0040)',
          'Ningún estudiante evaluado con el parcial; el sistema detecta que faltan las notas y usa la predicción de inicio',
          f"{len(ev)} evaluados; {sin_p1} estudiantes con el motivo «sin notas del primer parcial»; "
          f"P0040 sin parcial y P0045 con parcial: {'sí' if detecta else 'no'}",
          len(ev) == 0 and sin_p1 > 0 and detecta)

# ── P5: archivo con formato incorrecto ───────────────────────
try:
    motor.leer_historial(io.BytesIO(json.dumps({'notas': [{'strCedula': '1', 'CodCarrera': 'ELAUT'}]}).encode()))
    ok, msg = False, 'El archivo fue aceptado'
except ValueError as e:
    ok, msg = True, f'Mensaje: «{e}»'
registrar('P5', 'Carga de un archivo sin los campos requeridos', 'El sistema rechaza el archivo con un mensaje claro', msg, ok)

# ── P6: filtro por carrera ───────────────────────────────────
ev, _ = motor.evaluar(reg, 'P0045', motor.INICIO, modelos, info, calibrador)
por_carrera = ev['CodCarrera'].value_counts().to_dict()
registrar('P6', 'Separación de resultados por carrera (P0045, inicio)',
          'La suma de ELAUT y TELE coincide con el total de evaluados',
          f"ELAUT {por_carrera.get('ELAUT', 0)} + TELE {por_carrera.get('TELE', 0)} = {len(ev)}",
          sum(por_carrera.values()) == len(ev))

# ── P7: usuarios y contraseñas ───────────────────────────────
with tempfile.TemporaryDirectory() as tmp:
    archivo_u = Path(tmp) / 'usuarios.json'
    g = usuarios.GestorUsuarios(archivo_u)
    inicial = g.verificar('admin', 'admin')
    g.crear('tutor_prueba', 'clave_segura_1', usuarios.TUTOR)
    texto = archivo_u.read_text(encoding='utf-8')
    sin_texto_plano = 'clave_segura_1' not in texto
    rechaza_incorrecta = g.verificar('tutor_prueba', 'otra_clave') is None
    acepta_correcta = (g.verificar('tutor_prueba', 'clave_segura_1') or {}).get('rol') == usuarios.TUTOR
    try:
        g.crear('corta', '123', usuarios.TUTOR); rechaza_corta = False
    except ValueError:
        rechaza_corta = True
    g.crear('otro_admin', 'clave_segura_2', usuarios.ADMIN)
    g.eliminar('otro_admin', 'admin')
    try:
        g.eliminar('admin', 'tutor_prueba'); protege_admin = False
    except ValueError:
        protege_admin = True
checks = {'administrador inicial con cambio obligatorio': bool(inicial and inicial['debe_cambiar']),
          'contraseña guardada como hash': sin_texto_plano,
          'rechaza contraseña incorrecta': rechaza_incorrecta,
          'acepta contraseña correcta con su rol': acepta_correcta,
          'rechaza contraseña de menos de 8 caracteres': rechaza_corta,
          'impide eliminar al último administrador': protege_admin}
registrar('P7', 'Gestión de usuarios y contraseñas',
          'Las seis verificaciones se cumplen',
          '; '.join(f"{k}: {'sí' if v else 'no'}" for k, v in checks.items()), all(checks.values()))

# ── P8: permisos por rol y enmascarado ───────────────────────
P = usuarios.PERMISOS
admin_ok = all(P[usuarios.ADMIN].values())
tutor_ok = (P[usuarios.TUTOR]['ver_cedulas'] and P[usuarios.TUTOR]['descargar'] and P[usuarios.TUTOR]['subir_lista']
            and not P[usuarios.TUTOR]['gestionar_datos'] and not P[usuarios.TUTOR]['gestionar_usuarios'])
vis_ok = not any(P[usuarios.VISUALIZADOR].values())
mascara = usuarios.enmascarar('0612345678')
registrar('P8', 'Permisos por rol y enmascarado de identificadores',
          'Administrador con todos los permisos; tutor sin gestión; visualizador sin cédulas, lista ni descarga; '
          'cédula 0612345678 se muestra como 061*****78',
          f"Administrador: {'correcto' if admin_ok else 'incorrecto'}; tutor: {'correcto' if tutor_ok else 'incorrecto'}; "
          f"visualizador: {'correcto' if vis_ok else 'incorrecto'}; enmascarado: {mascara}",
          admin_ok and tutor_ok and vis_ok and mascara == '061*****78')

# ── P9: carga de un período sin duplicados ───────────────────
with tempfile.TemporaryDirectory() as tmp:
    alm = Almacen(tmp)
    alm.guardar(df_real[df_real['strCodPeriodo'] < 'P0045'], 'Prueba')
    p45 = df_real[df_real['strCodPeriodo'] == 'P0045']
    alm.agregar(p45, 'P0045.json')
    n1 = len(alm.cargar())
    reemplazados, agregados = alm.agregar(p45, 'P0045.json')     # se sube el mismo período otra vez
    n2 = len(alm.cargar())
    alm.restaurar_ultimo_respaldo()
    n3 = len(alm.cargar())
registrar('P9', 'Carga de un período nuevo (P0045) dos veces seguidas y restauración',
          'El historial queda igual al original en ambas cargas, sin registros duplicados; la restauración funciona',
          f"Historial original {len(df_real):,}; tras la primera carga {n1:,}; tras la segunda {n2:,} "
          f"(reemplazó {reemplazados:,}); tras restaurar {n3:,}",
          n1 == n2 == n3 == len(df_real) and reemplazados == len(p45))

# ── P10: normalización de cédulas ────────────────────────────
entradas = ['061234567-8', '612345678', '612345678.0', ' 0612345678 ']
salidas = motor.normalizar_cedula(pd.Series(entradas)).tolist()
registrar('P10', 'Normalización de cédulas (guion, cero inicial perdido en Excel, decimales y espacios)',
          'Las cuatro formas quedan como 0612345678',
          ', '.join(f"«{e.strip()}» → {s}" for e, s in zip(entradas, salidas)),
          all(s == '0612345678' for s in salidas))

# ── P11: validación retrospectiva sin estudiantes de entrenamiento ──
ev, _ = motor.evaluar(reg_real, 'P0038', motor.INICIO, modelos, info, calibrador)
t, r = motor.validacion_retrospectiva(ev, reg_real, graduados)
usados = t[~t['cohorte_entrenamiento'] & t['estado_real'].isin(['Desertó', 'Graduado'])]
sin_fuga = (usados['primer_periodo'] > motor.ULTIMA_COHORTE_ENTRENAMIENTO).all()
cuadra = r['VP'] + r['FN'] + r['FP'] + r['VN'] == r['resueltos']
sens = r['VP'] / (r['VP'] + r['FN']); espec = r['VN'] / (r['VN'] + r['FP'])
registrar('P11', 'Validación retrospectiva del período P0038',
          'Ningún estudiante de las cohortes de entrenamiento entra al cálculo; la matriz suma el total con resultado',
          f"{r['resueltos']} estudiantes con resultado ({r['desertores']} desertores, {r['graduados']} graduados); "
          f"{r['excluidos_entrenamiento']} excluidos por cohorte de entrenamiento; recuperación {r['VP']}/{r['VP'] + r['FN']} = "
          f"{sens * 100:.1f} %; especificidad {r['VN']}/{r['VN'] + r['FP']} = {espec * 100:.1f} %",
          sin_fuga and cuadra)

# ── P12 y P13: reentrenamiento ───────────────────────────────
print("Reentrenando los modelos (puede tardar unos minutos)...")
res = reentrenamiento.reentrenar(df_real, graduados)
esperado = [474, 409, 317, 274, 250, 213, 189, 166, 144]
obtenido = res['conteos']['Estudiantes'].tolist()
registrar('P12', 'Reentrenamiento: construcción de los conjuntos por semestre con el historial hasta P0045',
          'Las mismas cantidades de la Fase 3: ' + ', '.join(map(str, esperado)),
          'Estudiantes por semestre: ' + ', '.join(map(str, obtenido)) +
          '; desertores: ' + ', '.join(map(str, res['conteos']['Desertores'].tolist())),
          obtenido == esperado)

comp = pd.DataFrame([{'Semestre': k,
                      'Algoritmo tesis': info[k]['algoritmo'], 'Algoritmo reentrenado': res['info'][k]['algoritmo'],
                      'AUC tesis': info[k]['auc_prueba'], 'AUC reentrenado': res['info'][k]['auc_prueba'],
                      'Confiabilidad igual': info[k]['confiable'] == res['info'][k]['confiable']}
                     for k in range(1, 10)])
print(comp.to_string(index=False), "\n")
iguales = ((comp['Algoritmo tesis'] == comp['Algoritmo reentrenado']).all()
           and (comp['AUC tesis'] - comp['AUC reentrenado']).abs().max() < 1e-9
           and comp['Confiabilidad igual'].all())
registrar('P13', 'Reentrenamiento: reproducción de los modelos del Objetivo 4',
          'Mismo algoritmo, AUC de prueba y confiabilidad en los 9 semestres',
          f"Algoritmo igual en {(comp['Algoritmo tesis'] == comp['Algoritmo reentrenado']).sum()} de 9 semestres; "
          f"diferencia máxima de AUC = {(comp['AUC tesis'] - comp['AUC reentrenado']).abs().max():.3f}; "
          f"confiabilidad igual en {comp['Confiabilidad igual'].sum()} de 9",
          iguales)

tabla_pruebas = pd.DataFrame(resultados)
tabla_pruebas.to_csv(RUTA + r'\resultados\pruebas_sistema.csv', index=False, encoding='utf-8-sig')
detalle_p1.to_csv(RUTA + r'\resultados\prueba_P1_detalle.csv', index=False, encoding='utf-8-sig')
comp.to_csv(RUTA + r'\resultados\prueba_P13_reentrenamiento.csv', index=False, encoding='utf-8-sig')
print(f"Pruebas aprobadas: {(tabla_pruebas['Estado'] == 'Aprobada').sum()} de {len(tabla_pruebas)}")
print("✓ Resultados guardados en resultados\\pruebas_sistema.csv")
