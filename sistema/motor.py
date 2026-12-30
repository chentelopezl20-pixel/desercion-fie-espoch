"""
Motor de predicción del Sistema de Detección Temprana de Deserción (FIE-ESPOCH).

Reproduce la misma lógica de los notebooks del trabajo de titulación:
- resultado definitivo por materia (aprobada si tiene A o E en algún registro),
- nota en escala 0-10 para ambos esquemas de evaluación,
- un modelo por semestre (1 a 9) y dos momentos de predicción:
    * Inicio del semestre s  -> modelo del semestre s-1, con resultados definitivos.
    * Medio ciclo del semestre s -> modelo del semestre s, con el semestre en curso
      estimado a partir de la nota del primer parcial (calibrador).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

CARRERAS = ['ELAUT', 'TELE']
SEMESTRE_MAX = 9
UMBRAL_RIESGO = 0.50          # umbral evaluado en la Fase 5
CLAVE = ['strCedula', 'CodCarrera']

# Cohortes de ingreso usadas para entrenar los modelos (Fase 3). En la validación
# retrospectiva se excluyen, para medir el desempeño solo con estudiantes que el modelo no vio.
ULTIMA_COHORTE_ENTRENAMIENTO = 'P0033'

INICIO = 'inicio'
MEDIO_CICLO = 'medio'

MOTIVOS = {
    'perfil':     'Ingreso fuera del perfil del modelo (no inicia en primer nivel o repite materias en su primer semestre)',
    'primero':    'Primer semestre: al inicio aún no tiene calificaciones (usar la predicción a medio ciclo)',
    'alcance':    f'Más de {SEMESTRE_MAX} períodos matriculados: supera la duración de la carrera y está fuera del alcance de los modelos',
    'sin_parcial': 'Sin notas del primer parcial en el período seleccionado',
    'sin_notas':  'Sin notas suficientes para calcular las variables',
}


# ── Carga de archivos ────────────────────────────────────────
def cargar_modelos(carpeta):
    """Carga los modelos por semestre, el calibrador y el archivo de configuración."""
    carpeta = Path(carpeta)
    with open(carpeta / 'modelos_sistema_info.json', encoding='utf-8') as f:
        info = {int(k): v for k, v in json.load(f).items()}
    modelos = {k: joblib.load(carpeta / f'modelo_final_semestre_{k}.pkl') for k in info}
    calibrador = joblib.load(carpeta / 'calibrador_primer_parcial.pkl')
    return modelos, info, calibrador


def leer_historial(fuente):
    """Lee un archivo JSON con el formato de la DTIC ({'notas': [...]})."""
    if hasattr(fuente, 'read'):
        data = json.load(fuente)
    else:
        with open(fuente, encoding='utf-8') as f:
            data = json.load(f)
    df = pd.DataFrame(data['notas'])
    requeridas = {'strCedula', 'CodCarrera', 'strCodPeriodo', 'CodMateria', 'strCodNivel',
                  'NumMatricula', 'strCodTipoExamen', 'strCodEquiv',
                  'bytAcumulado', 'bytNota', 'dcParcial1', 'dcParcial2'}
    faltantes = requeridas - set(df.columns)
    if faltantes:
        raise ValueError(f"El archivo no tiene los campos: {sorted(faltantes)}")
    return df


# ── Preparación ──────────────────────────────────────────────
def preparar(df):
    """Filtra las carreras del modelo y calcula la nota en escala 0-10."""
    reg = df[df['CodCarrera'].isin(CARRERAS)].copy()
    reg['strCedula'] = normalizar_cedula(reg['strCedula'])
    for c in ['bytAcumulado', 'bytNota', 'dcParcial1', 'dcParcial2', 'NumMatricula']:
        reg[c] = pd.to_numeric(reg[c], errors='coerce')
    reg['nivel'] = pd.to_numeric(reg['strCodNivel'], errors='coerce')
    reg['nota_10'] = np.select(
        [reg['strCodTipoExamen'] == 'PRI', reg['strCodTipoExamen'] == 'PAR'],
        [(reg['bytAcumulado'] + reg['bytNota']) / 4,
         (reg['dcParcial1'] + reg['dcParcial2']) / 2],
        default=np.nan)
    return reg


def resultado_por_materia(reg):
    """Un registro por estudiante, carrera, período y materia (resultado definitivo)."""
    return reg.groupby(CLAVE + ['strCodPeriodo', 'CodMateria']).agg(
        aprobada=('strCodEquiv', lambda x: float(x.isin(['A', 'E']).any())),
        nota_10=('nota_10', 'max'),
        num_matricula=('NumMatricula', 'max'),
    ).reset_index()


def calcular_variables(mat):
    """Variables predictoras por estudiante, igual que en la Fase 3."""
    v = mat.groupby(CLAVE).agg(
        total_materias=('aprobada', 'size'),
        materias_aprobadas=('aprobada', 'sum'),
        nota_promedio=('nota_10', 'mean'),
        tiene_segunda_matricula=('num_matricula', lambda x: int((x >= 2).any())),
        tiene_tercera_matricula=('num_matricula', lambda x: int((x >= 3).any())),
    ).reset_index()
    # mismo redondeo que en la construcción de los conjuntos de entrenamiento
    v['pct_aprobacion'] = (v['materias_aprobadas'] / v['total_materias'] * 100).round(2)
    v['nota_promedio'] = v['nota_promedio'].round(2)
    return v


def periodos_disponibles(reg):
    return sorted(reg['strCodPeriodo'].unique())


# ── Evaluación ───────────────────────────────────────────────
def evaluar(reg, periodo, momento, modelos, info, calibrador, umbral_alto=0.75):
    """
    Evalúa a los estudiantes matriculados en `periodo`.
    Devuelve (resultados, no_evaluados).
    """
    actuales = reg[reg['strCodPeriodo'] == periodo][CLAVE].drop_duplicates()
    hasta = reg[(reg['strCodPeriodo'] <= periodo)].merge(actuales, on=CLAVE)

    # Perfil del modelo: inicia en primer nivel y cursa su primer período en primera matrícula
    primer_per = hasta.groupby(CLAVE)['strCodPeriodo'].min().rename('primer_periodo')
    hasta = hasta.merge(primer_per.reset_index(), on=CLAVE)
    prim = hasta[hasta['strCodPeriodo'] == hasta['primer_periodo']]
    perfil = prim.groupby(CLAVE).agg(nivel_ingreso=('nivel', 'min'), mat_max=('NumMatricula', 'max')).reset_index()
    perfil['en_perfil'] = (perfil['nivel_ingreso'] == 1) & (perfil['mat_max'] == 1)

    # Semestres cursados antes del período seleccionado
    previas = resultado_por_materia(hasta[hasta['strCodPeriodo'] < periodo])
    n_prev = previas.groupby(CLAVE)['strCodPeriodo'].nunique().rename('semestres_previos')

    est = (actuales.merge(perfil[CLAVE + ['en_perfil']], on=CLAVE, how='left')
                   .merge(n_prev.reset_index(), on=CLAVE, how='left'))
    est['semestres_previos'] = est['semestres_previos'].fillna(0).astype(int)
    est['semestre_en_curso'] = est['semestres_previos'] + 1
    est['modelo'] = est['semestres_previos'] if momento == INICIO else est['semestre_en_curso']

    est['motivo'] = None
    est.loc[~est['en_perfil'].fillna(False), 'motivo'] = MOTIVOS['perfil']
    if momento == INICIO:
        est.loc[est['motivo'].isna() & (est['semestres_previos'] == 0), 'motivo'] = MOTIVOS['primero']
    est.loc[est['motivo'].isna() & (est['modelo'] > SEMESTRE_MAX), 'motivo'] = MOTIVOS['alcance']

    # Materias que entran al cálculo
    candidatos = est[est['motivo'].isna()][CLAVE]
    mat = previas.merge(candidatos, on=CLAVE)
    if momento == MEDIO_CICLO:
        cur = hasta[(hasta['strCodPeriodo'] == periodo) & (hasta['strCodTipoExamen'] == 'PAR')
                    & hasta['dcParcial1'].notna()].merge(candidatos, on=CLAVE)
        cur = cur.groupby(CLAVE + ['strCodPeriodo', 'CodMateria']).agg(
            dcParcial1=('dcParcial1', 'max'), num_matricula=('NumMatricula', 'max')).reset_index()
        if len(cur):
            cur['aprobada'] = calibrador.predict_proba(cur[['dcParcial1']])[:, 1]
            cur['nota_10'] = cur['dcParcial1']
        con_parcial = cur[CLAVE].drop_duplicates()
        sin = candidatos.merge(con_parcial, on=CLAVE, how='left', indicator=True)
        sin = sin[sin['_merge'] == 'left_only'][CLAVE]
        est = est.merge(sin.assign(_sin=True), on=CLAVE, how='left')
        est.loc[est['motivo'].isna() & est['_sin'].fillna(False), 'motivo'] = MOTIVOS['sin_parcial']
        est = est.drop(columns='_sin')
        if len(cur):
            mat = pd.concat([mat, cur[mat.columns]], ignore_index=True)

    variables = calcular_variables(mat)
    est = est.merge(variables, on=CLAVE, how='left')
    est.loc[est['motivo'].isna() & est['nota_promedio'].isna(), 'motivo'] = MOTIVOS['sin_notas']

    # Predicción con el modelo de cada semestre
    est['probabilidad'] = np.nan
    for k, modelo in modelos.items():
        idx = est['motivo'].isna() & (est['modelo'] == k)
        if idx.any():
            est.loc[idx, 'probabilidad'] = modelo.predict_proba(est.loc[idx, info[k]['variables']])[:, 1]

    evaluados = est[est['probabilidad'].notna()].copy()
    evaluados['nivel_riesgo'] = np.select(
        [evaluados['probabilidad'] >= umbral_alto, evaluados['probabilidad'] >= UMBRAL_RIESGO],
        ['Alto', 'Medio'], default='Bajo')
    # Confiabilidad del modelo aplicado (regla de la Fase 5: AUC >= 0,80 y >= 10 desertores en prueba)
    evaluados['confiabilidad'] = evaluados['modelo'].map(
        lambda k: 'Adecuada' if info[int(k)].get('confiable', True) else 'Baja')
    no_evaluados = est[est['probabilidad'].isna()][CLAVE + ['semestre_en_curso', 'motivo']].copy()
    return evaluados, no_evaluados


def tiene_parcial(reg, periodo):
    """Indica si el período tiene cargadas notas del primer parcial."""
    p = reg[reg['strCodPeriodo'] == periodo]
    return bool(((p['strCodTipoExamen'] == 'PAR') & p['dcParcial1'].notna()).any())


# ── Validación retrospectiva ─────────────────────────────────
def leer_graduados(fuente, nombre=''):
    """Lee el registro de graduados (Excel o CSV) y devuelve strCedula y CodCarrera.
    Acepta el archivo de la DTIC sin encabezados: la columna de cédula y la de carrera
    se reconocen por su contenido."""
    leer = ((lambda h: pd.read_csv(fuente, dtype=str, sep=None, engine='python', header=h))
            if str(nombre).lower().endswith('.csv') else (lambda h: pd.read_excel(fuente, dtype=str, header=h)))
    g = leer(0)
    g.columns = [str(c).lower().strip() for c in g.columns]
    col_ced = next((c for c in ['cedula', 'cédula', 'strcedula', 'identificacion', 'identificación', 'identificador']
                    if c in g.columns), None)
    col_car = next((c for c in ['codcarrera', 'carrera', 'cod_carrera', 'codigo_carrera'] if c in g.columns), None)
    if col_ced is None:
        # Sin encabezados: se vuelve a leer y se identifican las columnas por su contenido
        if hasattr(fuente, 'seek'):
            fuente.seek(0)
        g = leer(None)
        es_ced = {c: g[c].astype(str).str.fullmatch(r'\d{9}-?\d').mean() for c in g.columns}
        col_ced = max(es_ced, key=es_ced.get)
        if es_ced[col_ced] < 0.8:
            raise ValueError("No se encontró una columna de cédulas.")
        es_car = {c: g[c].isin(CARRERAS).mean() for c in g.columns}
        col_car = max(es_car, key=es_car.get) if max(es_car.values()) > 0 else None
    out = pd.DataFrame({'strCedula': normalizar_cedula(g[col_ced])})
    if col_car is not None:
        out['CodCarrera'] = g[col_car].astype(str).str.strip()
    return out.dropna(subset=['strCedula']).drop_duplicates()


def normalizar_cedula(serie):
    """Quita espacios, decimales y el guion (061234567-8 -> 0612345678), y recupera el cero inicial que Excel elimina (9 dígitos -> 10)."""
    s = (serie.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
         .str.replace(r'^(\d{9})-(\d)$', r'\1\2', regex=True))
    s = s.where(~(s.str.fullmatch(r'\d{9}')), '0' + s)
    return s.replace({'nan': None, '': None})


def estado_real(reg, graduados=None):
    """Estado de cada estudiante y carrera después del período evaluado.
    - Sigue estudiando: tiene matrícula en el último período del historial.
    - Graduado: figura en el registro de graduados de su carrera.
    - Desertó: lleva dos o más períodos consecutivos sin matrícula (definición SPADIES del Capítulo II).
    - Sin confirmar: solo le falta el último período; pudo haber pausado un semestre."""
    periodos = sorted(reg['strCodPeriodo'].unique())
    ultimo = periodos[-1]
    penultimo = periodos[-2] if len(periodos) > 1 else ultimo
    tray = reg.groupby(CLAVE)['strCodPeriodo'].agg(primer_periodo='min', ultimo_periodo='max').reset_index()
    tray['estado_real'] = np.where(tray['ultimo_periodo'] == ultimo, 'Sigue estudiando', 'Sin matrícula')
    if graduados is not None and len(graduados):
        llave = CLAVE if 'CodCarrera' in graduados.columns else ['strCedula']
        g = graduados[llave].drop_duplicates().assign(_grad=True)
        tray = tray.merge(g, on=llave, how='left')
        grad = tray['_grad'].fillna(False).astype(bool)
        sin = tray['estado_real'] == 'Sin matrícula'
        tray.loc[sin & grad, 'estado_real'] = 'Graduado'
        tray.loc[sin & ~grad & (tray['ultimo_periodo'] == penultimo), 'estado_real'] = 'Sin confirmar'
        tray.loc[sin & ~grad & (tray['ultimo_periodo'] < penultimo), 'estado_real'] = 'Desertó'
        tray = tray.drop(columns='_grad')
    return tray


MINIMO_CASOS = 10   # mismo mínimo de la regla de confiabilidad de los modelos


def validacion_retrospectiva(evaluados, reg, graduados=None, ultima_cohorte=ULTIMA_COHORTE_ENTRENAMIENTO):
    """Compara el riesgo predicho con lo que pasó después. Devuelve (tabla, resumen)."""
    tray = estado_real(reg, graduados)
    t = evaluados.merge(tray, on=CLAVE, how='left')
    t['cohorte_entrenamiento'] = t['primer_periodo'] <= ultima_cohorte
    t['predicho_riesgo'] = t['probabilidad'] >= UMBRAL_RIESGO
    fuera_entr = ~t['cohorte_entrenamiento']
    res = t[fuera_entr & t['estado_real'].isin(['Desertó', 'Graduado'])]
    des = res['estado_real'] == 'Desertó'
    r = {
        'evaluados': len(t),
        'excluidos_entrenamiento': int(t['cohorte_entrenamiento'].sum()),
        'siguen': int((fuera_entr & (t['estado_real'] == 'Sigue estudiando')).sum()),
        'sin_confirmar': int((fuera_entr & (t['estado_real'] == 'Sin confirmar')).sum()),
        'resueltos': len(res),
        'desertores': int(des.sum()),
        'graduados': int((~des).sum()),
        'VP': int((des & res['predicho_riesgo']).sum()),
        'FN': int((des & ~res['predicho_riesgo']).sum()),
        'FP': int((~des & res['predicho_riesgo']).sum()),
        'VN': int((~des & ~res['predicho_riesgo']).sum()),
        'alto': int((res['nivel_riesgo'] == 'Alto').sum()),
        'alto_desertaron': int(((res['nivel_riesgo'] == 'Alto') & des).sum()),
        'con_graduados': graduados is not None and len(graduados) > 0,
    }
    r['suficiente'] = r['desertores'] >= MINIMO_CASOS and r['graduados'] >= MINIMO_CASOS
    return t, r


def desglose_sensibilidad(t, reg, periodo):
    """Recuperación (recall) de los desertores por distancia entre el período evaluado y la última matrícula del desertor,
    y por semestre en curso. Solo desertores fuera de las cohortes de entrenamiento."""
    periodos = sorted(reg['strCodPeriodo'].unique())
    pos = {p: i for i, p in enumerate(periodos)}
    d = t[~t['cohorte_entrenamiento'] & (t['estado_real'] == 'Desertó')].copy()
    if d.empty:
        return None, None
    d['distancia'] = d['ultimo_periodo'].map(pos) - pos[periodo]
    d['Abandonó'] = pd.cut(d['distancia'], bins=[-1, 0, 2, 4, 1000],
                           labels=['Al terminar este período', '1 a 2 períodos después',
                                   '3 a 4 períodos después', '5 o más períodos después'])

    def resumir(g):
        n, k = len(g), int(g['predicho_riesgo'].sum())
        return pd.Series({'Desertores': n, 'Detectados': k,
                          'Recuperación': f"{k} / {n} = {k / n * 100:.1f} %" if n else '—'})
    por_dist = (d.groupby('Abandonó', observed=True)[['predicho_riesgo']]
                 .apply(resumir).reset_index())
    por_sem = (d.groupby('semestre_en_curso')[['predicho_riesgo']].apply(resumir)
                .reset_index().rename(columns={'semestre_en_curso': 'Semestre en curso'}))
    por_sem['Semestre en curso'] = por_sem['Semestre en curso'].astype(int)
    return por_dist, por_sem


def perfil_por_grupo(t):
    """Rendimiento promedio, en el momento de la predicción, de desertores detectados,
    desertores no detectados y graduados (fuera de las cohortes de entrenamiento)."""
    d = t[~t['cohorte_entrenamiento'] & t['estado_real'].isin(['Desertó', 'Graduado'])].copy()
    if d.empty:
        return None
    d['Grupo'] = np.select(
        [(d['estado_real'] == 'Desertó') & d['predicho_riesgo'],
         (d['estado_real'] == 'Desertó') & ~d['predicho_riesgo']],
        ['Desertores detectados', 'Desertores no detectados'], default='Graduados')
    orden = ['Desertores detectados', 'Desertores no detectados', 'Graduados']
    p = d.groupby('Grupo').agg(Estudiantes=('strCedula', 'size'),
                               aprob=('pct_aprobacion', 'mean'),
                               nota=('nota_promedio', 'mean'),
                               materias=('total_materias', 'mean')).reindex(orden).dropna(subset=['Estudiantes'])
    p['Estudiantes'] = p['Estudiantes'].astype(int)
    return p.rename(columns={'aprob': 'Aprobación promedio (%)', 'nota': 'Nota promedio',
                             'materias': 'Materias cursadas (promedio)'}).round(2).reset_index()
