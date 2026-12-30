"""
Reentrenamiento de los modelos con los datos guardados en el sistema.

Reproduce el procedimiento de los notebooks del trabajo de titulación:
  - Fase 2/3 (Objetivo 2): estado final, cohortes, estudiantes nuevos, conjuntos por
    semestre (1 a 9), división 70/30 estratificada y selección de variables (redundancia y VIF).
  - Fase 4 (Objetivo 3): Regresión Logística, Random Forest y XGBoost en un pipeline con
    StandardScaler, búsqueda de hiperparámetros con GridSearchCV y validación cruzada de 5 pliegues.
  - Fase 5 (Objetivo 4): selección por AUC de validación cruzada con preferencia por el modelo
    más simple, regla de confiabilidad y calibrador del primer parcial.

Los modelos nuevos se guardan como candidatos; solo reemplazan a los actuales cuando el
administrador lo confirma, y antes se guarda un respaldo.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import motor

K = motor.CLAVE                       # ['strCedula', 'CodCarrera']
SEMESTRES = list(range(1, 10))
ORDEN = ['total_materias', 'pct_aprobacion', 'nota_promedio',
         'tiene_segunda_matricula', 'tiene_tercera_matricula']
PERIODOS_SEGUIMIENTO = 12             # P0033 -> P0045 en la tesis
SIMPLICIDAD = ['Regresión Logística', 'Random Forest', 'XGBoost']
ARCHIVO_META = 'modelos_entrenamiento.json'


def xgboost_disponible():
    try:
        import xgboost  # noqa: F401
        return True
    except ImportError:
        return False


# ── Fase 2: estado final por trayectoria ─────────────────────
def ultimo_periodo_completo(reg):
    """Último período con notas finales (strCodEquiv) cargadas."""
    con_final = reg[reg['strCodEquiv'].notna() & (reg['strCodEquiv'].astype(str).str.strip() != '')]
    return con_final['strCodPeriodo'].max()


def etiquetas(reg, graduados, ultimo):
    """Activo si tiene matrícula en el último período; si no, graduado cuando figura en el
    registro de graduados de su carrera, y desertor en caso contrario (regla de la Fase 2)."""
    tray = reg.groupby(K)['strCodPeriodo'].agg(primer_periodo='min', ultimo_periodo='max').reset_index()
    prim = reg.merge(tray[K + ['primer_periodo']], on=K)
    prim = prim[prim['strCodPeriodo'] == prim['primer_periodo']]
    tray = tray.merge(prim.groupby(K)['nivel'].min().rename('nivel_ingreso').reset_index(), on=K, how='left')

    llave = K if 'CodCarrera' in graduados.columns else ['strCedula']
    tray = tray.merge(graduados[llave].drop_duplicates().assign(_grad=True), on=llave, how='left')
    tray['estado'] = np.where(tray['ultimo_periodo'] == ultimo, 'Activo',
                              np.where(tray['_grad'].fillna(False).astype(bool), 'Graduado', 'Desertor'))
    return tray.drop(columns='_grad')


# ── Fase 3: variables y conjuntos por semestre ───────────────
def construir_variables(mat):
    """Misma función de la celda 2 del Objetivo 2."""
    v = mat.groupby(K).agg(
        total_periodos=('strCodPeriodo', 'nunique'),
        total_materias=('aprobada', 'size'),
        materias_aprobadas=('aprobada', 'sum'),
        nota_promedio=('nota_10', 'mean'),
        tiene_segunda_matricula=('num_matricula', lambda x: int((x >= 2).any())),
        tiene_tercera_matricula=('num_matricula', lambda x: int((x >= 3).any())),
    ).reset_index()
    v['materias_reprobadas'] = v['total_materias'] - v['materias_aprobadas']
    v['pct_aprobacion'] = (v['materias_aprobadas'] / v['total_materias'] * 100).round(2)
    v['nota_promedio'] = v['nota_promedio'].round(2)
    return v


def calcular_vif(X):
    vif = {}
    for col in X.columns:
        otras = X.drop(columns=col)
        r2 = LinearRegression().fit(otras, X[col]).score(otras, X[col])
        vif[col] = np.inf if r2 >= 0.999999 else 1 / (1 - r2)
    return pd.Series(vif).round(2)


def seleccionar(train, variables, umbral=10):
    """Paso 1: redundancias exactas. Paso 2: VIF iterativo (> 10)."""
    vars_sel = [v for v in variables if v not in ['materias_aprobadas', 'materias_reprobadas']]
    while len(vars_sel) > 1:
        vif = calcular_vif(train[vars_sel])
        if vif.max() <= umbral:
            break
        vars_sel.remove(vif.idxmax())
    return vars_sel


def construir_conjuntos(raw, graduados):
    """Devuelve los conjuntos por semestre, los conteos y la información de las cohortes."""
    reg = motor.preparar(raw)
    ultimo = ultimo_periodo_completo(reg)
    reg = reg[reg['strCodPeriodo'] <= ultimo]
    periodos = sorted(reg['strCodPeriodo'].unique())
    if len(periodos) <= PERIODOS_SEGUIMIENTO:
        raise ValueError(f"Se necesitan más de {PERIODOS_SEGUIMIENTO} períodos con notas finales.")
    ultima_cohorte = periodos[len(periodos) - 1 - PERIODOS_SEGUIMIENTO]

    tray = etiquetas(reg, graduados, ultimo)
    tray = tray[tray['estado'] != 'Activo']
    tray['etiqueta'] = (tray['estado'] == 'Desertor').astype(int)
    cohortes = tray[(tray['nivel_ingreso'] == 1) & (tray['primer_periodo'] <= ultima_cohorte)][K + ['etiqueta']]

    mat = motor.resultado_por_materia(reg)
    mat_coh = mat.merge(cohortes[K], on=K)
    mat_coh['semestre'] = mat_coh.groupby(K)['strCodPeriodo'].rank(method='dense').astype(int)
    nuevos = mat_coh[mat_coh['semestre'] == 1].groupby(K)['num_matricula'].max().eq(1)
    n_sem = mat_coh.groupby(K)['semestre'].max()
    info = cohortes.set_index(K).join(nuevos.rename('nuevo')).join(n_sem.rename('n_semestres')).reset_index()
    info = info[info['nuevo'].fillna(False).astype(bool)]

    conjuntos, conteos = {}, []
    for k in SEMESTRES:
        est = info[info['n_semestres'] >= k][K + ['etiqueta']]
        mat_k = mat_coh[mat_coh['semestre'] <= k].merge(est[K], on=K)
        df_k = est.merge(construir_variables(mat_k), on=K).drop(columns=['total_periodos'])
        if k == 1:
            df_k = df_k.drop(columns=['tiene_segunda_matricula', 'tiene_tercera_matricula'])
        df_k = df_k.sort_values(K).reset_index(drop=True)
        conjuntos[k] = df_k
        conteos.append({'Semestre': k, 'Estudiantes': len(df_k),
                        'Desertores': int(df_k['etiqueta'].sum()),
                        'Graduados': int((df_k['etiqueta'] == 0).sum())})

    datos = {'periodo_inicial': periodos[0], 'ultima_cohorte': ultima_cohorte, 'ultimo_periodo': ultimo}
    return conjuntos, pd.DataFrame(conteos), datos, reg, mat


# ── Fase 4: modelos ──────────────────────────────────────────
def definir_modelos(y):
    """Mismos pipelines y cuadrículas de la celda 2 del Objetivo 3."""
    from xgboost import XGBClassifier
    peso_xgb = (y == 0).sum() / (y == 1).sum()
    return {
        'Regresión Logística': (
            Pipeline([('escalador', StandardScaler()),
                      ('modelo', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))]),
            {'modelo__C': [0.01, 0.1, 1, 10]}),
        'Random Forest': (
            Pipeline([('escalador', StandardScaler()),
                      ('modelo', RandomForestClassifier(class_weight='balanced', random_state=42))]),
            {'modelo__n_estimators': [100, 300], 'modelo__max_depth': [3, 5, None],
             'modelo__min_samples_leaf': [1, 5, 10]}),
        'XGBoost': (
            Pipeline([('escalador', StandardScaler()),
                      ('modelo', XGBClassifier(eval_metric='logloss', scale_pos_weight=peso_xgb, random_state=42))]),
            {'modelo__n_estimators': [100, 300], 'modelo__max_depth': [2, 3, 5],
             'modelo__learning_rate': [0.05, 0.1]}),
    }


def elegir(filas):
    """Mayor AUC de validación cruzada; si la diferencia con otro es menor que la desviación
    estándar del mejor, se prefiere el más simple."""
    mejor = max(filas, key=lambda f: f['auc_cv'])
    equivalentes = [f for f in filas if (mejor['auc_cv'] - f['auc_cv']) < mejor['auc_cv_desv']]
    for m in SIMPLICIDAD:
        for f in equivalentes:
            if f['algoritmo'] == m:
                return f
    return mejor


def entrenar_calibrador(reg, mat):
    """Probabilidad de aprobar según el primer parcial (celda 9 del Objetivo 4), con todos los
    períodos del esquema por parciales que ya tienen notas finales."""
    tray = reg.groupby(K)['strCodPeriodo'].min().rename('primer_periodo').reset_index()
    prim = reg.merge(tray, on=K)
    prim = prim[prim['strCodPeriodo'] == prim['primer_periodo']]
    perfil = prim.groupby(K).agg(nivel=('nivel', 'min'), mat_max=('NumMatricula', 'max')).reset_index()
    ingreso = perfil[(perfil['nivel'] == 1) & (perfil['mat_max'] == 1)][K]

    p1 = (reg[(reg['strCodTipoExamen'] == 'PAR') & reg['dcParcial1'].notna()]
          .groupby(K + ['strCodPeriodo', 'CodMateria'])['dcParcial1'].max().reset_index())
    cal = mat.merge(ingreso, on=K).merge(p1, on=K + ['strCodPeriodo', 'CodMateria'])
    if len(cal) < 100 or cal['aprobada'].nunique() < 2:
        return None, 0, None
    modelo = LogisticRegression().fit(cal[['dcParcial1']], cal['aprobada'].astype(int))
    rango = f"{cal['strCodPeriodo'].min()} a {cal['strCodPeriodo'].max()}"
    return modelo, len(cal), rango


def reentrenar(raw, graduados, progreso=lambda f, t: None):
    """Ejecuta todo el procedimiento. Devuelve un diccionario con los resultados."""
    if not xgboost_disponible():
        raise RuntimeError("Instala xgboost para reentrenar con los tres algoritmos de la metodología.")
    conjuntos, conteos, datos, reg, mat = construir_conjuntos(raw, graduados)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    modelos, info, filas_resumen, filas_todos = {}, {}, [], []
    for i, k in enumerate(SEMESTRES):
        progreso(i / len(SEMESTRES), f"Entrenando los modelos del semestre {k} de {len(SEMESTRES)}...")
        df = conjuntos[k]
        if df['etiqueta'].nunique() < 2 or df['etiqueta'].value_counts().min() < 5:
            raise ValueError(f"El semestre {k} no tiene suficientes desertores y graduados para entrenar.")
        variables = [c for c in df.columns if c not in K + ['etiqueta']]
        train, test = train_test_split(df, test_size=0.30, random_state=42, stratify=df['etiqueta'])
        seleccion = seleccionar(train, variables)
        vars_k = [v for v in ORDEN if v in seleccion]
        X, y = train[vars_k], train['etiqueta']
        Xt, yt = test[vars_k], test['etiqueta']

        candidatos = []
        for nombre, (pipeline, cuadricula) in definir_modelos(y).items():
            busqueda = GridSearchCV(pipeline, cuadricula, scoring='roc_auc', cv=cv, n_jobs=-1).fit(X, y)
            mejor = busqueda.best_estimator_
            res = cross_validate(mejor, X, y, cv=cv, scoring='roc_auc')
            prob = mejor.predict_proba(Xt)[:, 1]
            pred = (prob >= 0.5).astype(int)
            vp, fn, fp, vn = confusion_matrix(yt, pred, labels=[1, 0]).ravel()
            f = {'semestre': k, 'algoritmo': nombre, 'modelo': mejor,
                 'hiperparametros': {p.replace('modelo__', ''): v for p, v in busqueda.best_params_.items()},
                 'auc_cv': round(res['test_score'].mean(), 3), 'auc_cv_desv': round(res['test_score'].std(), 3),
                 'auc_prueba': round(roc_auc_score(yt, prob), 3),
                 'exactitud_balanceada': round(balanced_accuracy_score(yt, pred), 3),
                 'VP': int(vp), 'FN': int(fn), 'FP': int(fp), 'VN': int(vn)}
            candidatos.append(f)
            filas_todos.append({c: f[c] for c in ['semestre', 'algoritmo', 'auc_cv', 'auc_cv_desv', 'auc_prueba']})

        sel = elegir(candidatos)
        des_prueba = sel['VP'] + sel['FN']
        confiable = bool(sel['auc_prueba'] >= 0.80 and des_prueba >= 10)
        modelos[k] = sel['modelo']
        info[k] = {'algoritmo': sel['algoritmo'], 'variables': vars_k, 'umbral': 0.5,
                   'auc_prueba': float(sel['auc_prueba']), 'desertores_prueba': int(des_prueba),
                   'confiable': confiable, 'auc_cv': float(sel['auc_cv']),
                   'auc_cv_desv': float(sel['auc_cv_desv']),
                   'hiperparametros': {p: (v if not isinstance(v, np.generic) else v.item())
                                       for p, v in sel['hiperparametros'].items()},
                   'estudiantes': len(df), 'entrenamiento': len(train), 'prueba': len(test)}
        filas_resumen.append({'Semestre': k, 'Algoritmo': sel['algoritmo'], 'AUC validación cruzada': sel['auc_cv'],
                              'AUC prueba': sel['auc_prueba'], 'Exactitud balanceada': sel['exactitud_balanceada'],
                              'Desertores en prueba': des_prueba,
                              'Confiabilidad': 'Adecuada' if confiable else 'Baja'})

    progreso(0.98, "Entrenando el calibrador del primer parcial...")
    calibrador, n_cal, rango_cal = entrenar_calibrador(reg, mat)
    progreso(1.0, "Listo.")
    datos.update({'fecha': datetime.now().strftime('%Y-%m-%d %H:%M'),
                  'calibrador_materias': n_cal, 'calibrador_periodos': rango_cal})
    return {'modelos': modelos, 'info': info, 'calibrador': calibrador, 'datos': datos,
            'conteos': conteos, 'resumen': pd.DataFrame(filas_resumen), 'todos': pd.DataFrame(filas_todos)}


# ── Guardar, aplicar y restaurar ─────────────────────────────
def guardar_modelos(carpeta, modelos, info, calibrador, datos, calibrador_actual=None):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    for k, m in modelos.items():
        joblib.dump(m, carpeta / f'modelo_final_semestre_{k}.pkl')
    with open(carpeta / 'modelos_sistema_info.json', 'w', encoding='utf-8') as f:
        json.dump({str(k): v for k, v in info.items()}, f, ensure_ascii=False, indent=2)
    if calibrador is not None:
        joblib.dump(calibrador, carpeta / 'calibrador_primer_parcial.pkl')
    elif calibrador_actual is not None and Path(calibrador_actual).exists():
        shutil.copy2(calibrador_actual, carpeta / 'calibrador_primer_parcial.pkl')
    with open(carpeta / ARCHIVO_META, 'w', encoding='utf-8') as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)


def leer_meta(carpeta):
    p = Path(carpeta) / ARCHIVO_META
    if p.exists():
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    return None


def leer_info(carpeta):
    p = Path(carpeta) / 'modelos_sistema_info.json'
    if not p.exists():
        return None
    with open(p, encoding='utf-8') as f:
        return {int(k): v for k, v in json.load(f).items()}


def aplicar_candidatos(carpeta_modelos, carpeta_candidatos, carpeta_respaldos):
    """Respalda los modelos actuales y los reemplaza por los candidatos."""
    carpeta_modelos, carpeta_candidatos = Path(carpeta_modelos), Path(carpeta_candidatos)
    destino = Path(carpeta_respaldos) / datetime.now().strftime('%Y%m%d_%H%M%S')
    shutil.copytree(carpeta_modelos, destino)
    for archivo in carpeta_candidatos.iterdir():
        shutil.copy2(archivo, carpeta_modelos / archivo.name)
    shutil.rmtree(carpeta_candidatos)
    return destino.name


def lista_respaldos(carpeta_respaldos):
    p = Path(carpeta_respaldos)
    return sorted([d for d in p.iterdir() if d.is_dir()], reverse=True) if p.exists() else []


def restaurar_respaldo(carpeta_modelos, carpeta_respaldos):
    """Vuelve a los modelos anteriores (el respaldo más reciente)."""
    lista = lista_respaldos(carpeta_respaldos)
    if not lista:
        return False
    ultimo = lista[0]
    carpeta_modelos = Path(carpeta_modelos)
    for archivo in carpeta_modelos.iterdir():
        if archivo.is_file():
            archivo.unlink()
    for archivo in ultimo.iterdir():
        shutil.copy2(archivo, carpeta_modelos / archivo.name)
    shutil.rmtree(ultimo)
    return True
