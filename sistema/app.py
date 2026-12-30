import base64
import io
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import motor
import almacen as almacen_mod
import reentrenamiento as reent
from almacen import Almacen
from usuarios import ADMIN, TUTOR, VISUALIZADOR, ROLES, NOMBRE_ROL, PERMISOS, GestorUsuarios, enmascarar

# ── Configuración de página ──────────────────────────────────
_LOGO = Path(__file__).parent / "logo_fie.png"
try:
    from PIL import Image
    _icono = Image.open(_LOGO) if _LOGO.exists() else None
except Exception:
    _icono = None
st.set_page_config(
    page_title="Sistema de Detección Temprana de Deserción — FIE ESPOCH",
    page_icon=_icono,
    layout="wide"
)

# ── Rutas de archivos ────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
CARPETA_MOD   = BASE_DIR / "modelos"
CARPETA_DATOS = BASE_DIR / "datos_sistema"
CARPETA_CAND  = CARPETA_DATOS / "modelos_candidatos"
CARPETA_RESP_MOD = CARPETA_DATOS / "respaldos_modelos"
DEMO_JSON     = BASE_DIR / "historial_demo.json"
LOGO_FIE      = BASE_DIR / "logo_fie.png"

# ── Estilos CSS personalizados ───────────────────────────────
st.markdown("""
<style>
    .header-institucional {
        background: linear-gradient(135deg, #003087 0%, #0055a5 60%, #0077c8 100%);
        padding: 28px 30px; border-radius: 10px; margin-bottom: 24px;
        display: flex; align-items: center; gap: 24px;
        box-shadow: 0 4px 16px rgba(0,48,135,0.4);
    }
    .header-content { display: flex; align-items: center; gap: 24px; }
    .header-texto h1 { color: white !important; font-size: 1.45rem !important; margin: 0 0 4px 0 !important; font-weight: 700 !important; }
    .header-texto p  { color: #b8d4f0 !important; margin: 0 !important; font-size: 0.9rem !important; }
    .metrica-alto  { background:#fff0f0; border-left:5px solid #e53e3e; padding:16px 20px; border-radius:8px; }
    .metrica-medio { background:#fffbeb; border-left:5px solid #d69e2e; padding:16px 20px; border-radius:8px; }
    .metrica-bajo  { background:#f0fff4; border-left:5px solid #38a169; padding:16px 20px; border-radius:8px; }
    .metrica-total { background:#eef2ff; border-left:5px solid #5a67d8; padding:16px 20px; border-radius:8px; }
    .metrica-num   { font-size:2.2rem !important; font-weight:800 !important; margin:0 !important; line-height:1.1 !important; color:#1a202c; }
    .metrica-lbl   { font-size:0.82rem !important; color:#555; margin:4px 0 0 0 !important; }
    .resumen-box { background:#f7fafc; border:1px solid #e2e8f0; border-radius:10px; padding:20px 24px; margin-top:8px; color:#2d3748; }
    .resumen-box h4 { margin-top: 0; color: #2d3748; }
    [data-testid="stSidebar"] { background: #f0f4f8; }
</style>
""", unsafe_allow_html=True)


def img_base64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# ── Header institucional ─────────────────────────────────────
logo_html = (f'<img src="data:image/png;base64,{img_base64(LOGO_FIE)}" '
             f'style="height:70px; filter:brightness(0) invert(1);">') if LOGO_FIE.exists() else ""
st.markdown(
    '<div class="header-institucional"><div class="header-content">'
    f'{logo_html}'
    '<div class="header-texto">'
    '<h1>Sistema de Detección Temprana de Riesgo de Deserción</h1>'
    '<p>Facultad de Informática y Electrónica &nbsp;·&nbsp; Escuela Superior Politécnica de Chimborazo &nbsp;·&nbsp; ESPOCH</p>'
    '</div></div></div>', unsafe_allow_html=True)


def pie():
    st.markdown("---")
    st.caption("Sistema de Detección Temprana de Deserción Estudiantil · Trabajo de Titulación · FIE — ESPOCH, 2026")


# ── Recursos compartidos ─────────────────────────────────────
@st.cache_resource
def cargar_modelos():
    return motor.cargar_modelos(CARPETA_MOD)


@st.cache_resource
def gestor_usuarios():
    return GestorUsuarios(CARPETA_DATOS / "usuarios.json")


@st.cache_resource
def almacen():
    return Almacen(CARPETA_DATOS, DEMO_JSON)


@st.cache_data(show_spinner=False)
def registros_preparados(version):
    """Historial guardado, preparado para el motor. Se recalcula solo si el archivo cambia."""
    return motor.preparar(almacen().cargar())


usuarios = gestor_usuarios()
datos = almacen()


# ════════════════════════════════════════════════════════════
# INICIO DE SESIÓN
# ════════════════════════════════════════════════════════════
def pantalla_login():
    _, centro, _ = st.columns([1, 1.2, 1])
    with centro:
        st.markdown("### Iniciar sesión")
        with st.form("login"):
            usuario = st.text_input("Usuario")
            contrasena = st.text_input("Contraseña", type="password")
            entrar = st.form_submit_button("Ingresar", type="primary", use_container_width=True)
        if entrar:
            sesion = usuarios.verificar(usuario, contrasena)
            if sesion is None:
                st.error("Usuario o contraseña incorrectos.")
            else:
                st.session_state['sesion'] = sesion
                st.rerun()


def pantalla_cambio_obligatorio():
    _, centro, _ = st.columns([1, 1.2, 1])
    with centro:
        st.markdown("### Cambio de contraseña")
        st.info("Por seguridad, debes cambiar la contraseña asignada antes de continuar.")
        with st.form("cambio_obligatorio"):
            nueva = st.text_input("Nueva contraseña", type="password")
            repetir = st.text_input("Repetir la nueva contraseña", type="password")
            guardar = st.form_submit_button("Guardar", type="primary", use_container_width=True)
        if guardar:
            if nueva != repetir:
                st.error("Las contraseñas no coinciden.")
            else:
                try:
                    usuarios.cambiar_contrasena(st.session_state['sesion']['usuario'], nueva)
                    st.session_state['sesion']['debe_cambiar'] = False
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))


if 'sesion' not in st.session_state:
    pantalla_login()
    pie()
    st.stop()

sesion = st.session_state['sesion']
if sesion.get('debe_cambiar'):
    pantalla_cambio_obligatorio()
    pie()
    st.stop()

permisos = PERMISOS[sesion['rol']]
es_admin = permisos['gestionar_datos'] and permisos['gestionar_usuarios']
es_visualizador = not permisos['ver_cedulas']
if es_visualizador:
    # Sin barra de herramientas en las tablas: evita la descarga de datos desde la propia tabla
    st.markdown('<style>[data-testid="stElementToolbar"]{display:none !important;}</style>', unsafe_allow_html=True)


try:
    modelos, info, calibrador = cargar_modelos()
except Exception as e:
    st.error(f"No se pudieron cargar los modelos de la carpeta «modelos»: {e}")
    st.stop()


# ════════════════════════════════════════════════════════════
# BARRA LATERAL
# ════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"**{sesion['usuario']}**  \nRol: {NOMBRE_ROL[sesion['rol']]}")
    if st.button("Cerrar sesión", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    if es_admin:
        st.markdown("---")
        seccion = st.radio("**Sección**", ["Análisis de riesgo", "Gestión de datos", "Usuarios"])
    else:
        seccion = "Análisis de riesgo"


# ════════════════════════════════════════════════════════════
# SECCIÓN: ANÁLISIS DE RIESGO (todos los roles)
# ════════════════════════════════════════════════════════════
def pagina_analisis():
    with st.sidebar:
        st.markdown("---")
        st.markdown("## Configuración")
        momento_lbl = st.radio(
            "**Momento de predicción**",
            options=["Inicio del semestre", "Medio ciclo (tras el primer parcial)"],
            index=0,
            help="Inicio: usa el historial completo hasta el semestre anterior. "
                 "Medio ciclo: agrega el rendimiento del semestre en curso estimado con el primer parcial."
        )
        momento = motor.INICIO if momento_lbl.startswith("Inicio") else motor.MEDIO_CICLO

        st.markdown("---")
        st.markdown("**Niveles de riesgo**")
        umbral_alto = st.slider("Probabilidad mínima para riesgo alto (%)", 55, 95, 75, 5)
        st.caption(f"Bajo: < 50 %  ·  Medio: 50 % – {umbral_alto} %  ·  Alto: ≥ {umbral_alto} %\n\n"
                   "El límite de 50 % corresponde al umbral con el que se evaluaron los modelos.")

        st.markdown("---")
        carrera_filtro = st.selectbox("**Filtrar por carrera**", options=["Todas", "ELAUT", "TELE"])

    if not datos.existe():
        st.warning("Todavía no hay un historial académico cargado. "
                   + ("Cárgalo en la sección «Gestión de datos»." if es_admin
                      else "Solicita al administrador que lo cargue."))
        return

    meta = datos.informacion() or {}
    if datos.es_demo():
        st.info("Datos de demostración anonimizados: los identificadores no corresponden a cédulas reales.")
    st.markdown("### Datos académicos")
    st.caption(f"Historial cargado: {meta.get('fuente', '—')} · {meta.get('registros', 0):,} registros · "
               f"períodos {meta.get('periodo_inicial', '—')} a {meta.get('periodo_final', '—')} · "
               f"actualizado el {meta.get('actualizado', '—')}")

    reg = registros_preparados(datos.version())
    if reg.empty:
        st.error("El historial guardado no contiene registros de las carreras ELAUT o TELE.")
        return

    # Columna de identificación: «Cédula» cuando los identificadores son cédulas de 10 dígitos
    es_cedula = reg['strCedula'].str.fullmatch(r'\d{10}').mean() >= 0.9
    COL_ID = 'Cédula' if es_cedula else 'Identificador'

    periodos = motor.periodos_disponibles(reg)
    ultimo = periodos[-1]
    col_a, col_b = st.columns([3, 2])
    with col_a:
        if es_admin:
            periodo = st.selectbox("**Período académico a evaluar**", options=periodos[::-1], index=0,
                                   help="El período más reciente es el que usan tutores y visualizadores. "
                                        "Los períodos anteriores ya terminaron y se muestran con su validación retrospectiva.")
        else:
            periodo = ultimo
            st.markdown(f"**Período académico:** {periodo} (el más reciente cargado en el sistema)")
    lista_arch = None
    if not es_visualizador:
        with col_b:
            lista_arch = st.file_uploader("Lista de estudiantes (opcional): Excel o CSV con la columna «cedula» "
                                          "y, si se desea, «nombre»", type=["xlsx", "csv"])

    # Si se pide medio ciclo y todavía no hay notas del primer parcial, se usa la predicción de inicio
    if momento == motor.MEDIO_CICLO and not motor.tiene_parcial(reg, periodo):
        st.warning(f"Las notas del primer parcial de {periodo} aún no se han cargado; "
                   "se muestra la predicción de inicio del período.")
        momento, momento_lbl = motor.INICIO, "Inicio del semestre"

    # ── Evaluación ───────────────────────────────────────────────
    with st.spinner("Calculando el riesgo de deserción..."):
        evaluados, no_evaluados = motor.evaluar(reg, periodo, momento, modelos, info, calibrador,
                                                umbral_alto=umbral_alto / 100)

    # Lista del tutor (cédulas y, opcionalmente, nombres)
    lista = None
    if lista_arch is not None:
        try:
            if lista_arch.name.lower().endswith('.csv'):
                lista = pd.read_csv(lista_arch, dtype=str, sep=None, engine='python')
            else:
                lista = pd.read_excel(lista_arch, dtype=str)
            lista.columns = lista.columns.str.lower().str.strip()
            col_id = next(c for c in ['cedula', 'cédula', 'identificador', 'strcedula'] if c in lista.columns)
            cols = [col_id] + (['nombre'] if 'nombre' in lista.columns else [])
            lista = lista[cols].rename(columns={col_id: 'strCedula'})
            lista['strCedula'] = motor.normalizar_cedula(lista['strCedula'])
            lista = lista.dropna(subset=['strCedula']).drop_duplicates('strCedula')
        except Exception:
            st.warning("No se pudo leer la lista. Debe tener una columna «cedula» y, de forma opcional, «nombre».")
            lista = None

    # Filtro por carrera (afecta a todo el dashboard)
    if carrera_filtro != "Todas":
        evaluados = evaluados[evaluados['CodCarrera'] == carrera_filtro]
        no_evaluados = no_evaluados[no_evaluados['CodCarrera'] == carrera_filtro]

    # Filtro por la lista del tutor
    if lista is not None:
        solo_lista = st.checkbox("Mostrar solo los estudiantes de mi lista", value=True)
        if solo_lista:
            ids = set(lista['strCedula'])
            en_periodo = set(reg.loc[reg['strCodPeriodo'] == periodo, 'strCedula'])
            en_historial = set(reg['strCedula'])
            evaluados = evaluados[evaluados['strCedula'].isin(ids)]
            no_evaluados = no_evaluados[no_evaluados['strCedula'].isin(ids)]
            fuera = lista[~lista['strCedula'].isin(en_periodo)][['strCedula']].copy()
            fuera['motivo'] = np.where(
                fuera['strCedula'].isin(en_historial),
                f"No registra matrícula en {periodo} en ELAUT o TELE",
                "No se encuentra en el historial (revisa la cédula; el sistema solo incluye ELAUT y TELE)")
            no_evaluados = pd.concat([no_evaluados, fuera], ignore_index=True)
            st.info(f"Lista cargada: {len(ids)} estudiantes. Evaluados: {evaluados['strCedula'].nunique()}. "
                    f"Matriculados en {periodo} pero no evaluados: {len(no_evaluados) - len(fuera)}. "
                    f"Sin matrícula en {periodo} o no encontrados en el historial: {len(fuera)}. "
                    "El motivo de cada uno está al final de la página.")

    total = len(evaluados)
    alto  = int((evaluados['nivel_riesgo'] == 'Alto').sum())
    medio = int((evaluados['nivel_riesgo'] == 'Medio').sum())
    bajo  = int((evaluados['nivel_riesgo'] == 'Bajo').sum())
    pct = lambda n: round(n / total * 100, 1) if total else 0

    st.success(f"Período **{periodo}** · {momento_lbl.lower()} · **{total} estudiantes evaluados**"
               f" y {len(no_evaluados)} no evaluados (ver motivos al final de la página)"
               f"{' · carrera ' + carrera_filtro if carrera_filtro != 'Todas' else ''}")

    if total == 0:
        st.warning("Ningún estudiante pudo evaluarse con los criterios seleccionados. Revisa los motivos más abajo.")
    else:
        # ════════════════════════════════════════════════════════
        # DASHBOARD
        # ════════════════════════════════════════════════════════
        st.markdown("---")
        st.markdown(f"### Dashboard — {momento_lbl} · Período {periodo}")

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metrica-alto"><p class="metrica-num">{alto}</p>'
                    f'<p class="metrica-lbl">Riesgo alto (≥ {umbral_alto} %)</p></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metrica-medio"><p class="metrica-num">{medio}</p>'
                    f'<p class="metrica-lbl">Riesgo medio (50 % – {umbral_alto} %)</p></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metrica-bajo"><p class="metrica-num">{bajo}</p>'
                    f'<p class="metrica-lbl">Riesgo bajo (&lt; 50 %)</p></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metrica-total"><p class="metrica-num">{pct(alto + medio)} %</p>'
                    f'<p class="metrica-lbl">En riesgo: alto + medio ({alto + medio} de {total})</p></div>',
                    unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown("**Estudiantes por nivel de riesgo y semestre en curso**")
            tabla_sem = (evaluados.groupby(['semestre_en_curso', 'nivel_riesgo']).size()
                         .unstack(fill_value=0).reindex(columns=['Alto', 'Medio', 'Bajo'], fill_value=0))
            tabla_sem.index = tabla_sem.index.astype(int).rename('Semestre en curso')   # orden numérico (1, 2, ..., 10)
            st.bar_chart(tabla_sem, color=["#e53e3e", "#d69e2e", "#38a169"])
        with gc2:
            st.markdown("**Distribución de la probabilidad de deserción**")
            vals, bordes = np.histogram(evaluados['probabilidad'] * 100, bins=10, range=(0, 100))
            hist = pd.DataFrame({'Rango (%)': [f"{int(bordes[i])}-{int(bordes[i+1])}" for i in range(10)],
                                 'Estudiantes': vals}).set_index('Rango (%)')
            st.bar_chart(hist)

        # ── Resumen ejecutivo ────────────────────────────────────
        sem_mas = (evaluados[evaluados['nivel_riesgo'] == 'Alto'].groupby('semestre_en_curso').size().idxmax()
                   if alto > 0 else None)
        nota_alto = evaluados.loc[evaluados['nivel_riesgo'] == 'Alto', 'nota_promedio'].mean() if alto > 0 else None
        aprob_alto = evaluados.loc[evaluados['nivel_riesgo'] == 'Alto', 'pct_aprobacion'].mean() if alto > 0 else None
        texto_alto = (f" El semestre con más estudiantes en riesgo alto es el <strong>semestre {sem_mas}</strong>. "
                      f"Los estudiantes en riesgo alto aprueban en promedio el <strong>{aprob_alto:.1f} %</strong> "
                      f"de sus materias, con una nota promedio de <strong>{nota_alto:.2f}</strong> sobre 10.") if alto > 0 else ""
        n_baja = int((evaluados['confiabilidad'] == 'Baja').sum())
        texto_conf = (f" <strong>{n_baja}</strong> de los {total} estudiantes se evaluaron con modelos de "
                      f"confiabilidad baja (semestres avanzados con pocos casos de deserción en los datos de "
                      f"entrenamiento), por lo que sus resultados deben tomarse como referencia.") if n_baja else ""
        grupo = ("de la lista cargada" if lista is not None and solo_lista
                 else f"de {'ELAUT y TELE' if carrera_filtro == 'Todas' else carrera_filtro}")
        st.markdown(f"""
        <div class="resumen-box">
            <h4>Resumen ejecutivo</h4>
            <p>
            En el período <strong>{periodo}</strong> ({momento_lbl.lower()}) se evaluó a <strong>{total} estudiantes</strong>
            {grupo}.
            Se identificaron <strong>{alto} en riesgo alto</strong> ({pct(alto)} %), <strong>{medio} en riesgo medio</strong>
            ({pct(medio)} %) y <strong>{bajo} en riesgo bajo</strong> ({pct(bajo)} %).
            En total, el <strong>{pct(alto + medio)} %</strong> ({alto + medio} de {total}) supera el umbral de riesgo del modelo.{texto_alto}{texto_conf}
            Se recomienda priorizar el acompañamiento académico de los estudiantes en riesgo alto.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # ════════════════════════════════════════════════════════
        # TABLA DE RESULTADOS
        # ════════════════════════════════════════════════════════
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Resultados por estudiante")

        tabla = evaluados.copy()
        if lista is not None and 'nombre' in lista.columns:
            tabla = tabla.merge(lista[['strCedula', 'nombre']], on='strCedula', how='left')
        if es_visualizador:
            tabla['strCedula'] = tabla['strCedula'].map(enmascarar)
        tabla['Semestres analizados'] = tabla['modelo'].map(lambda k: f"{int(k)} semestre" + ("s" if int(k) > 1 else ""))
        tabla['Probabilidad (%)'] = (tabla['probabilidad'] * 100).round(1)
        tabla['total_materias'] = tabla['total_materias'].astype(int)
        tabla = tabla.rename(columns={
            'strCedula': COL_ID, 'nombre': 'Nombre', 'CodCarrera': 'Carrera',
            'semestre_en_curso': 'Semestre en curso', 'nivel_riesgo': 'Nivel de riesgo',
            'pct_aprobacion': 'Aprobación (%)', 'nota_promedio': 'Nota promedio',
            'total_materias': 'Materias cursadas', 'confiabilidad': 'Confiabilidad del modelo'})
        columnas = ([COL_ID] + (['Nombre'] if 'Nombre' in tabla.columns else []) +
                    ['Carrera', 'Semestre en curso', 'Semestres analizados',
                     'Aprobación (%)', 'Nota promedio', 'Materias cursadas',
                     'Confiabilidad del modelo', 'Probabilidad (%)', 'Nivel de riesgo'])
        tabla = tabla[columnas].sort_values('Probabilidad (%)', ascending=False).reset_index(drop=True)
        tabla.index = tabla.index + 1   # numeración desde 1

        colores = {'Alto': 'background-color:#fff0f0', 'Medio': 'background-color:#fffbeb', 'Bajo': 'background-color:#f0fff4'}
        st.dataframe(
            tabla.style.apply(lambda r: [colores[r['Nivel de riesgo']]] * len(r), axis=1)
                 .format({'Probabilidad (%)': '{:.1f}', 'Aprobación (%)': '{:.1f}', 'Nota promedio': '{:.2f}'}),
            use_container_width=True, height=420)
        st.caption("Semestres analizados: número de semestres del historial del estudiante con los que se calculó su riesgo. "
                   "Aprobación, nota y materias se calculan con esa misma información "
                   "(a medio ciclo, el semestre en curso se estima con la nota del primer parcial). "
                   "Confiabilidad baja: el modelo de ese semestre se evaluó con menos de 10 desertores "
                   "en el conjunto de prueba; su resultado debe tomarse como referencia.")

        if es_visualizador:
            st.caption("Por protección de datos personales, los identificadores se muestran enmascarados "
                       "y la descarga de resultados está disponible solo para tutores y administradores.")
        else:
            st.download_button(
                label="Descargar resultados (.csv)",
                data=tabla.to_csv(index=False).encode('utf-8-sig'),
                file_name=f"riesgo_desercion_{periodo}_{momento}.csv",
                mime="text/csv", type="primary")

        # ── Validación retrospectiva (administrador, períodos terminados) ──
        if es_admin and periodo != ultimo:
            seccion_validacion(evaluados, reg, periodo, ultimo, COL_ID)

    # ── Estudiantes no evaluados ─────────────────────────────────
    if len(no_evaluados):
        with st.expander(f"Estudiantes no evaluados ({len(no_evaluados)})"):
            st.markdown(no_evaluados['motivo'].value_counts().rename_axis('Motivo').reset_index(name='Estudiantes')
                        .to_html(index=False), unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            tabla_ne = no_evaluados[['strCedula', 'CodCarrera', 'semestre_en_curso', 'motivo']].rename(
                columns={'strCedula': COL_ID, 'CodCarrera': 'Carrera',
                         'semestre_en_curso': 'Semestre en curso', 'motivo': 'Motivo'})
            if es_visualizador:
                tabla_ne[COL_ID] = tabla_ne[COL_ID].map(enmascarar)
            tabla_ne['Semestre en curso'] = tabla_ne['Semestre en curso'].astype('Int64')
            tabla_ne = tabla_ne.reset_index(drop=True)
            tabla_ne.index = tabla_ne.index + 1   # numeración desde 1
            st.dataframe(tabla_ne, use_container_width=True, height=250)


def seccion_validacion(evaluados, reg, periodo, ultimo, col_id):
    """Compara el riesgo calculado para un período terminado con lo que pasó después."""
    graduados = datos.cargar_graduados()
    meta_mod = reent.leer_meta(CARPETA_MOD) or {}
    ultima_cohorte = meta_mod.get('ultima_cohorte', motor.ULTIMA_COHORTE_ENTRENAMIENTO)
    t, r = motor.validacion_retrospectiva(evaluados, reg, graduados, ultima_cohorte)
    st.markdown("---")
    st.markdown(f"### Validación retrospectiva del período {periodo}")
    st.caption(f"El período {periodo} ya terminó. Se compara el riesgo que el sistema calcula con la información "
               f"disponible en ese momento con lo que pasó después, según el historial hasta {ultimo}"
               f"{' y el registro de graduados' if r['con_graduados'] else ''}. "
               "Graduado: figura en el registro de graduados de su carrera. Desertó: lleva dos o más períodos "
               "consecutivos sin matrícula (definición SPADIES). Los que solo faltan en el último período quedan "
               "sin confirmar, y los que siguen matriculados todavía no tienen un resultado.")

    if not r['con_graduados']:
        st.info("Para medir los aciertos, carga el registro de graduados en «Gestión de datos». "
                "Sin él no se puede distinguir a un estudiante que se graduó de uno que desertó.")
    elif r['excluidos_entrenamiento'] == r['evaluados']:
        st.info(f"Todos los estudiantes evaluados en este período pertenecen a las cohortes de entrenamiento "
                f"(ingreso hasta {ultima_cohorte}). Sus resultados no sirven como validación, "
                "porque el modelo ya conocía su desenlace. Elige un período posterior.")
    elif r['resueltos'] == 0:
        st.info("Ningún estudiante de este período tiene todavía un resultado conocido fuera de las cohortes "
                "de entrenamiento. Elige un período anterior.")
    else:
        vp, fn, fp, vn = r['VP'], r['FN'], r['FP'], r['VN']
        pct = lambda a, b: a / b * 100 if b else None
        fmt = lambda v: f"{v:.1f} %" if v is not None else "—"
        sens, espec = pct(vp, vp + fn), pct(vn, vn + fp)
        if not r['suficiente']:
            st.warning(f"Pocos casos para una conclusión confiable: el período tiene {r['desertores']} desertores y "
                       f"{r['graduados']} graduados con resultado conocido, y se necesitan al menos "
                       f"{motor.MINIMO_CASOS} de cada uno. Los valores se muestran solo como referencia.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Estudiantes con resultado conocido", r['resueltos'])
        m1.caption(f"{r['desertores']} desertores y {r['graduados']} graduados")
        m2.metric("Desertores detectados (recuperación)", fmt(sens))
        m2.caption(f"{vp} de {vp + fn} desertores tenían riesgo medio o alto ({vp} / {vp + fn})")
        m3.metric("Graduados sin alerta (especificidad)", fmt(espec))
        m3.caption(f"{vn} de {vn + fp} graduados tenían riesgo bajo ({vn} / {vn + fp})")
        m4, m5, _ = st.columns(3)
        bal = (sens + espec) / 2 if sens is not None and espec is not None else None
        m4.metric("Exactitud balanceada", fmt(bal))
        m4.caption(f"Promedio de recuperación y especificidad ({fmt(sens)} + {fmt(espec)}) / 2")
        m5.metric("Acierto de las alertas (precisión)", fmt(pct(vp, vp + fp)))
        m5.caption(f"{vp} de {vp + fp} estudiantes con riesgo medio o alto desertaron ({vp} / {vp + fp}). "
                   f"Referencia: el {fmt(pct(r['desertores'], r['resueltos']))} del grupo desertó "
                   f"({r['desertores']} / {r['resueltos']}); un sistema que marcara a todos en riesgo tendría esa precisión.")

        matriz = pd.DataFrame({'Predicción: en riesgo (medio o alto)': [vp, fp],
                               'Predicción: sin riesgo (bajo)': [fn, vn]},
                              index=['Real: desertó', 'Real: se graduó'])
        st.markdown("**Matriz de confusión del período**")
        st.dataframe(matriz, use_container_width=False)
        por_dist, por_sem = motor.desglose_sensibilidad(t, reg, periodo)
        if por_dist is not None:
            st.markdown("**Desertores detectados según cuándo abandonaron y según el semestre en curso**")
            st.caption("La predicción usa las notas disponibles en este período. Un estudiante que abandonó varios "
                       "períodos después pudo tener todavía un buen rendimiento en este momento.")
            g1, g2 = st.columns(2)
            g1.dataframe(por_dist, use_container_width=True, hide_index=True)
            g2.dataframe(por_sem, use_container_width=True, hide_index=True)
        perfil = motor.perfil_por_grupo(t)
        if perfil is not None:
            st.markdown("**Rendimiento académico en el momento de la predicción**")
            st.caption("Promedios calculados con la misma información que usó el modelo. Si los desertores no "
                       "detectados tienen un rendimiento parecido al de los graduados, no daban señales académicas "
                       "de riesgo en este período.")
            st.dataframe(perfil.style.format({'Aprobación promedio (%)': '{:.1f}', 'Nota promedio': '{:.2f}',
                                              'Materias cursadas (promedio)': '{:.1f}'}),
                         use_container_width=True, hide_index=True)
        if r['alto']:
            st.caption(f"De los {r['alto']} estudiantes en riesgo alto, {r['alto_desertaron']} desertaron "
                       f"({r['alto_desertaron']} / {r['alto']} = {fmt(pct(r['alto_desertaron'], r['alto']))}).")
    st.caption(f"No entran al cálculo {r['excluidos_entrenamiento']} estudiantes de las cohortes de ingreso hasta "
               f"{ultima_cohorte}, porque se usaron para entrenar los modelos; {r['siguen']} que "
               f"siguen estudiando y {r['sin_confirmar']} sin confirmar (solo les falta el último período), porque "
               "todavía no tienen un resultado.")

    with st.expander("Detalle por estudiante"):
        d = t.copy()
        d['Usado en la validación'] = np.where(
            d['cohorte_entrenamiento'], 'No (cohorte de entrenamiento)',
            np.where(d['estado_real'].isin(['Desertó', 'Graduado']), 'Sí', 'No (sin resultado aún)'))
        d['Probabilidad (%)'] = (d['probabilidad'] * 100).round(1)
        d = d.rename(columns={'strCedula': col_id, 'CodCarrera': 'Carrera', 'semestre_en_curso': 'Semestre en curso',
                              'nivel_riesgo': 'Nivel de riesgo', 'estado_real': 'Resultado real',
                              'ultimo_periodo': 'Último período matriculado'})
        d = d[[col_id, 'Carrera', 'Semestre en curso', 'Probabilidad (%)', 'Nivel de riesgo',
               'Resultado real', 'Último período matriculado', 'Usado en la validación']]
        d = d.sort_values('Probabilidad (%)', ascending=False).reset_index(drop=True)
        d.index = d.index + 1
        st.dataframe(d, use_container_width=True, height=300)


# ════════════════════════════════════════════════════════════
# SECCIÓN: GESTIÓN DE DATOS (administrador)
# ════════════════════════════════════════════════════════════
def seccion_reentrenamiento():
    st.markdown("---")
    st.markdown("#### Reentrenamiento de los modelos")
    meta_mod = reent.leer_meta(CARPETA_MOD)
    st.caption("Repite el procedimiento del trabajo de titulación con el historial y el registro de graduados "
               "guardados: conjuntos por semestre (1 a 9) de las cohortes con al menos "
               f"{reent.PERIODOS_SEGUIMIENTO} períodos de seguimiento, división 70/30, selección de variables, "
               "entrenamiento de Regresión Logística, Random Forest y XGBoost con validación cruzada de 5 pliegues, "
               "selección del modelo de cada semestre y regla de confiabilidad. Los modelos nuevos no reemplazan a "
               "los actuales hasta que se confirme.")
    if meta_mod:
        st.caption(f"Modelos en uso: entrenados el {meta_mod['fecha']} con las cohortes {meta_mod['periodo_inicial']} "
                   f"a {meta_mod['ultima_cohorte']} (historial hasta {meta_mod['ultimo_periodo']}).")
    else:
        st.caption("Modelos en uso: los del trabajo de titulación (cohortes P0030 a P0033, historial hasta P0045).")

    if not reent.xgboost_disponible():
        st.warning("Instala xgboost para reentrenar con los tres algoritmos de la metodología.")
        return
    if not datos.existe() or datos.cargar_graduados() is None:
        st.info("Para reentrenar se necesitan el historial y el registro de graduados.")
        return
    if datos.es_demo():
        st.info("El historial de demostración tiene identificadores anonimizados que no se cruzan con el registro "
                "de graduados; el reentrenamiento debe hacerse con el historial real.")

    if st.button("Entrenar con los datos actuales", type="primary"):
        barra = st.progress(0.0, text="Preparando los datos...")
        try:
            r = reent.reentrenar(datos.cargar(), datos.cargar_graduados(),
                                 progreso=lambda f, t: barra.progress(min(f, 1.0), text=t))
            if CARPETA_CAND.exists():
                shutil.rmtree(CARPETA_CAND)
            reent.guardar_modelos(CARPETA_CAND, r['modelos'], r['info'], r['calibrador'], r['datos'],
                                  calibrador_actual=CARPETA_MOD / 'calibrador_primer_parcial.pkl')
            r['conteos'].to_csv(CARPETA_CAND / 'reentrenamiento_conjuntos.csv', index=False, encoding='utf-8-sig')
            r['resumen'].to_csv(CARPETA_CAND / 'reentrenamiento_seleccion.csv', index=False, encoding='utf-8-sig')
            r['todos'].to_csv(CARPETA_CAND / 'reentrenamiento_algoritmos.csv', index=False, encoding='utf-8-sig')
            barra.empty()
            st.success("Entrenamiento terminado. Revisa la comparación antes de usar los modelos nuevos.")
        except Exception as e:
            barra.empty()
            st.error(f"No se pudo reentrenar. Detalle: {e}")

    # ── Modelos candidatos ──
    info_nueva = reent.leer_info(CARPETA_CAND)
    if info_nueva:
        meta_n = reent.leer_meta(CARPETA_CAND)
        info_act = reent.leer_info(CARPETA_MOD) or {}
        st.markdown("**Modelos nuevos pendientes de confirmación**")
        st.caption(f"Entrenados el {meta_n['fecha']} · cohortes {meta_n['periodo_inicial']} a {meta_n['ultima_cohorte']} · "
                   f"historial hasta {meta_n['ultimo_periodo']} (último período con notas finales)"
                   + (f" · calibrador con {meta_n['calibrador_materias']:,} materias ({meta_n['calibrador_periodos']})"
                      if meta_n.get('calibrador_materias') else " · se conserva el calibrador actual"))

        conteos = pd.read_csv(CARPETA_CAND / 'reentrenamiento_conjuntos.csv')
        st.markdown("Estudiantes por semestre usados en el entrenamiento")
        st.dataframe(conteos, use_container_width=True, hide_index=True)
        st.caption("Con el historial hasta P0045 y el registro de graduados de la tesis, estas cantidades deben "
                   "coincidir con las de la Fase 3: 474, 409, 317, 274, 250, 213, 189, 166 y 144 estudiantes.")

        filas = []
        for k in sorted(info_nueva):
            n, a = info_nueva[k], info_act.get(k, {})
            conf = lambda d: '—' if not d else ('Adecuada' if d.get('confiable', True) else 'Baja')
            filas.append({'Semestre': k,
                          'Algoritmo actual': a.get('algoritmo', '—'), 'Algoritmo nuevo': n['algoritmo'],
                          'AUC prueba actual': a.get('auc_prueba'), 'AUC prueba nuevo': n['auc_prueba'],
                          'Desertores en prueba (actual → nuevo)': f"{a.get('desertores_prueba', '—')} → {n['desertores_prueba']}",
                          'Confiabilidad actual': conf(a), 'Confiabilidad nueva': conf(n)})
        st.markdown("Comparación con los modelos en uso")
        st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)
        st.caption("Los AUC actuales y nuevos se calculan con conjuntos de prueba distintos, por lo que la "
                   "comparación es orientativa. La decisión debe considerar también la confiabilidad y el número "
                   "de desertores en prueba.")
        with st.expander("Resultados de los tres algoritmos por semestre"):
            st.dataframe(pd.read_csv(CARPETA_CAND / 'reentrenamiento_algoritmos.csv').rename(columns={
                'semestre': 'Semestre', 'algoritmo': 'Algoritmo', 'auc_cv': 'AUC validación cruzada',
                'auc_cv_desv': 'AUC (desv.)', 'auc_prueba': 'AUC prueba'}), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        if c1.button("Usar los modelos nuevos", type="primary"):
            reent.aplicar_candidatos(CARPETA_MOD, CARPETA_CAND, CARPETA_RESP_MOD)
            cargar_modelos.clear()
            st.success("Los modelos nuevos están en uso. Los anteriores quedaron respaldados.")
            st.rerun()
        if c2.button("Descartar los modelos nuevos"):
            shutil.rmtree(CARPETA_CAND)
            st.rerun()

    respaldos = reent.lista_respaldos(CARPETA_RESP_MOD)
    if respaldos:
        st.caption(f"Hay {len(respaldos)} respaldo(s) de modelos anteriores.")
        if st.button("Restaurar los modelos anteriores"):
            reent.restaurar_respaldo(CARPETA_MOD, CARPETA_RESP_MOD)
            cargar_modelos.clear()
            st.success("Se restauraron los modelos anteriores.")
            st.rerun()


def pagina_datos():
    st.markdown("### Gestión de datos")
    meta = datos.informacion()
    if meta:
        c1, c2, c3 = st.columns(3)
        c1.metric("Registros", f"{meta['registros']:,}")
        c2.metric("Estudiantes", f"{meta['estudiantes']:,}")
        c3.metric("Períodos", f"{meta['periodo_inicial']} – {meta['periodo_final']}")
        st.caption(f"Fuente: {meta['fuente']} · última carga: {meta.get('ultima_carga', meta['fuente'])} · "
                   f"actualizado el {meta['actualizado']}")
    else:
        st.info("No hay un historial guardado.")

    # ── Agregar o actualizar un período ──────────────────────
    st.markdown("---")
    st.markdown("#### Agregar o actualizar un período")
    st.caption("Sube el JSON de la DTIC solo con el período nuevo: con la matrícula al inicio, con el primer parcial "
               "a medio ciclo y con las notas finales al terminar. Los registros de ese período y carrera reemplazan "
               "a los que ya estaban; el resto del historial no cambia. Antes de guardar se crea un respaldo.")
    archivo_p = st.file_uploader("Período (JSON de la DTIC)", type=["json"], key="periodo_nuevo")
    if archivo_p is not None:
        try:
            nuevo = motor.leer_historial(io.BytesIO(archivo_p.getvalue()))
        except Exception as e:
            st.error(f"El archivo no tiene el formato esperado. Detalle: {e}")
            nuevo = None
        if nuevo is not None and datos.existe():
            prev = datos.vista_previa(nuevo)
            st.markdown("**Vista previa de la carga**")
            st.dataframe(prev.rename(columns={'strCodPeriodo': 'Período', 'CodCarrera': 'Carrera',
                                              'registros': 'Registros del archivo', 'estudiantes': 'Estudiantes',
                                              'actuales': 'Registros actuales', 'accion': 'Acción'}),
                         use_container_width=True, hide_index=True)
            periodos_arch = sorted(prev['strCodPeriodo'].unique())
            confirmado = True
            if len(periodos_arch) > 1:
                st.warning(f"El archivo trae {len(periodos_arch)} períodos ({periodos_arch[0]} a {periodos_arch[-1]}). "
                           "Si es el historial completo, usa la opción «Reemplazar el historial completo».")
                confirmado = st.checkbox("Confirmo que quiero cargar todos estos períodos")
            if st.button("Agregar al historial", type="primary", disabled=not confirmado):
                reemplazados, agregados = datos.agregar(nuevo, archivo_p.name)
                st.success(f"Carga guardada: {agregados:,} registros nuevos; se reemplazaron {reemplazados:,} registros anteriores.")
        elif nuevo is not None:
            st.info("Todavía no hay un historial guardado. Usa «Reemplazar el historial completo».")

    # ── Registro de graduados ────────────────────────────────
    st.markdown("---")
    st.markdown("#### Registro de graduados")
    mg = datos.informacion_graduados()
    st.caption("Se usa para la validación retrospectiva y para el reentrenamiento: permite distinguir a un estudiante "
               "que se graduó de uno que desertó. Excel o CSV con la columna «cedula» y, de preferencia, «carrera» "
               "con los mismos códigos del historial (ELAUT, TELE).")
    if mg:
        st.caption(f"Registro cargado: {mg['fuente']} · {mg['registros']:,} graduados · actualizado el {mg['actualizado']}"
                   + ("" if mg.get('con_carrera') else " · sin columna de carrera (el cruce se hace solo por cédula)"))
    archivo_g = st.file_uploader("Registro de graduados", type=["xlsx", "csv"], key="graduados")
    if archivo_g is not None and st.button("Guardar registro de graduados", type="primary"):
        try:
            g = motor.leer_graduados(io.BytesIO(archivo_g.getvalue()), archivo_g.name)
            datos.guardar_graduados(g, archivo_g.name)
            st.success(f"Registro guardado: {len(g):,} graduados.")
        except Exception as e:
            st.error(f"No se pudo leer el registro. Detalle: {e}")

    # ── Reemplazar el historial completo ─────────────────────
    st.markdown("---")
    st.markdown("#### Reemplazar el historial completo")
    st.caption("Para la primera carga o una corrección completa. Sube el historial académico en el formato JSON "
               "de la DTIC; reemplaza al historial guardado (queda un respaldo del anterior).")
    archivo = st.file_uploader("Historial académico completo (JSON)", type=["json"], key="historial_nuevo")
    if archivo is not None and st.button("Guardar como historial del sistema", type="primary"):
        try:
            df = motor.leer_historial(io.BytesIO(archivo.getvalue()))
            datos.guardar(df, f"Archivo {archivo.name}")
            st.success(f"Historial guardado: {len(df):,} registros.")
        except Exception as e:
            st.error(f"El archivo no tiene el formato esperado. Detalle: {e}")

    # ── Reentrenamiento ──────────────────────────────────────
    seccion_reentrenamiento()

    # ── Respaldos ────────────────────────────────────────────
    respaldos = datos.lista_respaldos()
    st.markdown("---")
    st.markdown("#### Deshacer la última carga")
    if respaldos:
        st.caption(f"Hay {len(respaldos)} respaldo(s) guardado(s). Se conservan los {almacen_mod.MAX_RESPALDOS} más recientes.")
        if st.button("Restaurar la versión anterior del historial"):
            datos.restaurar_ultimo_respaldo()
            st.success("Se restauró la versión anterior del historial.")
            st.rerun()
    else:
        st.caption("Todavía no hay respaldos.")

    if DEMO_JSON.exists():
        st.markdown("---")
        st.markdown("#### Restaurar el archivo de demostración")
        st.caption("Vuelve a cargar el historial anonimizado de demostración (queda un respaldo del actual).")
        if st.button("Restaurar demostración"):
            datos.guardar(motor.leer_historial(DEMO_JSON), almacen_mod.FUENTE_DEMO, demo=True)
            st.success("Se restauró el archivo de demostración.")


# ════════════════════════════════════════════════════════════
# SECCIÓN: USUARIOS (administrador)
# ════════════════════════════════════════════════════════════
def pagina_usuarios():
    st.markdown("### Usuarios")
    lista = pd.DataFrame(usuarios.listar())
    lista['rol'] = lista['rol'].map(NOMBRE_ROL)
    lista = lista.rename(columns={'usuario': 'Usuario', 'rol': 'Rol'})
    lista.index = lista.index + 1
    st.dataframe(lista, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Crear usuario")
        with st.form("crear_usuario", clear_on_submit=True):
            nuevo = st.text_input("Usuario")
            rol = st.selectbox("Rol", ROLES, index=ROLES.index(TUTOR), format_func=lambda r: NOMBRE_ROL[r])
            temporal = st.text_input("Contraseña temporal", type="password",
                                     help="El usuario deberá cambiarla en su primer ingreso.")
            if st.form_submit_button("Crear", type="primary"):
                try:
                    usuarios.crear(nuevo, temporal, rol, debe_cambiar=True)
                    st.success(f"Usuario «{nuevo.strip()}» creado.")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

    with c2:
        st.markdown("#### Restablecer contraseña")
        with st.form("restablecer"):
            u = st.selectbox("Usuario", [x['usuario'] for x in usuarios.listar()])
            temporal = st.text_input("Contraseña temporal", type="password")
            if st.form_submit_button("Restablecer"):
                try:
                    usuarios.restablecer_contrasena(u, temporal)
                    st.success(f"Contraseña de «{u}» restablecida. Deberá cambiarla al ingresar.")
                except ValueError as e:
                    st.error(str(e))

        st.markdown("#### Eliminar usuario")
        with st.form("eliminar"):
            u = st.selectbox("Usuario a eliminar", [x['usuario'] for x in usuarios.listar()])
            if st.form_submit_button("Eliminar"):
                try:
                    usuarios.eliminar(u, sesion['usuario'])
                    st.success(f"Usuario «{u}» eliminado.")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

    st.markdown("---")
    st.markdown("#### Cambiar mi contraseña")
    with st.form("mi_contrasena", clear_on_submit=True):
        actual = st.text_input("Contraseña actual", type="password")
        nueva = st.text_input("Nueva contraseña", type="password")
        repetir = st.text_input("Repetir la nueva contraseña", type="password")
        if st.form_submit_button("Cambiar"):
            if usuarios.verificar(sesion['usuario'], actual) is None:
                st.error("La contraseña actual no es correcta.")
            elif nueva != repetir:
                st.error("Las contraseñas no coinciden.")
            else:
                try:
                    usuarios.cambiar_contrasena(sesion['usuario'], nueva)
                    st.success("Contraseña actualizada.")
                except ValueError as e:
                    st.error(str(e))


# ════════════════════════════════════════════════════════════
# NAVEGACIÓN
# ════════════════════════════════════════════════════════════
if seccion == "Análisis de riesgo":
    pagina_analisis()
elif seccion == "Gestión de datos" and es_admin:
    pagina_datos()
elif seccion == "Usuarios" and es_admin:
    pagina_usuarios()

pie()
