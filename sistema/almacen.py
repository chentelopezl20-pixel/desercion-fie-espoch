"""
Historial académico guardado en el equipo.

El administrador carga el historial una vez y queda guardado en la carpeta
«datos_sistema». Al final de cada momento del semestre agrega solo el período
nuevo: los registros de ese período y carrera reemplazan a los anteriores y el
resto del historial no cambia. Antes de cada cambio se guarda un respaldo.
Si no existe un historial guardado, se inicia con el archivo de demostración anonimizado.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

import motor

FUENTE_DEMO = 'Archivo de demostración (datos anonimizados)'
LLAVE_CARGA = ['strCodPeriodo', 'CodCarrera']
MAX_RESPALDOS = 5


class Almacen:
    def __init__(self, carpeta, demo_json=None):
        self.carpeta = Path(carpeta)
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self.respaldos = self.carpeta / 'respaldos'
        self.archivo = self.carpeta / 'historial.pkl'
        self.meta = self.carpeta / 'historial_info.json'
        self.arch_graduados = self.carpeta / 'graduados.pkl'
        self.meta_graduados = self.carpeta / 'graduados_info.json'
        if not self.archivo.exists() and demo_json is not None and Path(demo_json).exists():
            self.guardar(motor.leer_historial(demo_json), FUENTE_DEMO, demo=True)

    # ── Historial ────────────────────────────────────────────
    def existe(self):
        return self.archivo.exists()

    def version(self):
        """Marca de tiempo de los archivos, para refrescar la caché cuando cambian."""
        v = self.archivo.stat().st_mtime if self.existe() else 0
        g = self.arch_graduados.stat().st_mtime if self.arch_graduados.exists() else 0
        return (v, g)

    def cargar(self):
        return pd.read_pickle(self.archivo)

    def es_demo(self):
        meta = self.informacion() or {}
        return bool(meta.get('demo', 'demostración' in str(meta.get('fuente', '')).lower()))

    def _respaldar(self):
        if not self.existe():
            return
        self.respaldos.mkdir(exist_ok=True)
        marca = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        shutil.copy2(self.archivo, self.respaldos / f'historial_{marca}.pkl')
        if self.meta.exists():
            shutil.copy2(self.meta, self.respaldos / f'historial_{marca}.json')
        antiguos = sorted(self.respaldos.glob('historial_*.pkl'))[:-MAX_RESPALDOS]
        for a in antiguos:
            a.unlink(missing_ok=True)
            a.with_suffix('.json').unlink(missing_ok=True)

    def guardar(self, df, fuente, demo=False, ultima_carga=None):
        self._respaldar()
        df = df.reset_index(drop=True)
        df.to_pickle(self.archivo)
        info = {'fuente': fuente,
                'demo': bool(demo),
                'actualizado': datetime.now().strftime('%Y-%m-%d %H:%M'),
                'registros': int(len(df)),
                'estudiantes': int(df['strCedula'].nunique()),
                'periodo_inicial': str(df['strCodPeriodo'].min()),
                'periodo_final': str(df['strCodPeriodo'].max()),
                'ultima_carga': ultima_carga or fuente}
        with open(self.meta, 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

    def vista_previa(self, nuevo):
        """Resumen por período y carrera de lo que se agregaría o reemplazaría."""
        actual = self.cargar() if self.existe() else nuevo.iloc[0:0]
        n_nuevo = nuevo.groupby(LLAVE_CARGA).agg(registros=('strCedula', 'size'),
                                                 estudiantes=('strCedula', 'nunique'))
        n_actual = actual.groupby(LLAVE_CARGA).size().rename('actuales')
        prev = n_nuevo.join(n_actual, how='left').fillna({'actuales': 0}).reset_index()
        prev['actuales'] = prev['actuales'].astype(int)
        prev['accion'] = prev['actuales'].map(lambda n: f'Reemplaza {n:,} registros' if n else 'Se agrega')
        return prev

    def agregar(self, nuevo, nombre_archivo):
        """Une un período nuevo al historial: reemplaza solo los registros del mismo período y carrera."""
        actual = self.cargar()
        llaves = nuevo[LLAVE_CARGA].drop_duplicates()
        marca = actual.merge(llaves.assign(_rep=True), on=LLAVE_CARGA, how='left')['_rep'].fillna(False).astype(bool)
        combinado = pd.concat([actual[~marca.values], nuevo], ignore_index=True)
        meta = self.informacion() or {}
        periodos = ', '.join(sorted(nuevo['strCodPeriodo'].astype(str).unique()))
        self.guardar(combinado, meta.get('fuente', nombre_archivo), demo=self.es_demo(),
                     ultima_carga=f'{nombre_archivo} (período {periodos})')
        return int(marca.sum()), len(nuevo)

    def lista_respaldos(self):
        if not self.respaldos.exists():
            return []
        return sorted(self.respaldos.glob('historial_*.pkl'), reverse=True)

    def restaurar_ultimo_respaldo(self):
        """Vuelve a la versión anterior del historial."""
        lista = self.lista_respaldos()
        if not lista:
            return False
        ultimo = lista[0]
        shutil.copy2(ultimo, self.archivo)
        if ultimo.with_suffix('.json').exists():
            shutil.copy2(ultimo.with_suffix('.json'), self.meta)
        ultimo.unlink()
        ultimo.with_suffix('.json').unlink(missing_ok=True)
        return True

    def informacion(self):
        if not self.meta.exists():
            return None
        with open(self.meta, encoding='utf-8') as f:
            return json.load(f)

    # ── Registro de graduados ────────────────────────────────
    def guardar_graduados(self, df, fuente):
        df.to_pickle(self.arch_graduados)
        info = {'fuente': fuente, 'actualizado': datetime.now().strftime('%Y-%m-%d %H:%M'),
                'registros': int(len(df)), 'con_carrera': 'CodCarrera' in df.columns}
        with open(self.meta_graduados, 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

    def cargar_graduados(self):
        return pd.read_pickle(self.arch_graduados) if self.arch_graduados.exists() else None

    def informacion_graduados(self):
        if not self.meta_graduados.exists():
            return None
        with open(self.meta_graduados, encoding='utf-8') as f:
            return json.load(f)
