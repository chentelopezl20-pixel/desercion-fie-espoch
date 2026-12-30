# ============================================================
# Generación del archivo de demostración anonimizado
# Toma el historial de la DTIC y produce un archivo con el mismo
# formato, sin cédulas reales, solo con estudiantes de ELAUT y TELE
# matriculados en el último período.
# ============================================================
import json
import numpy as np
import pandas as pd

RUTA_HISTORIAL = r'C:\Users\USUARIO\Desktop\desercion\datos\historial.json'
RUTA_DEMO      = r'C:\Users\USUARIO\Desktop\desercion\sistema\historial_demo.json'

with open(RUTA_HISTORIAL, 'r', encoding='utf-8') as f:
    df = pd.DataFrame(json.load(f)['notas'])

df = df[df['CodCarrera'].isin(['ELAUT', 'TELE'])]
ultimo = df['strCodPeriodo'].max()

# Estudiantes matriculados en el último período, con todo su historial en esas carreras
activos = df[df['strCodPeriodo'] == ultimo][['strCedula', 'CodCarrera']].drop_duplicates()
demo = df.merge(activos, on=['strCedula', 'CodCarrera'])

# Códigos ficticios asignados al azar; la correspondencia no se guarda
cedulas = demo['strCedula'].unique()
rng = np.random.default_rng()
codigos = {c: f'EST-{i:04d}' for c, i in zip(rng.permutation(cedulas), range(1, len(cedulas) + 1))}
demo['strCedula'] = demo['strCedula'].map(codigos)

# Se eliminan identificadores internos del sistema académico
demo = demo.drop(columns=['strCodigo', 'CodMatricula'], errors='ignore')
demo = demo.astype(object).where(demo.notna(), None)   # NaN -> null en el JSON

with open(RUTA_DEMO, 'w', encoding='utf-8') as f:
    json.dump({'notas': demo.to_dict(orient='records')}, f, ensure_ascii=False)

print(f"✓ Archivo de demostración: {len(demo):,} registros de {len(cedulas)} estudiantes "
      f"(ELAUT y TELE, matriculados en {ultimo})")
print("  Cédulas reemplazadas por códigos EST-xxxx; la correspondencia no se conserva.")
