"""
Gestión de usuarios y roles del sistema.

Las contraseñas no se guardan en texto plano: se guarda un hash PBKDF2-SHA256
con una sal aleatoria por usuario (biblioteca estándar de Python, módulo hashlib).
"""
import hashlib
import hmac
import json
import os
from pathlib import Path

ADMIN = 'administrador'
TUTOR = 'tutor'
VISUALIZADOR = 'visualizador'
ROLES = [ADMIN, TUTOR, VISUALIZADOR]
NOMBRE_ROL = {ADMIN: 'Administrador', TUTOR: 'Tutor', VISUALIZADOR: 'Visualizador'}
# Permisos de cada rol. La interfaz decide qué mostrar a partir de esta tabla.
PERMISOS = {
    ADMIN:        {'gestionar_datos': True,  'gestionar_usuarios': True,  'todos_los_periodos': True,
                   'ver_cedulas': True,  'subir_lista': True,  'descargar': True},
    TUTOR:        {'gestionar_datos': False, 'gestionar_usuarios': False, 'todos_los_periodos': False,
                   'ver_cedulas': True,  'subir_lista': True,  'descargar': True},
    VISUALIZADOR: {'gestionar_datos': False, 'gestionar_usuarios': False, 'todos_los_periodos': False,
                   'ver_cedulas': False, 'subir_lista': False, 'descargar': False},
}


def enmascarar(identificador):
    """Cédula: muestra los tres primeros y los dos últimos dígitos (061*****78).
    Identificadores cortos, como los del archivo de demostración: solo los dos últimos (EST-**12)."""
    s = list(str(identificador))
    pos = [i for i, c in enumerate(s) if c.isdigit()]
    ocultar = pos[3:-2] if len(pos) > 5 else pos[:-2]
    for i in ocultar:
        s[i] = '*'
    return ''.join(s)


ITERACIONES = 200_000
LONGITUD_MINIMA = 8


class GestorUsuarios:
    def __init__(self, archivo):
        self.archivo = Path(archivo)
        self.archivo.parent.mkdir(parents=True, exist_ok=True)
        if not self.archivo.exists():
            # Primer uso: administrador inicial que debe cambiar su contraseña al ingresar
            self._guardar({})
            self.crear('admin', 'admin', ADMIN, debe_cambiar=True, validar=False)

    # ── Archivo ──────────────────────────────────────────────
    def _leer(self):
        with open(self.archivo, encoding='utf-8') as f:
            datos = json.load(f)
        # Compatibilidad: el antiguo rol «consulta» pasa a ser «tutor»
        if any(d['rol'] == 'consulta' for d in datos.values()):
            for d in datos.values():
                if d['rol'] == 'consulta':
                    d['rol'] = TUTOR
            self._guardar(datos)
        return datos

    def _guardar(self, datos):
        with open(self.archivo, 'w', encoding='utf-8') as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)

    # ── Contraseñas ──────────────────────────────────────────
    @staticmethod
    def _hash(contrasena, sal):
        return hashlib.pbkdf2_hmac('sha256', contrasena.encode('utf-8'), bytes.fromhex(sal), ITERACIONES).hex()

    @staticmethod
    def validar_contrasena(contrasena):
        if len(contrasena) < LONGITUD_MINIMA:
            raise ValueError(f'La contraseña debe tener al menos {LONGITUD_MINIMA} caracteres.')

    # ── Operaciones ──────────────────────────────────────────
    def listar(self):
        return [{'usuario': u, 'rol': d['rol']} for u, d in sorted(self._leer().items())]

    def verificar(self, usuario, contrasena):
        """Devuelve los datos del usuario si la contraseña es correcta; si no, None."""
        datos = self._leer().get(usuario.strip())
        if datos is None:
            return None
        if hmac.compare_digest(self._hash(contrasena, datos['sal']), datos['hash']):
            return {'usuario': usuario.strip(), 'rol': datos['rol'], 'debe_cambiar': datos.get('debe_cambiar', False)}
        return None

    def crear(self, usuario, contrasena, rol, debe_cambiar=False, validar=True):
        usuario = usuario.strip()
        if not usuario:
            raise ValueError('El nombre de usuario no puede estar vacío.')
        if rol not in ROLES:
            raise ValueError('Rol no válido.')
        if validar:
            self.validar_contrasena(contrasena)
        datos = self._leer()
        if usuario in datos:
            raise ValueError(f'El usuario «{usuario}» ya existe.')
        sal = os.urandom(16).hex()
        datos[usuario] = {'rol': rol, 'sal': sal, 'hash': self._hash(contrasena, sal), 'debe_cambiar': debe_cambiar}
        self._guardar(datos)

    def cambiar_contrasena(self, usuario, nueva):
        self.validar_contrasena(nueva)
        datos = self._leer()
        sal = os.urandom(16).hex()
        datos[usuario].update({'sal': sal, 'hash': self._hash(nueva, sal), 'debe_cambiar': False})
        self._guardar(datos)

    def restablecer_contrasena(self, usuario, nueva):
        """El administrador asigna una contraseña temporal; el usuario debe cambiarla al ingresar."""
        self.cambiar_contrasena(usuario, nueva)
        datos = self._leer()
        datos[usuario]['debe_cambiar'] = True
        self._guardar(datos)

    def eliminar(self, usuario, solicitante):
        datos = self._leer()
        if usuario == solicitante:
            raise ValueError('No puedes eliminar tu propio usuario.')
        if datos[usuario]['rol'] == ADMIN and sum(d['rol'] == ADMIN for d in datos.values()) == 1:
            raise ValueError('Debe existir al menos un administrador.')
        del datos[usuario]
        self._guardar(datos)
