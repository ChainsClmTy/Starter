"""Funciones de pertenencia (fuzzificación).

Transforman una variable de intensidad (renta, meses de abono, score de
modelo, etc.) en un grado de pertenencia mu en [0, 1]. Todas aceptan
escalares o arrays de numpy y devuelven valores acotados a [0, 1].
"""

from __future__ import annotations

import numpy as np


def _asarray(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def triangular(x, a: float, b: float, c: float):
    """Pertenencia triangular: 0 en a, 1 en b, 0 en c (a <= b <= c).

    Útil para etiquetas de "rango medio", p. ej. renta media.
    """
    x = _asarray(x)
    if not a <= b <= c:
        raise ValueError("se requiere a <= b <= c")
    subida = np.divide(x - a, b - a, out=np.ones_like(x), where=(b != a))
    bajada = np.divide(c - x, c - b, out=np.ones_like(x), where=(c != b))
    return np.clip(np.minimum(subida, bajada), 0.0, 1.0)


def trapezoidal(x, a: float, b: float, c: float, d: float):
    """Pertenencia trapezoidal: crece de a a b, plena entre b y c, cae hasta d.

    Con c = d = inf se obtiene una rampa "mayor o igual", p. ej. renta alta:
    trapezoidal(renta, 2500, 4000, inf, inf).
    """
    x = _asarray(x)
    if not a <= b <= c <= d:
        raise ValueError("se requiere a <= b <= c <= d")
    subida = np.divide(x - a, b - a, out=np.ones_like(x), where=(b != a))
    bajada = np.divide(d - x, d - c, out=np.ones_like(x), where=(d != c))
    # Los tramos infinitos (c = d = inf) equivalen a "sin caída".
    bajada = np.where(np.isinf(_asarray(d)), 1.0, bajada)
    return np.clip(np.minimum(subida, bajada), 0.0, 1.0)


def sigmoide(x, centro: float, pendiente: float):
    """Pertenencia sigmoidal 1 / (1 + exp(-pendiente * (x - centro))).

    Útil para scores de modelos cuando se quiere suavizar el punto de
    corte: pendiente > 0 crece con x, pendiente < 0 decrece.
    """
    x = _asarray(x)
    return 1.0 / (1.0 + np.exp(-pendiente * (x - centro)))


def binaria(x, umbral: float = 0.5):
    """Pertenencia nítida: 1 si x >= umbral, 0 si no.

    Permite incorporar bases puramente binarias (flags de querys) al
    mismo esquema; la incertidumbre se maneja después con el peso de
    confiabilidad de la fuente.
    """
    x = _asarray(x)
    return (x >= umbral).astype(float)
