"""Operadores de fusión de evidencia.

Cuando la misma etiqueta llega por más de una fuente (p. ej. "renta alta"
sale de un modelo y de una base propia), las pertenencias se combinan con
un operador difuso en vez de pisarse entre sí.
"""

from __future__ import annotations

import numpy as np


def or_probabilistico(pertenencias: np.ndarray, axis: int = -1) -> np.ndarray:
    """Suma probabilística: 1 - prod(1 - mu_i).

    Es la t-conorma recomendada por defecto: dos evidencias moderadas
    (0.6 y 0.5) refuerzan la pertenencia (0.8), reflejando que fuentes
    independientes que coinciden aumentan la confianza.
    """
    p = np.clip(np.asarray(pertenencias, dtype=float), 0.0, 1.0)
    return 1.0 - np.prod(1.0 - p, axis=axis)


def or_maximo(pertenencias: np.ndarray, axis: int = -1) -> np.ndarray:
    """OR de Zadeh: max(mu_i).

    Conservador: la mejor evidencia manda y las coincidencias no
    refuerzan. Útil cuando las fuentes están muy correlacionadas
    (miden lo mismo sobre los mismos datos).
    """
    p = np.clip(np.asarray(pertenencias, dtype=float), 0.0, 1.0)
    return np.max(p, axis=axis)


def media_ponderada(pertenencias: np.ndarray, pesos: np.ndarray, axis: int = -1) -> np.ndarray:
    """Promedio ponderado de pertenencias, con pesos normalizados.

    Compromiso entre fuentes: una evidencia débil diluye a una fuerte.
    Preferible cuando las fuentes pueden contradecirse y se quiere que
    el desacuerdo se note en la pertenencia final.
    """
    p = np.clip(np.asarray(pertenencias, dtype=float), 0.0, 1.0)
    w = np.asarray(pesos, dtype=float)
    total = np.sum(w, axis=axis)
    if np.any(total <= 0):
        raise ValueError("los pesos deben sumar más que cero")
    return np.sum(p * w, axis=axis) / total


OPERADORES = {
    "or_probabilistico": or_probabilistico,
    "or_maximo": or_maximo,
}
