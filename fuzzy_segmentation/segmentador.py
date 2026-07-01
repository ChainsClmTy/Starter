"""Motor de segmentación difusa.

Consume la tabla consolidada mensual en formato largo
(cliente_id, fuente, etiqueta, valor) y produce el perfil difuso:
una matriz cliente x etiqueta con pertenencias en [0, 1].

Flujo:
1. Fuzzificación: cada fila se convierte en una pertenencia según la
   función configurada para (fuente, etiqueta).
2. Confiabilidad: la pertenencia se atenúa por el peso de la fuente
   (precisión histórica de esa base contra la realidad observada).
3. Fusión: si una etiqueta llega por varias fuentes, las pertenencias
   se combinan con un OR difuso.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .fusion import OPERADORES

Fuzzificador = Callable[[np.ndarray], np.ndarray]

COL_CLIENTE = "cliente_id"
COL_FUENTE = "fuente"
COL_ETIQUETA = "etiqueta"
COL_VALOR = "valor"
COL_PERTENENCIA = "pertenencia"


@dataclass
class FuenteConfig:
    """Configuración de una base de origen.

    confiabilidad: peso en (0, 1] según la precisión histórica de la
        fuente (backtesting). Una base dura (contrato de cuenta sueldo)
        merece ~1.0; una query heurística, menos.
    fuzzificadores: función de pertenencia por etiqueta, aplicada a la
        columna `valor`. Las etiquetas sin función usan `por_defecto`
        (identidad recortada a [0, 1], apta para scores de modelos y
        flags binarios ya expresados como 0/1).
    """

    nombre: str
    confiabilidad: float = 1.0
    fuzzificadores: Mapping[str, Fuzzificador] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 < self.confiabilidad <= 1.0:
            raise ValueError(
                f"confiabilidad de '{self.nombre}' debe estar en (0, 1]"
            )

    @staticmethod
    def por_defecto(valores: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(valores, dtype=float), 0.0, 1.0)

    def fuzzificar(self, etiqueta: str, valores: np.ndarray) -> np.ndarray:
        funcion = self.fuzzificadores.get(etiqueta, self.por_defecto)
        return np.clip(np.asarray(funcion(valores), dtype=float), 0.0, 1.0)


class SegmentadorDifuso:
    """Construye el perfil difuso cliente x etiqueta."""

    def __init__(self, fuentes: list[FuenteConfig], fusion: str = "or_probabilistico"):
        if fusion not in OPERADORES:
            raise ValueError(
                f"fusión '{fusion}' no soportada; opciones: {sorted(OPERADORES)}"
            )
        self.fuentes = {f.nombre: f for f in fuentes}
        self.fusion = fusion

    def fuzzificar(self, tabla: pd.DataFrame) -> pd.DataFrame:
        """Agrega la columna `pertenencia` a la tabla consolidada.

        pertenencia = mu_fuente(valor) * confiabilidad_fuente
        """
        faltantes = {COL_CLIENTE, COL_FUENTE, COL_ETIQUETA, COL_VALOR} - set(tabla.columns)
        if faltantes:
            raise ValueError(f"faltan columnas en la tabla consolidada: {sorted(faltantes)}")
        desconocidas = set(tabla[COL_FUENTE].unique()) - set(self.fuentes)
        if desconocidas:
            raise ValueError(f"fuentes sin configuración: {sorted(desconocidas)}")

        resultado = tabla.copy()
        pertenencia = np.empty(len(resultado), dtype=float)
        for (nombre, etiqueta), grupo in resultado.groupby([COL_FUENTE, COL_ETIQUETA]):
            fuente = self.fuentes[nombre]
            mu = fuente.fuzzificar(etiqueta, grupo[COL_VALOR].to_numpy())
            pertenencia[resultado.index.get_indexer(grupo.index)] = mu * fuente.confiabilidad
        resultado[COL_PERTENENCIA] = pertenencia
        return resultado

    def construir_perfil(self, tabla: pd.DataFrame) -> pd.DataFrame:
        """Perfil difuso: matriz cliente x etiqueta con pertenencias.

        Fusiona con el OR difuso configurado las filas donde una misma
        etiqueta proviene de varias fuentes. Las celdas sin evidencia
        quedan en 0.
        """
        con_mu = self.fuzzificar(tabla)
        operador = OPERADORES[self.fusion]
        fusionado = (
            con_mu.groupby([COL_CLIENTE, COL_ETIQUETA])[COL_PERTENENCIA]
            .agg(lambda g: float(operador(g.to_numpy())))
            .reset_index()
        )
        perfil = fusionado.pivot(
            index=COL_CLIENTE, columns=COL_ETIQUETA, values=COL_PERTENENCIA
        ).fillna(0.0)
        perfil.columns.name = None
        return perfil
