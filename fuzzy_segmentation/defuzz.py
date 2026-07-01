"""Defuzzificación: del perfil difuso a decisiones accionables.

El perfil difuso es el producto principal, pero muchos procesos aguas
abajo (campañas, dashboards, el proceso actual del banco) esperan una
etiqueta por cliente. Aquí la etiqueta única se deriva del perfil, en
lugar de una jerarquía fija: se pondera la pertenencia por el valor
estratégico de cada etiqueta y se toma la mayor.

La priorización actual es el caso particular en que las pertenencias son
binarias y los valores estratégicos siguen el orden de la jerarquía.
"""

from __future__ import annotations

from typing import Mapping

import pandas as pd


def _ponderar(perfil: pd.DataFrame, valor_estrategico: Mapping[str, float] | None) -> pd.DataFrame:
    if valor_estrategico is None:
        return perfil
    faltantes = set(perfil.columns) - set(valor_estrategico)
    if faltantes:
        raise ValueError(f"etiquetas sin valor estratégico: {sorted(faltantes)}")
    pesos = pd.Series(valor_estrategico).reindex(perfil.columns)
    return perfil * pesos


def etiqueta_dominante(
    perfil: pd.DataFrame,
    valor_estrategico: Mapping[str, float] | None = None,
    umbral: float = 0.0,
) -> pd.DataFrame:
    """Etiqueta única por cliente: argmax de pertenencia x valor estratégico.

    Devuelve un DataFrame con `etiqueta` y `score` por cliente. Los
    clientes cuyo mejor score no supera `umbral` quedan con etiqueta
    "sin_segmento": mejor explicitarlo que forzar una asignación débil.
    """
    ponderado = _ponderar(perfil, valor_estrategico)
    resultado = pd.DataFrame(
        {"etiqueta": ponderado.idxmax(axis=1), "score": ponderado.max(axis=1)},
        index=perfil.index,
    )
    resultado.loc[resultado["score"] <= umbral, "etiqueta"] = "sin_segmento"
    return resultado


def top_k_etiquetas(
    perfil: pd.DataFrame,
    k: int = 3,
    valor_estrategico: Mapping[str, float] | None = None,
    umbral: float = 0.0,
) -> pd.DataFrame:
    """Las k etiquetas más fuertes por cliente, en formato largo.

    Útil para campañas multi-oferta: un cliente puede recibir la acción
    de retención (propenso a fugar) y a la vez la oferta de inversión
    (renta alta), cada una dosificada por su score.
    """
    ponderado = _ponderar(perfil, valor_estrategico)
    largo = (
        ponderado.stack()
        .rename("score")
        .reset_index()
        .rename(columns={"level_1": "etiqueta"})
    )
    largo = largo[largo["score"] > umbral]
    largo["ranking"] = largo.groupby("cliente_id")["score"].rank(
        method="first", ascending=False
    )
    return (
        largo[largo["ranking"] <= k]
        .sort_values(["cliente_id", "ranking"])
        .reset_index(drop=True)
    )
