"""Demo end-to-end con datos sintéticos.

Simula el insumo mensual real: varias bases (modelo de fuga, query de
cuenta sueldo, base de rentas, segmentación banco) consolidadas en una
tabla larga donde un cliente puede traer varias etiquetas. Construye el
perfil difuso y lo compara contra la priorización jerárquica actual.

Ejecutar desde la raíz del repo:  python examples/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from fuzzy_segmentation import (
    FuenteConfig,
    SegmentadorDifuso,
    binaria,
    etiqueta_dominante,
    top_k_etiquetas,
    trapezoidal,
)

RNG = np.random.default_rng(42)
N_CLIENTES = 1_000

# Jerarquía del proceso actual: la primera etiqueta que aparezca gana.
JERARQUIA_ACTUAL = ["propenso_fuga", "renta_alta", "cuenta_sueldo", "banca_masiva"]


def generar_tabla_consolidada() -> pd.DataFrame:
    """Simula la tabla consolidada del mes en formato largo."""
    clientes = np.arange(1, N_CLIENTES + 1)
    filas = []

    # 1) Modelo de fuga: score continuo en [0, 1] para un 40% de la cartera.
    con_score = RNG.choice(clientes, size=int(0.4 * N_CLIENTES), replace=False)
    filas.append(
        pd.DataFrame(
            {
                "cliente_id": con_score,
                "fuente": "modelo_fuga",
                "etiqueta": "propenso_fuga",
                "valor": RNG.beta(2, 5, size=len(con_score)),
            }
        )
    )

    # 2) Query de cuenta sueldo: meses con abono en los últimos 6 meses.
    con_abono = RNG.choice(clientes, size=int(0.5 * N_CLIENTES), replace=False)
    filas.append(
        pd.DataFrame(
            {
                "cliente_id": con_abono,
                "fuente": "query_cuenta_sueldo",
                "etiqueta": "cuenta_sueldo",
                "valor": RNG.integers(1, 7, size=len(con_abono)).astype(float),
            }
        )
    )

    # 3) Base de rentas: renta mensual estimada (en miles).
    con_renta = RNG.choice(clientes, size=int(0.7 * N_CLIENTES), replace=False)
    filas.append(
        pd.DataFrame(
            {
                "cliente_id": con_renta,
                "fuente": "base_rentas",
                "etiqueta": "renta_alta",
                "valor": RNG.lognormal(mean=7.5, sigma=0.6, size=len(con_renta)),
            }
        )
    )

    # 4) Segmentación banco: flag binario de banca masiva para todos.
    filas.append(
        pd.DataFrame(
            {
                "cliente_id": clientes,
                "fuente": "seg_banco",
                "etiqueta": "banca_masiva",
                "valor": 1.0,
            }
        )
    )

    # 5) La misma etiqueta por una segunda fuente: campaña interna que
    #    también marca "renta_alta" (flag binario) en un subconjunto.
    doble = RNG.choice(clientes, size=int(0.1 * N_CLIENTES), replace=False)
    filas.append(
        pd.DataFrame(
            {
                "cliente_id": doble,
                "fuente": "base_campanas",
                "etiqueta": "renta_alta",
                "valor": 1.0,
            }
        )
    )

    return pd.concat(filas, ignore_index=True)


def priorizacion_actual(tabla: pd.DataFrame) -> pd.Series:
    """Replica el proceso vigente: una sola etiqueta según jerarquía fija."""
    orden = {e: i for i, e in enumerate(JERARQUIA_ACTUAL)}
    return (
        tabla.assign(prioridad=tabla["etiqueta"].map(orden))
        .sort_values("prioridad")
        .groupby("cliente_id")["etiqueta"]
        .first()
    )


def construir_segmentador() -> SegmentadorDifuso:
    fuentes = [
        # Score de modelo: se usa directo como pertenencia (identidad),
        # atenuado por la precisión del modelo en backtesting.
        FuenteConfig("modelo_fuga", confiabilidad=0.85),
        # Meses de abono -> pertenencia: con 1 mes casi nada, desde 4 plena.
        FuenteConfig(
            "query_cuenta_sueldo",
            confiabilidad=0.95,
            fuzzificadores={
                "cuenta_sueldo": lambda m: trapezoidal(m, 1, 4, np.inf, np.inf)
            },
        ),
        # Renta (miles) -> renta alta: rampa entre 2000 y 4000.
        FuenteConfig(
            "base_rentas",
            confiabilidad=0.80,
            fuzzificadores={
                "renta_alta": lambda r: trapezoidal(r, 2000, 4000, np.inf, np.inf)
            },
        ),
        # Segmentación banco: flag duro y confiable.
        FuenteConfig(
            "seg_banco",
            confiabilidad=1.0,
            fuzzificadores={"banca_masiva": binaria},
        ),
        # Base de campañas: heurística, poco confiable.
        FuenteConfig(
            "base_campanas",
            confiabilidad=0.5,
            fuzzificadores={"renta_alta": binaria},
        ),
    ]
    return SegmentadorDifuso(fuentes, fusion="or_probabilistico")


def main() -> None:
    tabla = generar_tabla_consolidada()
    print(f"Tabla consolidada: {len(tabla):,} filas, "
          f"{tabla['cliente_id'].nunique():,} clientes\n")

    etiquetas_por_cliente = tabla.groupby("cliente_id")["etiqueta"].nunique()
    print("Etiquetas distintas por cliente (proceso actual descarta todas menos una):")
    print(etiquetas_por_cliente.value_counts().sort_index().to_string(), "\n")

    segmentador = construir_segmentador()
    perfil = segmentador.construir_perfil(tabla)
    print("Perfil difuso (primeros 5 clientes):")
    print(perfil.head().round(3).to_string(), "\n")

    # Valor estratégico por etiqueta: cuánto vale para el banco actuar
    # sobre cada segmento (retención > inversión > vinculación > masivo).
    valor = {
        "propenso_fuga": 1.0,
        "renta_alta": 0.8,
        "cuenta_sueldo": 0.6,
        "banca_masiva": 0.2,
    }

    nueva = etiqueta_dominante(perfil, valor_estrategico=valor)
    actual = priorizacion_actual(tabla)

    comparacion = pd.DataFrame({"actual": actual, "difusa": nueva["etiqueta"]})
    cambia = (comparacion["actual"] != comparacion["difusa"]).mean()
    print(f"Clientes cuya etiqueta única cambia vs. priorización jerárquica: {cambia:.1%}")
    print("\nMatriz de transición (actual -> difusa):")
    print(pd.crosstab(comparacion["actual"], comparacion["difusa"]).to_string(), "\n")

    top = top_k_etiquetas(perfil, k=2, valor_estrategico=valor, umbral=0.1)
    ejemplo = top[top["cliente_id"] == top["cliente_id"].iloc[0]]
    print("Ejemplo multi-oferta (top-2 etiquetas de un cliente):")
    print(ejemplo.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
