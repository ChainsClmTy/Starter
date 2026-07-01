"""Pruebas unitarias del paquete fuzzy_segmentation."""

import numpy as np
import pandas as pd
import pytest

from fuzzy_segmentation import (
    FuenteConfig,
    SegmentadorDifuso,
    binaria,
    etiqueta_dominante,
    media_ponderada,
    or_maximo,
    or_probabilistico,
    sigmoide,
    top_k_etiquetas,
    trapezoidal,
    triangular,
)


class TestPertenencia:
    def test_triangular(self):
        assert triangular(5, 0, 5, 10) == 1.0
        assert triangular(0, 0, 5, 10) == 0.0
        assert triangular(2.5, 0, 5, 10) == pytest.approx(0.5)
        assert triangular(-3, 0, 5, 10) == 0.0
        assert triangular(15, 0, 5, 10) == 0.0

    def test_trapezoidal_rampa_infinita(self):
        mu = trapezoidal([1000, 3000, 5000], 2000, 4000, np.inf, np.inf)
        assert mu[0] == 0.0
        assert mu[1] == pytest.approx(0.5)
        assert mu[2] == 1.0

    def test_trapezoidal_meseta(self):
        assert trapezoidal(5, 0, 2, 8, 10) == 1.0
        assert trapezoidal(9, 0, 2, 8, 10) == pytest.approx(0.5)

    def test_sigmoide(self):
        assert sigmoide(0.5, centro=0.5, pendiente=10) == pytest.approx(0.5)
        assert sigmoide(1.0, centro=0.5, pendiente=10) > 0.9

    def test_binaria(self):
        np.testing.assert_array_equal(binaria([0.2, 0.7]), [0.0, 1.0])

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            triangular(1, 5, 3, 10)
        with pytest.raises(ValueError):
            trapezoidal(1, 5, 3, 10, 12)


class TestFusion:
    def test_or_probabilistico_refuerza(self):
        assert or_probabilistico([0.6, 0.5]) == pytest.approx(0.8)
        assert or_probabilistico([0.7]) == pytest.approx(0.7)

    def test_or_maximo(self):
        assert or_maximo([0.6, 0.5]) == pytest.approx(0.6)

    def test_media_ponderada(self):
        assert media_ponderada([1.0, 0.0], [3.0, 1.0]) == pytest.approx(0.75)
        with pytest.raises(ValueError):
            media_ponderada([0.5], [0.0])


@pytest.fixture
def tabla():
    return pd.DataFrame(
        {
            "cliente_id": [1, 1, 1, 2, 2],
            "fuente": ["modelo", "rentas", "campanas", "modelo", "rentas"],
            "etiqueta": [
                "propenso_fuga",
                "renta_alta",
                "renta_alta",
                "propenso_fuga",
                "renta_alta",
            ],
            "valor": [0.8, 5000.0, 1.0, 0.2, 1000.0],
        }
    )


@pytest.fixture
def segmentador():
    return SegmentadorDifuso(
        [
            FuenteConfig("modelo", confiabilidad=1.0),
            FuenteConfig(
                "rentas",
                confiabilidad=1.0,
                fuzzificadores={
                    "renta_alta": lambda r: trapezoidal(r, 2000, 4000, np.inf, np.inf)
                },
            ),
            FuenteConfig("campanas", confiabilidad=0.5, fuzzificadores={"renta_alta": binaria}),
        ]
    )


class TestSegmentador:
    def test_perfil(self, tabla, segmentador):
        perfil = segmentador.construir_perfil(tabla)
        # Cliente 1: renta 5000 -> mu=1.0 por rentas; campanas aporta 0.5;
        # OR probabilístico: 1 - (1-1.0)(1-0.5) = 1.0
        assert perfil.loc[1, "renta_alta"] == pytest.approx(1.0)
        assert perfil.loc[1, "propenso_fuga"] == pytest.approx(0.8)
        # Cliente 2: renta 1000 bajo la rampa -> 0; sin evidencia extra.
        assert perfil.loc[2, "renta_alta"] == pytest.approx(0.0)
        assert perfil.loc[2, "propenso_fuga"] == pytest.approx(0.2)

    def test_confiabilidad_atenua(self, tabla):
        seg = SegmentadorDifuso([
            FuenteConfig("modelo", confiabilidad=0.5),
            FuenteConfig("rentas"),
            FuenteConfig("campanas"),
        ])
        perfil = seg.construir_perfil(tabla)
        assert perfil.loc[1, "propenso_fuga"] == pytest.approx(0.4)

    def test_fuente_desconocida(self, segmentador):
        tabla = pd.DataFrame(
            {"cliente_id": [1], "fuente": ["otra"], "etiqueta": ["x"], "valor": [1.0]}
        )
        with pytest.raises(ValueError, match="sin configuración"):
            segmentador.construir_perfil(tabla)

    def test_columnas_faltantes(self, segmentador):
        with pytest.raises(ValueError, match="faltan columnas"):
            segmentador.construir_perfil(pd.DataFrame({"cliente_id": [1]}))

    def test_confiabilidad_invalida(self):
        with pytest.raises(ValueError):
            FuenteConfig("x", confiabilidad=0.0)


class TestDefuzz:
    @pytest.fixture
    def perfil(self):
        return pd.DataFrame(
            {"propenso_fuga": [0.9, 0.1], "renta_alta": [0.5, 0.05]},
            index=pd.Index([1, 2], name="cliente_id"),
        )

    def test_etiqueta_dominante(self, perfil):
        res = etiqueta_dominante(perfil)
        assert res.loc[1, "etiqueta"] == "propenso_fuga"
        assert res.loc[1, "score"] == pytest.approx(0.9)

    def test_valor_estrategico_cambia_ganador(self, perfil):
        res = etiqueta_dominante(perfil, valor_estrategico={"propenso_fuga": 0.1, "renta_alta": 1.0})
        assert res.loc[1, "etiqueta"] == "renta_alta"

    def test_umbral_sin_segmento(self, perfil):
        res = etiqueta_dominante(perfil, umbral=0.2)
        assert res.loc[2, "etiqueta"] == "sin_segmento"

    def test_valor_estrategico_incompleto(self, perfil):
        with pytest.raises(ValueError, match="sin valor estratégico"):
            etiqueta_dominante(perfil, valor_estrategico={"renta_alta": 1.0})

    def test_top_k(self, perfil):
        top = top_k_etiquetas(perfil, k=2, umbral=0.0)
        cliente1 = top[top["cliente_id"] == 1]
        assert list(cliente1["etiqueta"]) == ["propenso_fuga", "renta_alta"]
        # El umbral filtra la evidencia débil del cliente 2.
        top_filtrado = top_k_etiquetas(perfil, k=2, umbral=0.08)
        assert list(top_filtrado[top_filtrado["cliente_id"] == 2]["etiqueta"]) == ["propenso_fuga"]
