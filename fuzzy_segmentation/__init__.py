"""Segmentación retail multi-etiqueta con lógica difusa.

En lugar de priorizar y quedarse con una sola etiqueta por cliente,
este paquete construye un *perfil difuso*: una matriz cliente x etiqueta
con grados de pertenencia en [0, 1] que conserva toda la información
de las bases de origen.
"""

from .membership import binaria, sigmoide, trapezoidal, triangular
from .fusion import media_ponderada, or_maximo, or_probabilistico
from .segmentador import FuenteConfig, SegmentadorDifuso
from .defuzz import etiqueta_dominante, top_k_etiquetas

__all__ = [
    "binaria",
    "sigmoide",
    "trapezoidal",
    "triangular",
    "media_ponderada",
    "or_maximo",
    "or_probabilistico",
    "FuenteConfig",
    "SegmentadorDifuso",
    "etiqueta_dominante",
    "top_k_etiquetas",
]
