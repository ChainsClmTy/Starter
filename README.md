# Segmentación retail multi-etiqueta con lógica difusa

Prototipo de metodología para reemplazar la priorización jerárquica de la
segmentación retail (una etiqueta por cliente) por un **perfil difuso**:
una matriz cliente × etiqueta con grados de pertenencia en [0, 1] que
aprovecha todas las etiquetas de las bases de origen.

La metodología completa está en [`docs/metodologia.md`](docs/metodologia.md).

## Idea en tres pasos

1. **Fuzzificación**: cada fila de la tabla consolidada mensual
   `(cliente, fuente, etiqueta, valor)` se convierte en una pertenencia
   μ ∈ [0, 1] con la función configurada para esa fuente/etiqueta
   (scores de modelos casi directo; querys y bases binarias, vía
   variables de intensidad como renta o meses de abono).
2. **Confiabilidad**: la pertenencia se atenúa por el peso de la fuente,
   estimado por backtesting de su precisión histórica.
3. **Fusión**: si una etiqueta llega por varias fuentes, se combinan con
   un OR difuso (suma probabilística por defecto) en vez de pisarse.

La etiqueta única del proceso actual pasa a ser una vista derivada:
`argmax(pertenencia × valor estratégico)`, con la jerarquía vigente como
caso particular.

## Uso rápido

```python
import numpy as np
import pandas as pd
from fuzzy_segmentation import (
    FuenteConfig, SegmentadorDifuso, trapezoidal, etiqueta_dominante,
)

fuentes = [
    FuenteConfig("modelo_fuga", confiabilidad=0.85),  # score directo
    FuenteConfig(
        "base_rentas",
        confiabilidad=0.80,
        fuzzificadores={"renta_alta": lambda r: trapezoidal(r, 2000, 4000, np.inf, np.inf)},
    ),
]
segmentador = SegmentadorDifuso(fuentes, fusion="or_probabilistico")

tabla = pd.DataFrame({
    "cliente_id": [1, 1],
    "fuente": ["modelo_fuga", "base_rentas"],
    "etiqueta": ["propenso_fuga", "renta_alta"],
    "valor": [0.72, 5200.0],
})

perfil = segmentador.construir_perfil(tabla)          # cliente x etiqueta
unica = etiqueta_dominante(perfil, valor_estrategico={"propenso_fuga": 1.0, "renta_alta": 0.8})
```

## Demo y pruebas

```bash
pip install -r requirements.txt
python examples/demo.py    # flujo completo con datos sintéticos
pytest                     # pruebas unitarias
```
