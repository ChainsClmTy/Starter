# Metodología: segmentación retail multi-etiqueta con lógica difusa

## 1. Problema

El proceso mensual actual consolida múltiples bases —salidas de modelos,
querys, bases propias y la segmentación a nivel banco— en una tabla donde
un cliente puede tener varias etiquetas a la vez (cuenta sueldo, renta
alta y propenso a fugar simultáneamente). Luego una **priorización
jerárquica** se queda con una sola etiqueta por cliente.

Esto tiene tres costos:

1. **Pérdida de información**: se descartan todas las etiquetas menos una,
   aunque sean accionables (el cliente propenso a fugar que además es
   renta alta merece una retención distinta a la de uno de banca masiva).
2. **Rigidez**: la jerarquía es fija y binaria; no distingue entre un
   cliente que es "apenas" renta alta y uno que lo es con holgura.
3. **Inestabilidad**: un cliente al borde de un umbral salta de segmento
   mes a mes, degradando la continuidad comercial.

## 2. Propuesta: perfil difuso

En lugar de una etiqueta por cliente, la salida del proceso pasa a ser un
**perfil difuso**: una matriz cliente × etiqueta con grados de
pertenencia μ ∈ [0, 1].

```
cliente_id | propenso_fuga | renta_alta | cuenta_sueldo | banca_masiva
    1001   |     0.72      |    0.95    |     0.40      |     1.0
    1002   |     0.10      |    0.00    |     1.00      |     1.0
```

La construcción tiene tres pasos, cada uno con una decisión metodológica
explícita.

### Paso 1 — Fuzzificación: de dato crudo a pertenencia

Cada fila de la tabla consolidada `(cliente, fuente, etiqueta, valor)` se
transforma en una pertenencia con una **función de pertenencia** elegida
según el tipo de fuente:

| Tipo de fuente | Ejemplo | Función recomendada |
|---|---|---|
| Score de modelo | prob. de fuga | Identidad (score calibrado) o sigmoide si el score no está calibrado |
| Query con variable de intensidad | meses con abono de sueldo | Trapezoidal: `trapezoidal(meses, 1, 4, ∞, ∞)` — 1 mes casi no cuenta, 4+ es pertenencia plena |
| Variable continua con umbral de negocio | renta ≥ umbral para "renta alta" | Trapezoidal en rampa: `trapezoidal(renta, 2000, 4000, ∞, ∞)` reemplaza el corte duro por una transición |
| Concepto de "rango medio" | renta media | Triangular o trapezoidal con meseta |
| Flag puramente binario | segmento banco | Binaria (0/1); la incertidumbre se maneja en el paso 2 |

**Calibración de parámetros.** Los puntos de quiebre (a, b, c, d) se
fijan con criterio de negocio inicial y luego se calibran contra
resultado observado: por ejemplo, para "propenso a fugar" se toma la tasa
de fuga real por tramo de score y se ajusta la función para que μ ≈
P(fuga | valor). Con eso las pertenencias tienen interpretación
probabilística y son comparables entre etiquetas.

### Paso 2 — Confiabilidad de la fuente

No todas las bases valen lo mismo. A cada fuente se le asigna un peso
`w ∈ (0, 1]` y la pertenencia se atenúa: `μ' = μ · w`.

- El peso se estima por **backtesting**: precisión histórica de la fuente
  contra la realidad observada (¿cuántos marcados "renta alta" por la
  base de campañas realmente lo eran según renta acreditada?).
- Bases duras (contrato de cuenta sueldo vigente) → w ≈ 1.0.
- Heurísticas o bases desactualizadas → w bajo.
- Los pesos se recalibran periódicamente (semestral) y quedan
  versionados: son parte de la configuración, no del código.

### Paso 3 — Fusión: misma etiqueta desde varias fuentes

Cuando una etiqueta llega por más de una fuente, las pertenencias se
combinan con una **t-conorma (OR difuso)** en vez de pisarse:

- **Suma probabilística** `1 − ∏(1 − μᵢ)` (recomendada por defecto):
  dos evidencias moderadas se refuerzan (0.6 y 0.5 → 0.8). Correcta
  cuando las fuentes son razonablemente independientes.
- **Máximo** `max(μᵢ)`: la mejor evidencia manda, sin refuerzo. Usar
  cuando las fuentes están muy correlacionadas (derivan de los mismos
  datos), para no inflar la pertenencia por contar la misma evidencia
  dos veces.
- **Media ponderada**: cuando las fuentes pueden *contradecirse* y se
  quiere que el desacuerdo baje la pertenencia final.

## 3. Uso del perfil aguas abajo

El perfil difuso es el producto; la etiqueta única es una **vista**
derivada de él:

- **Etiqueta única (compatibilidad con el proceso actual):**
  `etiqueta = argmax(μ_e · v_e)` donde `v_e` es el **valor estratégico**
  de la etiqueta para el banco (retención > inversión > vinculación >
  masivo). La priorización jerárquica vigente es el caso particular con
  pertenencias binarias y valores que replican el orden de la jerarquía —
  lo que garantiza una transición controlada.
- **Umbral de asignación:** si el mejor score no supera un mínimo, el
  cliente queda `sin_segmento` explícitamente, en vez de forzar una
  asignación débil.
- **Multi-oferta:** top-k etiquetas por cliente permite que un mismo
  cliente reciba la acción de retención *y* la oferta de inversión, cada
  una dosificada por su pertenencia (intensidad de la acción, canal,
  frecuencia de contacto).
- **Dimensionamiento difuso:** el tamaño de un segmento es `Σ μ` en vez
  de un conteo, lo que da estimaciones de potencial más realistas.

## 4. Validación y gobierno

1. **Paralelo (shadow run):** correr 2–3 meses la metodología difusa en
   paralelo al proceso vigente y medir la matriz de transición entre la
   etiqueta jerárquica y la etiqueta dominante difusa. Los cambios deben
   ser explicables caso a caso.
2. **Estabilidad temporal:** % de clientes que cambian de etiqueta
   dominante mes a mes; la versión difusa debería reducirlo (las
   transiciones suaves eliminan el efecto frontera de los umbrales).
3. **Lift comercial:** en campañas A/B, comparar respuesta cuando la
   intensidad de la acción se dosifica por pertenencia vs. etiqueta
   binaria.
4. **Gobierno de configuración:** funciones de pertenencia, pesos de
   confiabilidad y valores estratégicos viven en configuración
   versionada, con dueño de negocio y revisión periódica.

## 5. Alternativas consideradas

- **Promedio simple de flags:** no distingue calidad de fuente ni
  intensidad; la fuzzificación + confiabilidad lo generaliza.
- **Modelo supervisado de segmento único:** requiere una "verdad" de
  segmento que no existe (el segmento es una decisión, no un hecho), y
  reintroduce la etiqueta única.
- **Dempster–Shafer:** maneja mejor el conflicto entre fuentes, pero su
  complejidad de calibración y explicación no se justifica como primer
  paso; la media ponderada cubre el caso de fuentes contradictorias.
- **Clustering difuso (fuzzy c-means):** genera segmentos *nuevos* en
  lugar de aprovechar las etiquetas de negocio existentes; puede ser una
  fase 2 para descubrir segmentos, no reemplaza esta consolidación.

## 6. Implementación en este repositorio

| Módulo | Contenido |
|---|---|
| `fuzzy_segmentation/membership.py` | Funciones de pertenencia (triangular, trapezoidal, sigmoide, binaria) |
| `fuzzy_segmentation/fusion.py` | Operadores de fusión (suma probabilística, máximo, media ponderada) |
| `fuzzy_segmentation/segmentador.py` | `FuenteConfig` (confiabilidad + fuzzificadores por etiqueta) y `SegmentadorDifuso` (tabla larga → perfil) |
| `fuzzy_segmentation/defuzz.py` | Etiqueta dominante con valor estratégico y umbral; top-k multi-oferta |
| `examples/demo.py` | Flujo completo con datos sintéticos y comparación contra la priorización jerárquica |
| `tests/` | Pruebas unitarias de cada componente |
