# WXEDGE · mercados de temperatura en vivo (operación en papel)

Sistema que corre solo cada ~15 minutos en GitHub Actions y publica un tablero en GitHub Pages:

1. **Descubre** los eventos diarios de temperatura máxima y mínima de Polymarket (solo lectura).
2. **Registra** datos reales: METAR de [aviationweather.gov](https://aviationweather.gov), pronósticos por
   conjuntos de [Open-Meteo](https://open-meteo.com) y el mejor precio de los libros de órdenes.
3. **Predice** la probabilidad de cada intervalo con un modelo preliminar (`v0-ens-bc`).
4. **Evalúa** el valor esperado neto contra el libro real (spread, deslizamiento y comisión).
5. **Opera en papel**: abre operaciones simuladas de $10 cuando una señal pasa todos los filtros.
6. **Resuelve**: con los METAR (provisional) y con el resultado oficial de Polymarket (final), marca si
   cada predicción y cada operación **acertó o falló** y acumula el puntaje frente al mercado.

> Nunca coloca órdenes, no usa billeteras ni claves. Nada de esto es asesoría financiera y el modelo
> **no está validado**: una diferencia positiva frente al mercado no es, por sí sola, una oportunidad.
> Operar en Polymarket puede estar restringido o prohibido donde vives; consulta la normativa local.

## Modo de producción: solo lo que pasa la simulación

Desde el 9-dic-2026 el sistema solo registra entradas de una regla que haya ganado dinero **fuera de muestra**
en la simulación con datos pasados (`wxedge/live/estrategia.py`, `wxedge/live/backtest.py`):

- **Regla candidata**: máximas del mismo día, entre las 9:00 y las 16:00 hora local; la probabilidad es una mezcla
  log-lineal del modelo con el precio del mercado (peso del modelo elegido en los primeros días de la simulación);
  se entra si, pagando el precio de venta y la comisión, se esperan al menos 3 centavos por acción, también en un
  escenario prudente (margen de seguridad n_eff = 800), y el precio del lado comprado está entre 0,10 y 0,90.
  Solo mercados con precios coherentes. El margen se aflojó el 9-dic (antes n_eff = 200, que casi nunca entraba):
  es el ajuste más suelto que no perdió en la simulación; más suelto que eso, las entradas pierden dinero.
- **Estados de la regla** según la simulación (los dias del final no se usan para elegirla):
  - *aprobada*: al menos 100 entradas en 10 días distintos y rendimiento después de spread y comisión por encima
    de 0 con 95 % de confianza; se registra en papel.
  - *en prueba*: no perdió ni en el periodo de ajuste ni en el de prueba, pero tiene pocas entradas; se registra en
    papel con los precios reales del libro para medirla. No es una señal para arriesgar dinero.
  - *descartada* o *sin evaluar*: «Ahora» no muestra entradas y no se registra nada.
- **Reevaluación semanal**: el flujo «Simulación histórica» corre cada lunes con los días nuevos (y se puede lanzar
  a mano; con `solo_simular=true` usa lo ya descargado y tarda pocos minutos). Si la regla pasa, las entradas se
  activan solas en papel en el siguiente ciclo; si deja de pasar, se apagan.
- **Al cambiar las reglas** (`version` en `estrategia.py`), el registro en papel anterior se archiva en
  `data/archivo/` y el nuevo empieza de cero.
- Las mínimas ya no se siguen: en la simulación, el 85-90 % de las veces sus mercados no tenían precios negociables.

Resultado de la simulación de máximas (24-sep a 7-dic-2026, 2.480 eventos, 48 estaciones), con el modelo usando
solo lo publicado antes de la hora de cada precio: el mercado pronostica mejor que el modelo en todos los cortes
(víspera, 9:00, 12:00 y 15:00), y la mezcla óptima casi no le da peso al modelo. La regla candidata entra muy poco
(24 entradas en el ajuste, +12 %; 20 en la prueba, +39 %): no perdió, pero con tan pocas entradas no es evidencia.
Por eso queda *en prueba* en papel.

## Tablero

`https://<tu-usuario>.github.io/wxedge/` — se actualiza solo cada 2 minutos con el último ciclo publicado.

- **Ahora**: dónde entraría el modelo en este momento (comprar Sí/No, precio actual, precio máximo, probabilidad
  del modelo y del mercado, ganancia esperada y tiempo al cierre). Con «Avisarme de entradas y resultados» el
  navegador avisa mientras la página esté abierta.
- **Registro**: cada entrada que aparece en «Ahora» se registra una vez, al precio de ese momento, y se marca
  ✓ o ✗ en cuanto se sabe el resultado (ver abajo), con una lista de los resultados de las últimas 24 horas.
  Un selector cambia entre las dos estrategias (compra inmediata y orden límite).
- **Capital**: las dos estrategias lado a lado, cada una con $1.000 simulados y $10 por entrada mientras haya caja
  libre; curva en el tiempo (con lo abierto a precio de hoy), caída máxima y ganancia por día.
- **Mercados**, **Modelo** (predicción registrada contra resultado y contra el mercado) y **Estado**.

## Modelo `v1-mezcla` (desde el 8-dic-2026)

- Pronósticos deterministas de Open-Meteo: ECMWF IFS y AIFS, GFS, ICON, Météo-France, UK Met Office, JMA, GEM y,
  en EE. UU., NBM; además el NBM de estación de NOAA (NBS, vía el archivo MOS de IEM) con su desviación.
- Calibración diaria por estación y por modelo: sesgo y error a 1 y 2 días frente a los METAR de ~45 días
  (Open-Meteo Previous Runs), con más peso a los días recientes.
- Mezcla con pesos ∝ 1/error⁴: los modelos que mejor le atinan a esa estación mandan. La dispersión es el
  error de la mezcla en la ventana × 1,25 (corrección fuera de muestra medida en LaGuardia), nunca menor que
  la dispersión del conjunto de ese día.
- En LaGuardia, a 1 día, la mezcla tuvo un error típico de 0,57 °C en máximas (0,7 °C con la corrección) frente a
  0,65–1,3 °C de cada modelo por separado. Si una estación no tiene datos suficientes se usa v0.

## Modelo de respaldo `v0-ens-bc`

- Miembros de ECMWF IFS ENS (51), GEFS (31) e ICON EPS (40): máxima o mínima horaria de cada miembro
  dentro del día local de la estación.
- Corrección de sesgo por estación: METAR de los últimos ~45 días (Iowa Environmental Mesonet) frente al
  pronóstico del día anterior (Open-Meteo Previous Runs). Los sesgos con pocos días se encogen hacia 0.
- Mezcla de normales, una por modelo. Si el conjunto es más seguro que el error medido, se ensancha.
- Durante el día: valor final = máximo entre lo ya observado y el resto del día, con la mitad del error
  actual trasladado a las horas que faltan. Las mínimas se tratan como máximas con signo cambiado.
- Probabilidad exacta por intervalo sobre la rejilla de décimas de °C del grupo T (o °C enteros si la
  estación no reporta grupo T), con redondeo de mitades hacia arriba y conversión a °F.

## Señales y operación en papel

| Nivel | Condición |
|---|---|
| Candidata | EV neto ≥ $0,03 por acción, EV con margen de seguridad > 0, spread ≤ 0,10, profundidad ≥ $50, > 1 h al cierre |
| Candidata validada | Lo anterior y, además, ≥ 60 eventos oficiales con log score mejor que el mercado (IC 95 % < 0) y ECE ≤ 0,05 |
| Vigilar | Diferencia ≥ 5 puntos o EV neto ≥ $0,01 sin pasar todos los filtros, o discrepancia extrema con el mercado (más de 30 puntos o un factor > 12 en momios): un mercado líquido rara vez se equivoca tanto, así que se trata como posible error del modelo |

Salvaguardas del modelo preliminar: no se opera en papel en estaciones sin al menos 20 días de
calibración, ni cuando la mediana del modelo se aleja del mercado más de 1,5 errores típicos.

Margen de seguridad: `q_bajo = q − 1,28·√(q(1−q)/200)`. Cada operación simulada recorre el libro real
del momento con $10 y paga la comisión de Weather (`0,01 · p · (1 − p)` por acción). Toda entrada candidata se registra mientras
haya caja libre en el capital simulado ($1.000 iniciales).

### Orden límite simulada (desde el 8-dic-2026)

Segunda estrategia sobre las mismas señales, con su propio capital de $1.000: en vez de pagar el precio de venta,
deja una oferta de compra al mejor precio de compra del libro (un centavo más si cabe y no supera el precio máximo),
sin comisión. Es una simulación conservadora:

- Se llena solo si en un ciclo posterior el precio de venta del mismo lado baja hasta la oferta o más abajo (si
  alguien ofrece vender ahí, la oferta en reposo habría casado antes). No ve lo que pasa entre ciclos ni la cola.
- Se revisa primero si se llenó y después si se cancela: así se modela que, cuando el precio se desploma por una
  observación nueva, otros venden antes de que el modelo reaccione (selección adversa).
- Se cancela si la señal se debilita (modelo a menos de 3 puntos de la oferta, o margen de seguridad por debajo)
  o si salta una salvaguarda; vence al terminar el día del evento. Lo pendiente se reserva de la caja.

### Cuándo se marca el resultado

Se revisa en cada ciclo (cada 15 minutos), del dato más rápido al definitivo:

1. **Durante el día**: la máxima solo puede subir y la mínima solo bajar, así que lo ya observado decide algunos
   intervalos (si la máxima llegó a 22 °C, «21 °C» ya perdió y «20 °C o más» ya ganó). Se marca como provisional.
   Si el extremo lo pone el último informe con un salto de más de 3 °C, se espera al siguiente; si ese día hubo un
   dato sospechoso, no se decide nada antes del oficial.
2. **Al terminar el día local**: resultado con los METAR del día completo (provisional).
3. **Oficial**: Polymarket resuelve solo estos mercados, en general menos de una hora después de terminar el día
   (Pekín, 8-dic-2026: terminó a las 16:00 UTC y se resolvió a las 16:35). Se consulta desde que termina el día y
   se exigen precios de liquidación exactos (1 y 0). Si el oficial no coincide con el provisional, manda el oficial
   y la entrada queda marcada como corregida. El semáforo de validación solo cuenta resultados oficiales.

### Control de calidad de METAR

Un informe rutinario que salta más de 5 °C y vuelve en el siguiente (p. ej. KORD 6-dic-2026 09:51,
T02000089 entre informes de 10,0 °C) se descarta para calibrar y predecir. La regla oficial no lo descarta sola,
así que si ese dato cambiaría el resultado oficial el evento no se opera y el tablero lo marca. Los errores de
calibración, además, se recortan a ±3,5 desviaciones robustas.

## Datos guardados en el repositorio

| Ruta | Contenido |
|---|---|
| `data/estado/eventos.json` | Eventos activos, predicción de la víspera y del mediodía, resultados y puntajes |
| `data/estado/papel.json` | Todas las operaciones simuladas de compra inmediata |
| `data/estado/ordenes.json`, `papel_pasivo.json` | Órdenes límite simuladas y las posiciones que se llenaron |
| `data/estado/calibracion.json` | Sesgo y error típico por estación |
| `data/metar/AAAA-MM-DD.txt` | METAR crudos |
| `data/libros/AAAA-MM-DD/HH.jsonl` | Mejor bid/ask y profundidad de cada intervalo activo, cada ciclo |
| `data/predicciones/AAAA-MM-DD.jsonl` | Probabilidades del modelo y precio del mercado, cada ciclo |
| `data/historial/` | Puntajes oficiales y eventos archivados |

## Operación

- **Ejecutar a mano**: Actions → *Ciclo WXEDGE* → *Run workflow*.
- **Pausar**: Actions → *Ciclo WXEDGE* → menú `…` → *Disable workflow*.
- **Parámetros**: `wxedge/live/config.py` (monto simulado, número de estaciones, modelos…).
- **Probar fuentes**: `python -m wxedge.live sondeo`. **Pruebas**: `python -m pytest -q tests`.

GitHub puede retrasar las ejecuciones programadas varios minutos y desactiva los flujos programados de
repositorios sin actividad durante 60 días (los propios commits de datos cuentan como actividad).

Datos de pronóstico: Open-Meteo (CC BY 4.0; la API gratuita es para uso no comercial).
Observaciones: NOAA Aviation Weather Center e Iowa Environmental Mesonet.
