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

## Tablero

`https://<tu-usuario>.github.io/wxedge/` — se actualiza solo cada 2 minutos con el último ciclo publicado.

- **Ahora**: dónde entraría el modelo en este momento (comprar Sí/No, precio actual, precio máximo, probabilidad
  del modelo y del mercado, ganancia esperada y tiempo al cierre). Con «Avisarme de entradas nuevas» el
  navegador avisa mientras la página esté abierta.
- **Registro**: cada entrada que aparece en «Ahora» se registra una vez, al precio de ese momento, y se marca
  ✓ o ✗ cuando se resuelve.
- **Capital**: capital simulado que empieza en $1.000 y pone $10 por entrada mientras haya caja libre; curva en
  el tiempo (con lo abierto a precio de hoy), caída máxima y ganancia por día.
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

## Datos guardados en el repositorio

| Ruta | Contenido |
|---|---|
| `data/estado/eventos.json` | Eventos activos, predicción de la víspera y del mediodía, resultados y puntajes |
| `data/estado/papel.json` | Todas las operaciones simuladas |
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
