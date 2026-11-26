# Plan de implementación y dimensionamiento de FastReID para 500 cámaras

**Versión:** 1.0  
**Fecha:** septiembre de 2026  
**Alcance:** exclusivamente el módulo `fastReID` ubicado en este repositorio.  
**Uso previsto:** documento técnico para copiar o convertir a Word.

---

## 1. Resumen ejecutivo

Este documento dimensiona únicamente el servicio `FastReID Embedding Service` de este repositorio. El servicio **no recibe ni administra cámaras RTSP**, no decodifica streams de video de forma permanente, no hace tracking, no guarda eventos, no administra usuarios y no escribe embeddings en una base de datos.

Su responsabilidad real es:

1. Recibir una imagen recortada (`crop`) de persona o vehículo mediante HTTP multipart.
2. Validar y decodificar la imagen.
3. Ejecutar inferencia con FastReID sobre el crop.
4. Normalizar el embedding L2 de 2048 dimensiones.
5. Devolver el vector en JSON.

El flujo real es:

```text
Cámara / Perceiver externo
    -> detección y tracking externos
    -> crop de persona o vehículo
    -> FastReID (/embed/person o /embed/vehicle)
    -> embedding JSON
    -> componente externo que persiste o usa el embedding
```

### Recomendación de producción

Para el perfil principal de producción, se recomienda:

- **5 réplicas de inferencia GPU**, distribuidas en al menos 3 nodos físicos o virtuales independientes.
- **4 réplicas activas y 1 réplica de reserva N+1**.
- **Una GPU NVIDIA L4 de 24 GB por réplica** como referencia inicial.
- **8 vCPU y 16 GB de RAM por réplica** como recomendación operativa inicial; 4 vCPU es el mínimo de laboratorio, no el objetivo de producción.
- **Capacidad de aceptación:** al menos 350 embeddings/s por réplica bajo carga sostenida, con p95 y tasa de error definidos en las pruebas de aceptación.
- **Capacidad activa objetivo:** 4 × 350 = 1.400 embeddings/s.
- **Perfil cubierto:** hasta 1.000 embeddings/s nominales para 500 cámaras, con aproximadamente 40 % de margen operativo y tolerancia a la pérdida de una réplica.

La cifra de 350 embeddings/s por réplica **no debe considerarse una medición existente**: es un objetivo de capacidad que debe verificarse con los pesos reales, el formato de los crops y el hardware final. Si la prueba no alcanza ese objetivo, se escala horizontalmente agregando réplicas.

---

## 2. Alcance y exclusiones

### 2.1 Incluido

Este dimensionamiento considera los recursos utilizados por:

- FastAPI y Uvicorn.
- NGINX incluido en `docker-compose.yml`.
- Carga simultánea de los modelos FastReID de persona y vehículo.
- Detector YOLOv8n únicamente si se utiliza `/embed/person/full`.
- Decodificación, validación, transformación PIL/Torchvision y serialización JSON.
- Memoria temporal de requests y batches.
- Transferencia de red entre el productor de crops, NGINX, FastAPI y el consumidor de respuestas.
- Almacenamiento local de pesos, imagen de contenedor y logs propios de la aplicación.

### 2.2 Excluido deliberadamente

No se dimensionan los siguientes componentes porque no pertenecen a esta app:

- Cámaras físicas y sus streams RTSP/ONVIF.
- MediaMTX, LiveKit, WebRTC o servidores de visualización.
- Grabación 24/7 y almacenamiento S3/MinIO.
- Detección y tracking externos del sistema Perceiver.
- PostgreSQL, pgvector, Redis, colas o cualquier base de datos externa.
- Motor de reglas y generación de eventos.
- Frontend, V-Studio y usuarios operadores.
- Infraestructura de monitorización. El impacto de health checks, logs y tracing se considera despreciable frente a inferencia y se deja fuera del dimensionamiento principal.

---

## 3. Hallazgos técnicos del repositorio

### 3.1 Componentes encontrados

| Componente | Implementación | Impacto de recursos |
|---|---|---|
| API | FastAPI + Uvicorn | CPU, RAM, sockets y serialización JSON |
| Proxy | NGINX | CPU y buffers de red; carga baja respecto a inferencia |
| ReID persona | FastReID ResNet50-IBN, embedding 2048 | Principal consumidor de GPU/CPU |
| ReID vehículo | FastReID ResNet50-IBN, embedding 2048 | Principal consumidor de GPU/CPU |
| Detección opcional | Ultralytics YOLOv8n | GPU/CPU adicional; solo en imagen completa |
| Preprocesamiento | PIL + Torchvision | CPU y memoria temporal |
| Contenedor | Docker, Python 3.11 | RAM base y almacenamiento de imagen |
| Tracing/logs | OpenTelemetry y logs JSON | Bajo impacto; no es factor de dimensionamiento |

### 3.2 Modelos y pesos presentes en el repositorio

Los tamaños observados en `weights/` son:

| Archivo | Tamaño aproximado |
|---|---:|
| `person_model.pth` | 537 MB |
| `vehicle_model.pth` | 198 MB |
| `yolov8n.pt` | 6,5 MB |
| `person1_model.pth` | 301 MB; no es la ruta configurada por defecto |

La aplicación carga de forma perezosa los modelos FastReID. Para producción se debe forzar una carga y una inferencia de calentamiento durante el arranque, evitando que la primera solicitud de tráfico real pague el coste de inicialización.

### 3.3 Flujo de inferencia de crop

Los endpoints principales son:

- `POST /embed/person`
- `POST /embed/vehicle`

Cada solicitud realiza:

1. Lectura completa del upload en memoria.
2. Validación de tamaño, formato e integridad.
3. Conversión a PIL.
4. `PadToRatio`.
5. Resize a `384 x 128` para persona o `256 x 256` para vehículo.
6. Conversión a tensor y normalización ImageNet.
7. Forward del modelo FastReID.
8. Normalización L2.
9. Copia del embedding al host.
10. Serialización de 2048 valores `float` a JSON.

El resultado de 2048 floats en JSON no ocupa 8 KB exactos: por formato decimal y estructura HTTP, se debe reservar aproximadamente **25–50 KB por respuesta**, según la cantidad de dígitos y los encabezados.

### 3.4 Endpoint de imagen completa

`POST /embed/person/full` ejecuta YOLO, recorta todas las detecciones y procesa el batch de crops. Este endpoint no representa el camino recomendado para 500 cámaras si se pretende enviar cada frame del substream.

A 500 cámaras y 3 FPS habría que procesar:

```text
500 cámaras × 3 frames/s = 1.500 imágenes completas/s
```

Eso convierte el servicio en una plataforma de detección de video, que no es la función para la que está diseñado este repositorio. El dimensionamiento de este documento usa el flujo correcto: **crops seleccionados por un sistema externo y enviados a los endpoints de embedding**.

---

## 4. Supuestos de dimensionamiento para 500 cámaras

El número de cámaras por sí solo no determina la carga de FastReID. La variable determinante es:

```text
embeddings/s = cámaras × objetos muestreados por cámara × frecuencia de embedding
```

Se definen tres perfiles para evitar una falsa precisión.

| Perfil | Cámaras | Embeddings por cámara/s | Tasa nominal | Tasa con 30 % de margen |
|---|---:|---:|---:|---:|
| Bajo | 500 | 0,5 | 250/s | 325/s |
| Producción recomendado | 500 | 1,0 | 500/s | 650/s |
| Alta densidad | 500 | 2,0 | 1.000/s | 1.300/s |

### Perfil recomendado para compra inicial

Se recomienda comprar para el perfil de alta densidad, porque permite absorber escenas con varios objetos activos y evita dimensionar únicamente para el promedio:

- 500 cámaras.
- Hasta 2 embeddings por cámara por segundo.
- 1.000 embeddings/s nominales.
- 1.300 embeddings/s de diseño con 30 % de margen.
- N+1: la capacidad debe mantenerse después de perder una réplica.

Este supuesto no significa que se deban enviar embeddings en cada frame. El sistema externo debe aplicar tracking y una política de muestreo, por ejemplo, un embedding por track cada cierto intervalo o cuando cambie suficientemente la apariencia.

### Tráfico de red estimado

Para un tamaño promedio de respuesta de 35 KB y una solicitud de crop de 50 KB:

| Perfil | Solicitudes/s | Entrada aproximada | Salida aproximada | Total aproximado |
|---|---:|---:|---:|---:|
| Recomendado | 500/s | 25 MB/s | 17,5 MB/s | 42,5 MB/s ≈ 340 Mbps |
| Alta densidad | 1.000/s | 50 MB/s | 35 MB/s | 85 MB/s ≈ 680 Mbps |
| Alta densidad + margen | 1.300/s | 65 MB/s | 45,5 MB/s | 110,5 MB/s ≈ 884 Mbps |

Estos valores no incluyen retransmisiones, TLS, encabezados ni picos. Para el tráfico exclusivo de esta app se recomienda una red de **10 GbE por nodo de inferencia**; 1 GbE puede funcionar en el promedio, pero no ofrece margen suficiente ante picos, reintentos o distribución desigual.

---

## 5. Dimensionamiento de recursos

### 5.1 Réplica de inferencia recomendada

| Recurso | Mínimo por réplica | Recomendado por réplica | Justificación |
|---|---:|---:|---|
| GPU | 1 GPU NVIDIA CUDA de 16 GB | 1 NVIDIA L4 de 24 GB | Dos modelos FastReID, buffers CUDA, concurrencia y margen |
| CPU | 4 vCPU | 8 vCPU | PIL, Torchvision, HTTP, JSON y preparación de batches |
| RAM | 12 GB | 16 GB | Python, PyTorch, modelos, buffers y concurrencia |
| Disco sistema | 40 GB | 80 GB SSD/NVMe | Imagen, paquetes, pesos, temporales y actualizaciones |
| Disco de logs | 10 GB | 20 GB | Solo logs locales de la app; rotación obligatoria |
| Red | 1 GbE | 10 GbE | Respuesta JSON y picos del perfil de alta densidad |
| Réplicas Uvicorn | 1 proceso | 1 proceso por GPU | Evita duplicar modelos en VRAM/RAM |

### 5.2 Clúster para el perfil de producción recomendado

Para 1.000 embeddings/s nominales, 1.300 embeddings/s de diseño y tolerancia N+1:

| Elemento | Cantidad | Total recomendado |
|---|---:|---:|
| Réplicas FastReID | 5 | 5 servicios independientes |
| GPUs | 1 por réplica | 5 × NVIDIA L4 24 GB |
| Capacidad de diseño por réplica | 350 embeddings/s objetivo | 1.750 embeddings/s instalados |
| Réplicas activas | 4 | 1.400 embeddings/s disponibles |
| Réplica de reserva | 1 | N+1 ante pérdida de una réplica |
| vCPU | 8 por réplica | 40 vCPU asignables |
| RAM | 16 GB por réplica | 80 GB asignables |
| Disco local | 80 GB por réplica | 400 GB brutos |
| Red | 10 GbE por nodo | Recomendado con NIC redundante |

La capacidad activa con cuatro réplicas es 1.400 embeddings/s, superior a los 1.300 embeddings/s del perfil de diseño. Si una réplica se pierde, la quinta ocupa su lugar sin reducir la capacidad objetivo.

### 5.3 Distribución física recomendada

No se recomienda alojar las cinco GPUs en un único servidor si el servicio es crítico. Una distribución razonable es:

- Nodo IA-01: 2 GPUs, 16 vCPU, 32 GB RAM.
- Nodo IA-02: 2 GPUs, 16 vCPU, 32 GB RAM.
- Nodo IA-03: 1 GPU, 8 vCPU, 16 GB RAM, usado como reserva y capacidad adicional.

La distribución final depende de la oferta de servidores y de la política de alta disponibilidad. El balanceador debe retirar una réplica cuando falle el health check o cuando la instancia no responda dentro del timeout establecido.

### 5.4 Perfil CPU-only

El modo CPU existe en el código, pero no se recomienda para 500 cámaras en producción:

- `torch.set_num_threads(1)` y `torch.set_num_interop_threads(1)` limitan el paralelismo por proceso.
- El Dockerfile inicia un único worker Uvicorn.
- El modelo de persona pesa aproximadamente 537 MB y el de vehículo 198 MB sin contar memoria de ejecución.
- La inferencia individual no usa el `BatchProcessor`; dicho módulo es todavía un placeholder.
- La concurrencia HTTP no equivale a capacidad de inferencia: las llamadas síncronas pueden bloquear el event loop y formar cola.

CPU-only debe utilizarse únicamente para desarrollo, contingencia temporal o una carga previamente medida. Para la carga de diseño se debe usar GPU o demostrar mediante benchmark que el número de nodos CPU requerido es aceptable.

### 5.5 Memoria GPU

La reserva de 24 GB por GPU no se justifica por el tamaño de los archivos `.pth` solamente. También incluye:

- Parámetros de los modelos cargados.
- Buffers y workspace de PyTorch/CUDA.
- Tensores de entrada y salida.
- Concurrencia de requests.
- Batches pequeños para evitar inferencia estrictamente uno a uno.
- Fragmentación y margen operativo.

Se debe verificar el consumo real con los dos modelos cargados y con el batch máximo de producción. Si el servicio se separa por tipo de objeto, puede asignarse una réplica a persona y otra a vehículo, pero el reparto debe basarse en la proporción real de tráfico.

---

## 6. Ajustes necesarios antes de producción

El repositorio actual no está listo para declarar soporte de 500 cámaras sin cambios. Los ajustes prioritarios son:

### 6.1 Escalamiento horizontal y balanceo

- Ejecutar una instancia FastReID por GPU.
- Incorporar un balanceador L4/L7 o equivalente delante de las réplicas.
- Mantener afinidad únicamente si el consumidor la necesita; el servicio es stateless.
- Definir health check de disponibilidad real, no solamente de proceso.
- No aumentar workers Uvicorn dentro de una misma GPU sin medir: cada worker puede duplicar modelos en RAM y VRAM.

### 6.2 Batching real

`app/services/batching.py` declara el diseño, pero lanza `NotImplementedError`. Para alcanzar un throughput alto con GPU se debe implementar:

- Cola por tipo de modelo.
- Ventana máxima de espera pequeña, por ejemplo 2–10 ms.
- `max_batch_size` configurable.
- Límite de cola y respuesta 429/503 cuando se alcance la capacidad.
- Cancelación y timeout de solicitudes.
- Métricas internas de cola únicamente para validar capacidad, sin convertirlas en un módulo de monitorización.

La alternativa es usar un runtime de inferencia especializado, pero debe conservarse la compatibilidad del contrato API y validarse la equivalencia de embeddings.

### 6.3 Evitar bloqueo del event loop

Los endpoints están declarados como `async`, pero la llamada a PyTorch es síncrona. Con carga concurrente se debe ejecutar la inferencia en un pool controlado o migrar a un worker de inferencia dedicado. No se debe resolver el problema incrementando indiscriminadamente el número de workers.

### 6.4 Límites actuales incompatibles con 500 cámaras

La configuración actual contiene límites de desarrollo o de baja escala:

- NGINX: `30r/m` por IP para embeddings.
- FastAPI/SlowAPI: `60/minute` para embeddings.
- Uvicorn: un solo worker.
- NGINX solo enruta explícitamente `/embed/person` y `/embed/vehicle`; `/embed/person/full` no está incluido en su expresión de location.
- El endpoint full-image genera detección dentro de la misma aplicación y no debe mezclarse con el tráfico masivo de crops.

Estos límites deben rediseñarse según la tasa de requests del productor, con límites globales y por cliente que no bloqueen el perfil de 1.000 embeddings/s.

### 6.5 Carga de modelos y validación de pesos

Antes de aceptar tráfico:

- Validar que existan `person_model.pth`, `vehicle_model.pth` y los configs configurados.
- Cargar ambos modelos al inicio, no con lazy loading durante el tráfico.
- Ejecutar una inferencia de calentamiento por tipo de modelo.
- Fallar el despliegue si algún modelo obligatorio no carga.
- Verificar que la ruta del detector YOLO solo se requiera si se habilita el endpoint full.
- Fijar y auditar la versión de FastReID clonada en el Dockerfile; actualmente se clona `depth=1` desde la rama por defecto.

---

## 7. Plan de implementación por fases

### Fase 1 — Cierre de contrato y carga esperada

1. Confirmar con el sistema productor cuántos crops por cámara y por segundo se enviarán.
2. Separar formalmente personas y vehículos, indicando la proporción de cada tipo.
3. Confirmar tamaño medio y máximo de los crops.
4. Definir si se usará únicamente `/embed/person` y `/embed/vehicle`.
5. Prohibir el envío de cada frame completo salvo que se cree un dimensionamiento específico de detección.

**Criterio de salida:** tasa nominal, tasa pico, tamaño de request, tamaño de respuesta y política de reintento documentados.

### Fase 2 — Preparación de la aplicación

1. Implementar batching controlado.
2. Separar la inferencia del event loop.
3. Añadir límites de cola, timeout y backpressure.
4. Parametrizar los límites NGINX/SlowAPI para el tráfico real.
5. Corregir el comportamiento del detector cuando `ENABLE_GPU=true` pero CUDA no está disponible.
6. Eliminar o aislar la carga del endpoint full-image del camino de producción masivo.
7. Añadir carga obligatoria y warm-up de los dos modelos durante startup.

**Criterio de salida:** una réplica puede procesar tráfico sostenido sin crecimiento indefinido de cola ni duplicación accidental de modelos.

### Fase 3 — Imagen y despliegue GPU

1. Construir una imagen reproducible con versiones fijadas.
2. Instalar y validar NVIDIA Container Toolkit en los nodos GPU.
3. Ejecutar una réplica por GPU.
4. Distribuir cinco réplicas en al menos tres nodos.
5. Configurar el balanceador para enviar tráfico solo a réplicas saludables.
6. Montar pesos como artefacto inmutable o volumen de solo lectura.
7. Configurar rotación de logs locales.

**Criterio de salida:** todas las réplicas cargan los mismos pesos, reportan el mismo dimensionamiento y sobreviven a reinicios controlados.

### Fase 4 — Prueba de capacidad

La prueba debe usar imágenes reales anonimizadas o representativas y los pesos definitivos:

1. Calentar cada réplica durante al menos 5 minutos.
2. Probar 250, 500, 1.000 y 1.300 requests/s agregadas.
3. Mezclar persona y vehículo en la proporción real.
4. Mantener la prueba al menos 30 minutos por escalón.
5. Medir p50, p95, p99, errores, timeouts, uso de GPU, VRAM, CPU, RAM y cola.
6. Repetir con una réplica retirada para validar N+1.
7. Repetir con ráfagas de 2–5 veces la tasa media durante 30–60 segundos.

**Criterio de aceptación propuesto:**

- 1.000 embeddings/s sostenidos nominales.
- 1.300 embeddings/s como capacidad de diseño distribuida.
- Error de inferencia menor a 0,1 %, excluyendo solicitudes inválidas.
- Sin crecimiento sostenido de la cola.
- p95 definido por el negocio; como objetivo inicial, menor a 500 ms extremo a extremo.
- Una réplica puede perderse y la capacidad activa se mantiene con la reserva N+1.

### Fase 5 — Piloto progresivo

1. Empezar con 25 cámaras.
2. Subir a 100 cámaras y validar distribución de tráfico.
3. Subir a 250 cámaras.
4. Llegar a 500 cámaras después de validar el perfil real de crops por segundo.
5. Comparar la tasa observada con el supuesto de 1.000 embeddings/s.
6. Ajustar réplicas si la densidad de objetos o la frecuencia de muestreo es mayor.

---

## 8. Cálculos de capacidad y fórmulas operativas

### 8.1 Fórmula principal

```text
R = C × O × F
```

Donde:

- `R`: requests de embedding por segundo.
- `C`: número de cámaras.
- `O`: número promedio de objetos que generan embedding por cámara.
- `F`: frecuencia de embedding por objeto en segundos inversos.

Con margen:

```text
R_diseño = R × 1,30
```

Número de réplicas activas:

```text
N_activas = techo(R_diseño / capacidad_validada_por_réplica)
```

Número total con N+1:

```text
N_total = N_activas + 1
```

Con `C = 500`, `O = 2`, `F = 1/s` y una capacidad validada de 350 requests/s:

```text
R = 500 × 2 × 1 = 1.000 requests/s
R_diseño = 1.000 × 1,30 = 1.300 requests/s
N_activas = techo(1.300 / 350) = 4
N_total = 4 + 1 = 5 réplicas
```

### 8.2 Almacenamiento local

Esta app no almacena video ni eventos. El almacenamiento se reserva para:

- Imagen de contenedor y capas de dependencias.
- Pesos FastReID y detector.
- Logs locales temporales.
- Temporales del sistema y actualizaciones.

Recomendación por réplica: **80 GB SSD/NVMe**, con al menos 20 GB libres después del despliegue. No se debe usar este disco para retención de imágenes ni colas persistentes sin un diseño adicional.

### 8.3 RAM de requests

Con un límite actual de 5 MB por upload, una réplica con 16 GB de RAM permite absorber buffers razonables, pero no una concurrencia ilimitada. La capacidad real dependerá del número de solicitudes en validación, PIL, preprocesamiento, inferencia y serialización simultáneamente.

Debe existir un límite explícito de concurrencia por réplica. Es preferible rechazar rápidamente con 429/503 ante saturación que aceptar requests ilimitados y provocar swapping o latencias impredecibles.

---

## 9. Riesgos técnicos y mitigaciones

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Se confunden 500 cámaras con 500 streams RTSP dentro de esta app | Dimensionamiento incorrecto | Mantener la ingesta y tracking fuera del servicio; dimensionar por embeddings/s |
| Se envía un embedding por frame a 3 FPS | 1.500 o más requests/s antes de contar objetos | Aplicar muestreo por track y deduplicación en el productor |
| Sin batching real | Menor utilización de GPU y más overhead por request | Implementar cola/batching o runtime especializado |
| Múltiples workers duplican modelos | Explosión de RAM/VRAM | Un worker por GPU y escalamiento horizontal |
| Lazy loading en producción | Primera request lenta y carrera de inicialización | Carga y warm-up obligatorios en startup |
| Límite NGINX/SlowAPI demasiado bajo | Rechazo de tráfico válido | Ajustar límites al contrato de 500 cámaras |
| Peso o config incorrecto | 503 o modelo ausente | Validación de artefactos antes de admitir tráfico |
| El endpoint full se usa masivamente | Se agrega detección YOLO no dimensionada | Reservarlo para uso controlado o crear un clúster específico |
| Reintentos sin backoff | Amplificación de carga | Idempotencia, backoff y límite de reintentos en el consumidor |
| Variación entre cámaras | Sobrecarga concentrada | Balanceo por tasa, límites por cámara y pruebas con escenas densas |
| Cambio de rama de FastReID | Resultados o consumo no reproducibles | Fijar commit/tag y construir imagen versionada |

---

## 10. Checklist de aceptación para producción

### Aplicación

- [ ] Los dos modelos obligatorios cargan durante startup.
- [ ] Se ejecuta warm-up de persona y vehículo.
- [ ] El contrato de embedding es 2048 dimensiones y está verificado.
- [ ] La inferencia no bloquea indefinidamente el event loop.
- [ ] Existe backpressure y límite de concurrencia por réplica.
- [ ] Batching probado o capacidad individual validada con benchmark.
- [ ] El endpoint full-image está excluido del tráfico masivo o dimensionado por separado.

### Infraestructura exclusiva de FastReID

- [ ] Cinco réplicas configuradas para el perfil de alta densidad.
- [ ] Una GPU dedicada por réplica.
- [ ] 16 GB RAM y 8 vCPU por réplica como punto inicial.
- [ ] Red de 10 GbE por nodo de inferencia.
- [ ] Pesos disponibles como artefacto de solo lectura.
- [ ] Al menos 80 GB SSD/NVMe por réplica.
- [ ] Balanceador con health checks y retiro automático de réplicas defectuosas.

### Carga

- [ ] 500 cámaras representadas por tráfico de crops.
- [ ] Prueba a 500 embeddings/s.
- [ ] Prueba a 1.000 embeddings/s.
- [ ] Prueba a 1.300 embeddings/s con margen.
- [ ] Prueba de pérdida de una réplica.
- [ ] Prueba de ráfaga y recuperación de cola.
- [ ] Error menor a 0,1 % para solicitudes válidas.
- [ ] Sin swapping ni crecimiento sostenido de memoria.

---

## 11. Conclusión

El repositorio analizado implementa un servicio stateless de embeddings, no una plataforma de ingestión de 500 cámaras. El recurso crítico es la inferencia FastReID; la monitorización, los health checks y el proxy tienen un consumo marginal frente a GPU, preprocesamiento y serialización de 2048 valores.

Para producción, el dimensionamiento recomendado es de **cinco réplicas FastReID GPU**, con **una NVIDIA L4 de 24 GB, 8 vCPU y 16 GB RAM por réplica**, distribuidas con capacidad activa para al menos **1.300 embeddings/s** y una reserva N+1. Esta recomendación cubre 500 cámaras bajo el supuesto conservador de hasta dos embeddings por cámara por segundo, pero debe cerrarse con una prueba de carga usando los pesos y crops definitivos.

Si el sistema productor envía una tasa distinta, no se debe recalcular por número de cámaras sino con la fórmula `cámaras × objetos × frecuencia`. Esa es la variable que determina cuántas réplicas GPU se necesitan y evita comprar infraestructura para una carga que esta aplicación realmente no procesa.

---

