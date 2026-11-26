# FastReID Embedding Service

Microservicio productivo de generación de embeddings visuales para re-identificación de personas y vehículos. Parte del ecosistema **OPTRAX**.

## Responsabilidad

Este servicio **SOLO** genera embeddings. No guarda en base de datos, no conoce cámaras, eventos ni usuarios.

```
Perceiver -> Detection + ByteTrack -> Crop relevante
-> FastReID Service (este servicio) -> Embedding
-> Core guarda en pgvector
```

---

## Stack

| Componente | Tecnología |
|---|---|
| Web framework | FastAPI + Uvicorn |
| Modelo | FastReID (ResNet50-IBN) |
| Inferencia | ONNX Runtime CPU (producción) o PyTorch — un solo backend, nunca mezclados |
| Seguridad | API Key + lista blanca de IPs en NGINX (slowapi opcional) |
| Contenedor | Docker + Docker Compose |
| Reverse proxy | NGINX (least_conn sobre N réplicas, allowlist, security headers) |

---

## Endpoints

| Método | Ruta | Auth | Descripción |
|---|---|---|---|
| `GET` | `/health` | No | Estado del servicio y modelos |
| `POST` | `/embed/person` | `x-api-key` | Embedding de persona (2048-dim) |
| `POST` | `/embed/vehicle` | `x-api-key` | Embedding de vehículo (2048-dim) |

### POST /embed/person

```bash
curl -X POST https://tu-dominio/embed/person \
  -H "x-api-key: TU_API_KEY" \
  -F "image=@crop_persona.jpg"
```

Respuesta:
```json
{
  "model": "fastreid_person",
  "dimension": 2048,
  "embedding": [0.021, -0.134, ...],
  "processing_ms": 38
}
```

---

## Setup local

### 1. Variables de entorno

```bash
cp .env.example .env
# Editar .env con API_KEY y rutas de pesos
```

Generar API Key:
```bash
python -c 'import secrets; print(secrets.token_urlsafe(32))'
```

### 2. Pesos del modelo

Descargar pesos preentrenados de FastReID:
- [Market-1501 BagTricks R50](https://github.com/JDAI-CV/fast-reid/releases) → `weights/person_model.pth`
- [VeRi BagTricks R50](https://github.com/JDAI-CV/fast-reid/releases) → `weights/vehicle_model.pth`

### 3. Levantar con Docker Compose

```bash
# CPU-only
docker compose up --build -d

# Con GPU (descomentar bloque deploy en docker-compose.yml y ENABLE_GPU=true en .env)
docker compose up --build -d
```

### 4. Verificar

```bash
curl http://localhost/health
```

---

## Producción

Servidor de 64 núcleos sin GPU, red privada. El servicio es **stateless**: se escala con
`FASTREID_REPLICAS` réplicas de 1 proceso Uvicorn detrás de NGINX (`least_conn`).
Perceiver llama a `POST /embed/person` y `/embed/vehicle` a través de NGINX en el puerto 80.

Garantías de los embeddings (se comparan entre sí en pgvector):

- `INFERENCE_BACKEND=onnx`: solo se carga el `.onnx`; nunca se cae a PyTorch.
- `STRICT_MODELS=true`: si falta un modelo de `REQUIRED_MODELS`, el `.yml` no corresponde al `.pth`,
  el `.onnx` es de otra etiqueta o fue exportado desde un `.pth` distinto al configurado, o el warmup
  (batch 1 y batch `BATCH_MAX_SIZE`) falla, el contenedor **no arranca** y nunca queda healthy.
- `/health` responde `503 {"status": "degraded", ...}` si algún modelo requerido no está cargado.

### 1. Copiar los pesos `.pth` al servidor

```bash
scp person_model.pth vehicle_model.pth usuario@servidor:/opt/fastreid/weights/
```

Los `.pth` y `.onnx` no se versionan (`.gitignore`). Los configs de `configs/` deben corresponder a
esos pesos (`FASTREID_CONFIG_PERSON`, `FASTREID_CONFIG_VEHICLE`).

### 2. Construir la imagen y exportar a ONNX (una vez por versión de pesos)

```bash
cd /opt/fastreid
cp .env.example .env          # editar API_KEY (y rutas si cambian)
docker compose build

# En compose /app/weights se monta :ro; para exportar se monta escribible solo en este paso
for spec in "person configs/msmt17_sbs_R101ibn_person.yml" "vehicle configs/sbs_R50ibn_vehicle.yml"; do
  set -- $spec
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD/weights:/app/weights" \
    fastreid-service:latest \
    python scripts/export_onnx.py --label "$1" --config "$2" \
      --weights "weights/$1_model.pth" --out "weights/$1_model.onnx" --opset 17
done

(cd weights && sha256sum -c person_model.onnx.sha256 vehicle_model.onnx.sha256)
```

`scripts/export_onnx.py` carga el `.pth` en modo estricto, exporta con eje batch dinámico y valida con
16 entradas aleatorias normalizadas (batch 1 y batch 8) que la similitud coseno PyTorch vs ONNX sea
`>= 0.999` en todas. Si falla, no publica el `.onnx` y sale con código 1. Si pasa, escribe
`<out>.sha256` y deja en los metadatos del ONNX la etiqueta y el sha256 del `.pth` de origen, que el
servicio verifica al arrancar.

> **Pesos denormales.** El checkpoint de persona (msmt17 sbs R101-ibn) trae 7.8M de 42.5M pesos float32
> denormales (`0 < |w| < finfo(float32).tiny`). Las convoluciones con denormales van por el camino lento
> de la CPU: 244 ms/recorte frente a 21 ms con esos pesos en 0 (coseno 0.9999999 contra el original).
> `session.set_denormal_as_zero` de ONNX Runtime no los cubre porque los pesos se preempaquetan. Por eso
> el servicio pone en 0 los denormales del `.pth` siempre al cargarlo, y `export_onnx.py` además limpia
> los que pueda generar el export. Con `STRICT_MODELS=true` un `.onnx` con pesos denormales no arranca.
> **Tras actualizar el código hay que re-exportar los `.onnx`** (paso 2).

### 3. Levantar

```bash
docker compose up -d                       # FASTREID_REPLICAS réplicas + nginx
docker compose ps                          # todas las réplicas deben quedar "healthy"
curl -s http://localhost/health
docker compose --profile monitoring up -d  # opcional: node-exporter, cadvisor, promtail
```

NGINX usa `nginx/nginx.prod.conf` (lista blanca: `10.232.102.0/24`, `10.22.13.52`, `127.0.0.1`;
cualquier otra IP recibe 403). Dimensionamiento por defecto: 8 réplicas x `CPU_THREADS=4`.

### Actualizar pesos

Repetir los pasos 1 y 2 y recrear las réplicas: `docker compose up -d --force-recreate fastreid-service`.
Si se copia un `.pth` nuevo sin re-exportar, las réplicas se niegan a arrancar (el ONNX no
corresponde al `.pth`). Los embeddings de pesos distintos **no son comparables**: re-indexar pgvector.

---

## TLS / HTTPS

Colocar los certificados en `nginx/certs/`:
```
nginx/certs/fullchain.pem
nginx/certs/privkey.pem
```

Para Let's Encrypt en DigitalOcean:
```bash
apt install certbot
certbot certonly --standalone -d tu-dominio.com
cp /etc/letsencrypt/live/tu-dominio.com/fullchain.pem nginx/certs/
cp /etc/letsencrypt/live/tu-dominio.com/privkey.pem nginx/certs/
```

---

## GPU (DigitalOcean GPU Droplet)

```bash
# En el droplet
apt install nvidia-container-toolkit
systemctl restart docker

# En .env
ENABLE_GPU=true

# En docker-compose.yml: descomentar bloque deploy.resources
docker compose up --build -d
```

---

## Integración con Core (pgvector)

Tabla sugerida en PostgreSQL:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

-- halfvec(2048): usa float16 (2 bytes/dim) para soportar HNSW con >2000 dims.
-- El servicio genera embeddings de 2048 dims nativos de ResNet50.
CREATE TABLE embeddings (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    event_id    BIGINT NOT NULL,
    camera_id   INTEGER,
    track_id    TEXT,
    object_type TEXT,
    image_path  TEXT,
    embedding   halfvec(2048),
    created_at  TIMESTAMP DEFAULT NOW()
);

CREATE INDEX ON embeddings 
USING hnsw (embedding halfvec_cosine_ops)
WITH (m = 16, ef_construction = 128);
```

Búsqueda forense:
```sql
SELECT id, event_id, camera_id, track_id, object_type,
       embedding <=> '[...]' AS distance
FROM embeddings
ORDER BY distance
LIMIT 20;
```

---

## Seguridad

- API Key validada con comparación en tiempo constante (no vulnerable a timing attacks)
- Producción: lista blanca de IPs en NGINX (`nginx/nginx.prod.conf`); rate limiting slowapi solo con `RATE_LIMIT_ENABLED=true`
- MIME type validado por magic bytes (no por Content-Type del cliente)
- Tamaño máximo de upload: 5MB
- Timeout por request: 30s
- Stack traces nunca expuestos en producción
- Uvicorn no expuesto públicamente (solo accesible desde NGINX interno)
- Usuario no-root en contenedor

---

## Observabilidad

Logs en formato JSON estructurado a stdout:

```json
{"timestamp": "2024-01-15T10:30:00.123Z", "level": "INFO", "logger": "app.api.routes.embed", "message": "embed_person_ok", "dimension": 2048, "processing_ms": 42}
```

Preparado para integrarse con Prometheus + Grafana (métricas custom próxima iteración).
