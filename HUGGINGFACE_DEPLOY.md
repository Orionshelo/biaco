# Guía de Deployment en Hugging Face Spaces

## ✅ Estado Actual: LISTO PARA DEPLOY

Tu aplicación BIACO está **completamente configurada** para desplegarse en Hugging Face Spaces.

## Archivos Requeridos (Todos Presentes)

| Archivo | Estado | Propósito |
|---------|--------|-----------|
| `README.md` | ✅ | Metadatos HF Spaces + documentación |
| `Dockerfile` | ✅ | Configuración del contenedor Docker |
| `requirements.txt` | ✅ | Dependencias de Python |
| `main.py` | ✅ | Aplicación Flask principal |
| `templates/` | ✅ | Plantillas HTML |
| `static/` | ✅ | Assets estáticos (logo, CSS, JS) |

## Configuración del README.md

El archivo `README.md` incluye el frontmatter requerido por HF Spaces:

```yaml
---
title: BIACO - Buscador Cross-Lingual de Licitaciones
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
tags:
  - nlp
  - cross-lingual
  - embeddings
  - procurement
  - spanish
  - english
license: mit
---
```

## Pasos para Deploy en Hugging Face Spaces

### Opción 1: Desde la Web de Hugging Face

1. **Crear nuevo Space**:
   - Ve a https://huggingface.co/spaces
   - Click en "Create new Space"
   
2. **Configurar Space**:
   - **Space name**: `biaco` (o el nombre que prefieras)
   - **License**: MIT
   - **SDK**: Docker
   - **Visibility**: Público o Privado
   
3. **Subir archivos**:
   ```bash
   # Si tienes git configurado con HF
   git remote add origin https://huggingface.co/spaces/TU_USUARIO/biaco
   git push -u origin main
   ```
   
   O usa la interfaz web para subir los archivos manualmente.

4. **Esperar el build**:
   - HF Spaces construirá automáticamente el contenedor Docker
   - El primer deploy puede tomar 5-10 minutos (descarga del modelo)
   - Verás el progreso en la pestaña "Logs"

### Opción 2: Usando la CLI de Hugging Face

```bash
# Instalar huggingface-cli si no la tienes
pip install huggingface_hub

# Login
huggingface-cli login

# Crear el space (primera vez)
huggingface-cli repo create biaco --type space --space_sdk docker

# Clonar el repo
git clone https://huggingface.co/spaces/TU_USUARIO/biaco
cd biaco

# Copiar tus archivos
cp /workspace/* .
cp -r /workspace/templates .
cp -r /workspace/static .

# Subir cambios
git add .
git commit -m "Initial commit: BIACO cross-lingual tender search"
git push
```

## Variables de Entorno (Opcionales)

Puedes configurar estas variables en la interfaz de HF Spaces (Settings → Variables):

| Variable | Valor por Defecto | Descripción |
|----------|------------------|-------------|
| `BIACO_EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Modelo de embeddings |
| `BIACO_EMBED_BATCH_SIZE` | `24` | Batch size para embeddings |
| `PORT` | `7860` | Puerto de la aplicación |

## Tiempos Estimados

| Etapa | Duración |
|-------|----------|
| Build inicial del Docker | 3-5 min |
| Descarga del modelo | 2-3 min |
| Startup de la app | 30-60 seg |
| **Total primera vez** | **~10 min** |
| Deploys posteriores | 2-3 min |

## URLs de Acceso

Una vez deployed, accederás a tu app en:
- **Web**: `https://huggingface.co/spaces/TU_USUARIO/biaco`
- **API**: `https://TU_USUARIO-biaco.hf.space/api/search?q=innovation`

## Endpoints de la API

```bash
# Búsqueda básica
GET /api/search?q=innovation

# Con filtros
GET /api/search?q=education&country=ES&limit=10

# Exportar a Excel
GET /api/export?q=sustainability

# Obtener detalle de licitación
GET /api/tender/{id}
```

## Monitoreo y Logs

- **Logs en tiempo real**: Pestaña "Logs" en tu Space
- **Métricas**: Pestaña "Community" para ver uso
- **Reiniciar**: Settings → Factory reboot

## Troubleshooting

### Error: "Build failed"
- Verifica que el `Dockerfile` esté en la raíz
- Revisa los logs de build para errores específicos
- Asegúrate de que `requirements.txt` tenga todas las dependencias

### Error: "Model not found"
- El modelo se descarga automáticamente en el build
- Verifica conexión a internet en el contenedor
- Checkea que el nombre del modelo sea correcto

### Error: "Port already in use"
- El puerto debe ser 7860 (configurado en README.md)
- Verifica que `app_port: 7860` esté en el frontmatter

### Timeout en el startup
- Normal en el primer deploy (el modelo es grande ~90MB)
- El Dockerfile ya incluye timeout de 300s en Gunicorn
- Si persiste, aumenta `--timeout` en el CMD del Dockerfile

## Optimizaciones Incluidas

✅ **Pre-descarga del modelo**: El Dockerfile descarga el modelo durante el build para startup rápido

✅ **Gunicorn configurado**: 
- 1 worker + 2 threads
- Timeout de 300s para carga inicial
- Bind en 0.0.0.0:7860

✅ **Caché de modelos**: Hugging Face cachea automáticamente los modelos descargados

✅ **Directorio temporal**: `/tmp/biaco_exports` creado para exports de Excel

## Costos

- **Spaces públicos**: Gratis (con límites de CPU/RAM)
- **Spaces privados**: Gratis para repos personales
- **Upgrade a GPU**: Disponible bajo demanda (de pago)

Para esta aplicación, el tier gratuito es suficiente para uso moderado.

## Próximos Pasos

1. ✅ Tu código ya está listo
2. 📝 Crea tu Space en Hugging Face
3. 🚀 Sube los archivos
4. ⏳ Espera el build automático
5. 🎉 ¡Comparte tu app!

## Soporte

Si encuentras problemas:
- Revisa los logs en HF Spaces
- Consulta la docs: https://huggingface.co/docs/hub/spaces
- Issue tracker en tu repositorio

---

**Estado**: ✅ LISTO PARA PRODUCCIÓN
