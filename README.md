---
title: BIACO - Buscador Cross-Lingual de Licitaciones
emoji: "🔍"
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

# BIACO - Buscador Inteligente de Licitaciones

Buscador multilingüe (español-inglés) de licitaciones y convocatorias con soporte cross-lingual.

## Características

- 🔍 **Búsqueda cross-lingual**: Busca en español o inglés, obtén resultados relevantes en ambos idiomas
- 🤖 **Embeddings multilingües**: Modelo paraphrase-multilingual-MiniLM-L12-v2
- 📊 **Scoring híbrido**: Combina embeddings semánticos (95%), n-gramas y keywords
- 📥 **Exportación Excel**: Descarga los resultados en formato XLSX
- 🌐 **Interfaz web responsive**: Flask + HTML/CSS/JS

## Uso

### Web Interface
Accede a la aplicación web en el puerto 7860.

### API Endpoints

```bash
# Búsqueda básica
curl "http://localhost:7860/api/search?q=innovation"

# Búsqueda con filtros
curl "http://localhost:7860/api/search?q=education&country=ES&limit=10"

# Exportar resultados
curl "http://localhost:7860/api/export?q=sustainability" -o results.xlsx
```

## Términos Cross-Lingual Soportados

El sistema detecta automáticamente equivalentes directo inglés-español:
- innovation ↔ innovación
- productivity ↔ productividad  
- education ↔ educación
- technology ↔ tecnología
- development ↔ desarrollo
- research ↔ investigación
- training ↔ capacitación
- consulting ↔ consultoría
- management ↔ gestión
- entrepreneurship ↔ emprendimiento
- leadership ↔ liderazgo
- strategy ↔ estrategia
- sustainability ↔ sostenibilidad
- investment ↔ inversión
- procurement ↔ adquisiciones
- tender ↔ convocatoria
- grant ↔ subvención
- funding ↔ financiación

## Deployment en Hugging Face Spaces

Este espacio está configurado para deploy automático usando Docker.

### Requisitos
- Dockerfile incluido
- requirements.txt con dependencias
- README.md con metadatos HF Spaces

### Variables de Entorno
- `BIACO_EMBEDDING_MODEL`: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- `BIACO_EMBED_BATCH_SIZE`: 24

## Licencia

MIT
