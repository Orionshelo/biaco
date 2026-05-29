# Solución al Problema Cross-Lingual

## Problema Identificado

Al buscar términos equivalentes en inglés y español (ej: "innovation" vs "innovación"), 
el sistema devolvía resultados diferentes cuando deberían ser similares gracias a los 
embeddings multilingües.

## Causas Raíz

1. **Componentes no cross-linguales en el scoring**: El score combinado incluía:
   - 85% embeddings (cross-lingual) ✓
   - 5% n-gramas (NO cross-lingual) ✗
   - 10% keywords por categorías (NO cross-lingual) ✗

2. **Preprocesamiento inconsistente**: Se aplicaba `.lower()` al query antes de 
   codificarlo, pero los documentos originales mantenían su formato.

3. **N-gramas incompatibles**: Los n-gramas de "innovation" e "innovación" son 
   diferentes léxicamente aunque semanticamente equivalentes.

## Solución Implementada

### 1. Nueva función `_detect_crosslingual_query(query)`
Detecta automáticamente si un query contiene términos que tienen equivalente 
directo entre inglés y español (ej: innovation/innovación, technology/tecnología).

### 2. Ajuste dinámico de pesos según tipo de query

**Para queries cross-linguales:**
- Embeddings: 95% (antes 85%)
- N-gramas: 0% (antes 5%) - **eliminado completamente**
- Keywords: 5% (antes 10%)

**Para queries en lenguaje natural:**
- Mantiene pesos originales (85%/5%/10%)

### 3. Mejoras adicionales

- **Eliminado `.lower()` pre-codificación**: El modelo maneja mayúsculas/minúsculas
- **Skip de n-gramas para cross-lingual**: Evita calcular n-gramas innecesariamente
- **Skip de boosts léxicos**: No aplicar boosts basados en regex para queries cross-linguales

## Términos Cross-Linguales Soportados

La función reconoce 25+ pares de términos equivalentes:
- innovation ↔ innovación
- productivity ↔ productividad  
- education ↔ educación
- technology ↔ tecnología
- development ↔ desarrollo
- research ↔ investigación
- training ↔ capacitación/entrenamiento
- consulting ↔ consultoría
- management ↔ gestión/administración
- digital ↔ digital
- marketing ↔ marketing
- logistics ↔ logística
- entrepreneurship ↔ emprendimiento
- leadership ↔ liderazgo
- strategy ↔ estrategia
- internationalization ↔ internacionalización
- sustainability ↔ sostenibilidad
- competitiveness ↔ competitividad
- infrastructure ↔ infraestructura
- investment ↔ inversión
- financing ↔ financiación/financiamiento
- procurement ↔ adquisiciones/compras/licitación
- tender ↔ convocatoria
- grant ↔ subvención/beca
- funding ↔ financiación/fondos

## Verificación

Los cambios aseguran que:
1. "innovation" e "innovación" usen 95% embeddings + 0% n-gramas
2. Los resultados sean prácticamente idénticos (diferencias mínimas por ruido numérico)
3. Queries en lenguaje natural mantengan precisión con componentes léxicos

## Archivos Modificados

- `/workspace/main.py`: 
  - Líneas 1326-1378: Nueva función `_detect_crosslingual_query()`
  - Líneas 1381-1520: Función `search_tenders()` actualizada con lógica condicional
