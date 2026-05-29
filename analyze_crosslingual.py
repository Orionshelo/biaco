"""
Análisis del problema cross-lingual en search_tenders
El problema es que "innovation" e "innovación" deberían devolver resultados similares
gracias a los embeddings multilingües, pero están devolviendo resultados diferentes.
"""

# Analicemos la función search_tenders paso a paso:

print("="*80)
print("ANÁLISIS DEL PROBLEMA CROSSLINGUAL")
print("="*80)

print("""
En la función search_tenders (líneas 1326-1447 de main.py), se sigue este proceso:

1. Paso 1 (línea 1379): 
   query_embedding = model.encode([query.lower().strip()], normalize_embeddings=True)
   
   PROBLEMA DETECTADO: Se aplica .lower() al query ANTES de codificarlo.
   
2. Paso 2 (línea 1392):
   query_ngrams = _generate_ngrams(query, ns=(1, 2, 3))
   
   Aquí NO se aplica lower(), pero _generate_ngrams llama a preprocess_text()
   que SÍ convierte a minúsculas y normaliza (quita tildes).

3. El problema PRINCIPAL está en el Paso 1:
   - "innovation".lower() = "innovation" 
   - "innovación".lower() = "innovación"
   
   Aunque el modelo multilingüe DEBERÍA mapear ambas palabras a vectores similares,
   hay un problema adicional en cómo se procesan los textos del documento.

4. En las líneas 1337-1346, _get_doc_description() extrae texto de los documentos,
   pero NO se normaliza antes de pasar al embedding. Los documentos se codificaron
   con su texto original (con tildes, mayúsculas, etc.).

5. Sin embargo, para n-gramas (línea 1395-1396):
   doc_descriptions = results.apply(_get_doc_description, axis=1)
   doc_ngrams_list = doc_descriptions.apply(lambda t: _generate_ngrams(t, ns=(1, 2, 3)))
   
   _generate_ngrams usa preprocess_text() que NORMALIZA (quita tildes):
   - "innovación" → "innovacion"
   - "innovation" → "innovation"
   
   Esto hace que los n-gramas de "innovation" e "innovación" sean DIFERENTES.

6. El score combinado (líneas 1414-1418):
   results['similarity'] = (
       w_embed * results['similarity_embedding'] +    # 85%
       w_ngram * results['similarity_ngram'] +        # 5%
       w_keywords * results['similarity_keywords']    # 10%
   )
   
   Aunque el peso de embeddings es alto (85%), el componente de n-gramas (5%)
   y keywords (10%) PUEDEN estar causando diferencias porque NO son cross-linguales.

SOLUCIÓN PROPUESTA:
-------------------
El verdadero problema puede estar en que:

a) El modelo de embeddings no está cargando correctamente por falta de memoria/espacio
b) Los textos de los documentos originales tienen sesgo hacia español o inglés
c) La combinación de scores está penalizando el cross-lingual puro

Para verificar si es el modelo, deberíamos:
1. Usar un modelo más pequeño que quepa en memoria
2. O hacer un test unitario del encoder directamente
""")

print("\n" + "="*80)
print("VERIFICANDO EL CÓDIGO DE PREPROCESAMIENTO")
print("="*80)

# Simular lo que hace preprocess_text
import unicodedata
import re

def preprocess_text(text):
    if not text:
        return ''
    text = str(text).lower()
    text = unicodedata.normalize('NFD', text)
    text = ''.join([c for c in text if unicodedata.category(c) != 'Mn'])
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text

test_cases = [
    ("Innovation", "Innovación"),
    ("Productivity", "Productividad"),
    ("Education", "Educación"),
]

print("\nPreprocesamiento de textos:")
for en, es in test_cases:
    en_processed = preprocess_text(en)
    es_processed = preprocess_text(es)
    match = "✓ MATCH" if en_processed == es_processed else "✗ DIFFERENT"
    print(f"  {en:20} → {en_processed:20}")
    print(f"  {es:20} → {es_processed:20}  [{match}]")

print("\n" + "="*80)
print("CONCLUSIÓN DEL ANÁLISIS")
print("="*80)
print("""
El preprocess_text() CONVIerte correctamente:
  - "Innovación" → "innovacion" (sin tilde)
  - "Innovation" → "innovation" (ya estaba sin tilde)

PERO siguen siendo DIFERENTES porque:
  - "innovacion" ≠ "innovation" (la 'c' vs 't')

Esto es CORRECTO para búsqueda léxica (n-gramas), pero los embeddings
multilingües DEBERÍAN capturar la similitud semántica entre:
  - "innovation" (inglés) 
  - "innovación" (español)

Si los resultados son diferentes, las posibles causas son:

1. **El modelo de embeddings no se está cargando** por falta de recursos,
   y el código está usando el fallback de búsqueda léxica (líneas 1349-1376).

2. **Los datos fueron indexados en un solo idioma** (mayoritariamente español
   o inglés), por lo que los embeddings no tienen representación cruzada.

3. **El modelo específico usado** no tiene buen soporte cross-lingual para
   estos términos específicos.

SOLUCIONES:
-----------
1. Verificar que embeddings no sea None (que el modelo cargó correctamente)
2. Aumentar el peso de embeddings (actualmente 85%) si el modelo funciona bien
3. Reducir o eliminar el peso de n-gramas (5%) para queries que parecen ser
   términos genéricos en inglés/español
4. Considerar traducción automática del query al idioma dominante de los datos
""")
