"""
Test de búsqueda cross-lingual usando la API HTTP del servidor
"""
import requests
import json

def search_via_api(query):
    """Hace una búsqueda usando la API HTTP del servidor"""
    url = "http://localhost:7860/buscar"
    data = {
        "query": query,
        "top_n": 50
    }
    
    response = requests.post(url, json=data)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error en búsqueda: {response.status_code}")
        return None

def compare_searches(query1, query2):
    """Compara resultados de dos búsquedas"""
    print(f"\n{'='*80}")
    print(f"Comparando: '{query1}' vs '{query2}'")
    print(f"{'='*80}\n")
    
    # Buscar ambos términos
    results1 = search_via_api(query1)
    results2 = search_via_api(query2)
    
    if not results1 or not results2:
        print("Error al obtener resultados")
        return
    
    print(f"Resultados para '{query1}': {len(results1.get('results', []))}")
    print(f"Resultados para '{query2}': {len(results2.get('results', []))}")
    
    # Comparar fuentes
    sources1 = {}
    sources2 = {}
    
    for r in results1.get('results', []):
        source = r.get('source', 'unknown')
        sources1[source] = sources1.get(source, 0) + 1
    
    for r in results2.get('results', []):
        source = r.get('source', 'unknown')
        sources2[source] = sources2.get(source, 0) + 1
    
    print(f"\nFuentes para '{query1}':")
    for source, count in sorted(sources1.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {source}: {count}")
    
    print(f"\nFuentes para '{query2}':")
    for source, count in sorted(sources2.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {source}: {count}")
    
    # Comparar títulos
    print(f"\n{'='*80}")
    print(f"Top 5 resultados para '{query1}':")
    print(f"{'='*80}")
    for i, r in enumerate(results1.get('results', [])[:5], 1):
        title = r.get('titulo', r.get('nombre_del_procedimiento', 'N/A'))
        source = r.get('source', 'N/A')
        sim = r.get('similarity', 0)
        print(f"{i}. [{source}] {title[:80]}... (sim: {sim:.3f})")
    
    print(f"\n{'='*80}")
    print(f"Top 5 resultados para '{query2}':")
    print(f"{'='*80}")
    for i, r in enumerate(results2.get('results', [])[:5], 1):
        title = r.get('titulo', r.get('nombre_del_procedimiento', 'N/A'))
        source = r.get('source', 'N/A')
        sim = r.get('similarity', 0)
        print(f"{i}. [{source}] {title[:80]}... (sim: {sim:.3f})")
    
    # Encontrar resultados únicos
    titles1 = set(r.get('titulo', r.get('nombre_del_procedimiento', '')) for r in results1.get('results', []))
    titles2 = set(r.get('titulo', r.get('nombre_del_procedimiento', '')) for r in results2.get('results', []))
    
    only_in_1 = titles1 - titles2
    only_in_2 = titles2 - titles1
    in_both = titles1 & titles2
    
    print(f"\n{'='*80}")
    print(f"Análisis de solapamiento:")
    print(f"{'='*80}")
    print(f"Resultados en ambos: {len(in_both)}")
    print(f"Solo en '{query1}': {len(only_in_1)}")
    print(f"Solo en '{query2}': {len(only_in_2)}")
    
    if only_in_1:
        print(f"\nResultados únicos en '{query1}' (primeros 3):")
        for title in list(only_in_1)[:3]:
            print(f"  - {title[:80]}")
    
    if only_in_2:
        print(f"\nResultados únicos en '{query2}' (primeros 3):")
        for title in list(only_in_2)[:3]:
            print(f"  - {title[:80]}")

if __name__ == "__main__":
    print("Probando búsqueda cross-lingual vía API HTTP...")
    print("Asegúrate de que el servidor esté corriendo en http://localhost:7860\n")
    
    # Test principal
    compare_searches("Innovation", "Innovación")
    
    # Tests adicionales
    compare_searches("Productivity", "Productividad")
    compare_searches("Education", "Educación")
