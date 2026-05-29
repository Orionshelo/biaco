"""
Test de búsqueda cross-lingual para diagnosticar diferencias entre
"Innovation" e "Innovación"
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import search_tenders, data, embeddings
import pandas as pd

def compare_searches(query1, query2):
    """Compara resultados de dos búsquedas"""
    print(f"\n{'='*80}")
    print(f"Comparando: '{query1}' vs '{query2}'")
    print(f"{'='*80}\n")
    
    # Buscar ambos términos
    results1 = search_tenders(query1, top_n=20)
    results2 = search_tenders(query2, top_n=20)
    
    print(f"Resultados para '{query1}': {len(results1)}")
    print(f"Resultados para '{query2}': {len(results2)}")
    
    # Comparar fuentes
    if not results1.empty and 'source' in results1.columns:
        sources1 = results1['source'].value_counts()
        print(f"\nFuentes para '{query1}':")
        for source, count in sources1.items():
            print(f"  - {source}: {count}")
    
    if not results2.empty and 'source' in results2.columns:
        sources2 = results2['source'].value_counts()
        print(f"\nFuentes para '{query2}':")
        for source, count in sources2.items():
            print(f"  - {source}: {count}")
    
    # Comparar títulos
    print(f"\n{'='*80}")
    print(f"Top 5 resultados para '{query1}':")
    print(f"{'='*80}")
    for idx, row in results1.head(5).iterrows():
        title = row.get('titulo', row.get('nombre_del_procedimiento', 'N/A'))
        source = row.get('source', 'N/A')
        sim = row.get('similarity', 0)
        print(f"{idx+1}. [{source}] {title[:80]}... (sim: {sim:.3f})")
    
    print(f"\n{'='*80}")
    print(f"Top 5 resultados para '{query2}':")
    print(f"{'='*80}")
    for idx, row in results2.head(5).iterrows():
        title = row.get('titulo', row.get('nombre_del_procedimiento', 'N/A'))
        source = row.get('source', 'N/A')
        sim = row.get('similarity', 0)
        print(f"{idx+1}. [{source}] {title[:80]}... (sim: {sim:.3f})")
    
    # Encontrar resultados únicos
    if not results1.empty and not results2.empty:
        # Crear identificadores únicos basados en título
        titles1 = set(results1.apply(lambda r: r.get('titulo', r.get('nombre_del_procedimiento', '')), axis=1))
        titles2 = set(results2.apply(lambda r: r.get('titulo', r.get('nombre_del_procedimiento', '')), axis=1))
        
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
            print(f"\nResultados únicos en '{query1}':")
            for title in list(only_in_1)[:3]:
                print(f"  - {title[:80]}")
        
        if only_in_2:
            print(f"\nResultados únicos en '{query2}':")
            for title in list(only_in_2)[:3]:
                print(f"  - {title[:80]}")

if __name__ == "__main__":
    print("Cargando datos...")
    if data.empty:
        print("ERROR: No hay datos cargados")
        sys.exit(1)
    
    print(f"Total de registros: {len(data)}")
    print(f"Embeddings disponibles: {embeddings is not None}")
    
    # Test principal
    compare_searches("Innovation", "Innovación")
    
    # Tests adicionales
    compare_searches("Productivity", "Productividad")
    compare_searches("Education", "Educación")
