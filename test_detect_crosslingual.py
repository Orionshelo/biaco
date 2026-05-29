"""
Test unitario para la función _detect_crosslingual_query sin cargar el modelo completo.
"""
import re

def _detect_crosslingual_query(query):
    """Detecta si un query parece ser un término que tiene equivalente cross-lingual."""
    crosslingual_terms = {
        'innovation': ['innovación', 'innovacion'],
        'productivity': ['productividad'],
        'education': ['educación', 'educacion'],
        'technology': ['tecnología', 'tecnologia'],
        'development': ['desarrollo'],
        'research': ['investigación', 'investigacion'],
        'training': ['capacitación', 'capacitacion', 'entrenamiento'],
        'consulting': ['consultoría', 'consultoria'],
        'management': ['gestión', 'gestion', 'administración', 'administracion'],
        'digital': ['digital'],
        'marketing': ['marketing'],
        'logistics': ['logística', 'logistica'],
        'entrepreneurship': ['emprendimiento'],
        'leadership': ['liderazgo'],
        'strategy': ['estrategia'],
        'internationalization': ['internacionalización', 'internacionalizacion'],
        'sustainability': ['sostenibilidad', 'sustentabilidad'],
        'competitiveness': ['competitividad'],
        'infrastructure': ['infraestructura'],
        'investment': ['inversión', 'inversion'],
        'financing': ['financiación', 'financiamento', 'financiamiento'],
        'procurement': ['adquisiciones', 'compras', 'licitación', 'licitacion'],
        'tender': ['licitación', 'licitacion', 'convocatoria'],
        'grant': ['subvención', 'subvencion', 'beca', 'ayuda'],
        'funding': ['financiación', 'financiamento', 'fondos'],
    }
    
    query_lower = query.lower().strip()
    
    for en_term, es_equivalents in crosslingual_terms.items():
        if query_lower == en_term or query_lower in es_equivalents:
            return True
        if re.search(r'\b' + re.escape(en_term) + r'\b', query_lower):
            return True
        for es_term in es_equivalents:
            if re.search(r'\b' + re.escape(es_term) + r'\b', query_lower):
                return True
    
    return False


print("="*80)
print("TEST DE detección CROSS-LINGUAL")
print("="*80)

test_cases = [
    ("innovation", True),
    ("Innovación", True),
    ("INNOVATION", True),
    ("innovacion", True),
    ("Productivity", True),
    ("Productividad", True),
    ("Education", True),
    ("Educación", True),
    ("convocatoria abierta", False),
    ("licitaciones públicas", False),
    ("ayudas para empresas", False),
    ("research and development", True),  # Contiene "research"
    ("innovación tecnológica", True),  # Contiene "innovación" y "tecnológica"
]

all_passed = True
for query, expected in test_cases:
    result = _detect_crosslingual_query(query)
    status = "✓ PASS" if result == expected else "✗ FAIL"
    if result != expected:
        all_passed = False
    print(f"{status}: '{query}' → {result} (esperado: {expected})")

print("\n" + "="*80)
if all_passed:
    print("TODOS LOS TESTS PASARON ✓")
else:
    print("ALGUNOS TESTS FALLARON ✗")
print("="*80)
