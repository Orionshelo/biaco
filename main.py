 
import pandas as pd
import os
import re
import tempfile
import threading
import unicodedata
import uuid
import json
import time
import numpy as np
import requests
import xml.etree.ElementTree as ET
from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for, send_file, session
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime, timedelta
from bs4 import BeautifulSoup
from urllib.parse import urljoin

load_dotenv()

EXPORT_DIR = os.environ.get('BIACO_EXPORT_DIR', tempfile.gettempdir())
IS_HUGGINGFACE_SPACE = bool(os.environ.get("SPACE_ID") or os.environ.get("HF_SPACE_ID"))
CACHE_DIR = os.environ.get(
    'BIACO_CACHE_DIR',
    '/data/biaco_cache' if os.path.isdir('/data') else os.path.join(tempfile.gettempdir(), 'biaco_cache'),
)
EMBEDDING_MODEL = os.environ.get(
    'BIACO_EMBEDDING_MODEL',
    'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2' if IS_HUGGINGFACE_SPACE else 'BAAI/bge-m3',
)
EMBEDDING_BATCH_SIZE = int(os.environ.get('BIACO_EMBED_BATCH_SIZE', 24 if IS_HUGGINGFACE_SPACE else 64))
SECOP_MAX_RECORDS = int(os.environ.get('BIACO_SECOP_MAX_RECORDS', 500 if IS_HUGGINGFACE_SPACE else 5000000))
SECOP_BOGOTA_ONLY = os.environ.get('BIACO_SECOP_BOGOTA_ONLY', '1') == '1'
INNOVAMOS_MAX_RECORDS = int(os.environ.get('BIACO_INNOVAMOS_MAX_RECORDS', 120 if IS_HUGGINGFACE_SPACE else 500))
INDEX_CACHE_VERSION = 2

os.makedirs(CACHE_DIR, exist_ok=True)

_CACHE_SLUG = re.sub(r'[^a-zA-Z0-9_.-]+', '_', EMBEDDING_MODEL)
INDEX_DATA_PATH = os.path.join(CACHE_DIR, f'{_CACHE_SLUG}_data.pkl')
INDEX_EMBEDDINGS_PATH = os.path.join(CACHE_DIR, f'{_CACHE_SLUG}_embeddings.npy')
INDEX_META_PATH = os.path.join(CACHE_DIR, f'{_CACHE_SLUG}_meta.json')

# --- Configuración Groq LLM ---
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

def _get_groq_key():
    candidates = [
        "GROQ_API_KEY",
        "GROQ_KEY",
        "HF_GROQ_API_KEY",
    ]
    for env_name in candidates:
        raw = os.environ.get(env_name, "")
        key = str(raw).strip().strip('"').strip("'")
        if key and not key.lower().startswith("your_"):
            return key
    return ""

def groq_disponible():
    return bool(_get_groq_key())

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "biaco-dev-secret-key-change-in-production")

# Almacenamiento server-side para resultados de búsqueda (evita límite de 4KB de cookies)
_resultados_cache = {}

API_SECOP_URL = "https://www.datos.gov.co/resource/p6dx-8zbt.json"

GRANTS_API_URL = "https://api.grants.gov/v1/api/search"

INNOVAMOS_URL = "https://www.innovamos.gov.co/"
PNUD_URL = "https://procurement-notices.undp.org/"
CCB_BASE_URL = "https://portaldecontratacion.ccb.org.co"
CCB_LIST_URL = f"{CCB_BASE_URL}/negociaciones_publicas/listado/negociaciones/publicas"
IADB_BEO_URL = "https://beo-procurement.iadb.org/"
IADB_BEO_API_VIEW = f"{IADB_BEO_URL}en/views/activeOpportunities/view"
IADB_BEO_API_FILTERS_COUNTRIES = f"{IADB_BEO_URL}en/filters/countries"
IADB_BEO_API_FILTERS_SECTORS = f"{IADB_BEO_URL}en/filters/sectors"
IADB_BEO_OPPORTUNITY_URL = f"{IADB_BEO_URL}en/beo-active-opportunities/{'{nid}'}/reoi"
IADB_BEO_DOCUMENT_URL = "https://www.iadb.org/document.cfm?id={doc_id}"
IADB_BEO_PROJECT_URL = "https://www.iadb.org/en/project/{op_num}"
BID_FOR_AMERICAS_URL = "https://bidfortheamericas.connectamericas.com/en"
WB_GEPROCURE_URL = "https://wbgeprocure-rfxnow.worldbank.org/rfxnow/public/advertisement/index.html"
UKRI_OPPORTUNITIES_URL = "https://www.ukri.org/opportunity/"
CAF_CALLS_URL = "https://www.caf.com/en/work-with-us/calls/"
BANCA_OPORTUNIDADES_URL = "https://www.bancadelasoportunidades.gov.co/es/convocatorias"

SCRAPER_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'es-CO,es;q=0.9,en;q=0.8',
}

# Rango dinamico: ultimos 30 dias desde hoy
def _get_date_range():
    end = datetime.now()
    start = end - timedelta(days=30)
    return start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d')

DATA_REFRESH_HOUR = int(os.environ.get('BIACO_REFRESH_HOUR', 3))  # Hora de actualización diaria (default 3 AM)

# Fuentes activas (estables) visibles en filtros y usadas para la carga diaria.
ACTIVE_SOURCES = [
    {"key": "secop", "label": "SECOP"},
    {"key": "grantsgov", "label": "Grants.gov"},
    {"key": "pnud", "label": "PNUD"},
    {"key": "ccb", "label": "CCB"},
    {"key": "iadb_beo", "label": "BID BEO"},
    {"key": "worldbank", "label": "World Bank"},
    {"key": "ukri", "label": "UKRI"},
    {"key": "banca_oportunidades", "label": "Banca de las Oportunidades"},
    {"key": "bidfortheamericas", "label": "Bid for the Americas"},
    {"key": "caf", "label": "CAF"},
]


def format_price(price):
    try:
        price_float = float(price)
        formatted_price = f"${price_float:,.2f}".replace(",", ".")
        return formatted_price
    except (ValueError, TypeError):
        return price


def preprocess_text(text):
    if pd.isna(text):
        return ''
    text = str(text).lower()
    text = unicodedata.normalize('NFD', text)
    text = ''.join([c for c in text if unicodedata.category(c) != 'Mn'])
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def sanitize_filename(query):
    return re.sub(r'\W+', '_', query)


# --- N-gramas para mejorar relevancia de búsqueda ---
_STOPWORDS_ES = frozenset(
    'de la el en los las del un una al y o por con su sus se que para es lo no'
    ' mas sin como pero a e u le da ha ser ir entre sobre todo hasta desde muy'
    ' ya tan ni son fue nos les este esta estos estas aquel aquella esos esas'
    ' cual cuales donde cuando quien quienes otro otra otros otras cada uno'
    ' dos tres hay sido estar ser tener hacer poder decir este esa ese'.split()
)


# Taxonomía de palabras clave para priorizar convocatorias en líneas estratégicas.
_CATEGORY_KEYWORDS = {
    "internacionalizacion": [
        "internacionalizacion empresarial",
        "acceso a mercados internacionales",
        "exportaciones e importaciones",
        "cooperacion internacional",
        "fomento a la inversion extranjera",
        "competitividad internacional",
        "escalamiento internacional de empresas",
    ],
    "transformacion_digital": [
        "digitalizacion de procesos",
        "gobierno digital",
        "estrategia digital",
        "inteligencia artificial",
        "innovacion digital",
        "automatizacion de procesos",
        "adopcion tecnologica",
        "big data",
        "analitica de datos",
        "ciencia de datos",
        "apropiacion tecnologica",
    ],
    "marketing": [
        "estrategias de marketing",
        "posicionamiento de marca",
        "marketing digital",
        "investigacion de mercados",
        "analisis de mercado",
        "experiencia del cliente",
        "segmentacion de mercados",
        "comportamiento del consumidor",
        "inteligencia de mercados",
    ],
    "logistica": [
        "gestion de la cadena de suministro",
        "transporte y distribucion",
        "optimizacion logistica",
        "infraestructura logistica",
        "comercio y distribucion",
        "supply chain management",
        "logistica inversa",
        "economia circular y logistica",
    ],
    "emprendimiento": [
        "apoyo a emprendedores",
        "incubadoras y aceleradoras",
        "fomento empresarial",
        "innovacion y emprendimiento",
        "financiamiento a startups",
        "desarrollo de negocios",
        "mentoria empresarial",
        "capacidades empresariales",
        "modelos de negocio",
        "validacion de mercado",
        "escalamiento empresarial",
    ],
    "liderazgo_y_estrategia": [
        "liderazgo",
        "estrategia",
        "pensamiento estrategico",
        "liderazgo organizacional",
        "planeacion estrategica",
        "habilidades socioemocionales",
        "formalizacion empresarial",
        "habilidades blandas",
        "alta gerencia",
        "gestion del cambio",
        "gestion de la innovacion",
        "cultura organizacional",
        "empleabilidad",
    ],
}


def _normalize_text(text):
    """Normaliza texto para comparación robusta de frases (minúsculas, sin tildes)."""
    return preprocess_text(text)


def _build_category_keywords_normalized():
    """Normaliza la taxonomía una sola vez para comparaciones eficientes."""
    normalized = {}
    for category, phrases in _CATEGORY_KEYWORDS.items():
        normalized[category] = [_normalize_text(p) for p in phrases]
    return normalized


_CATEGORY_KEYWORDS_NORM = _build_category_keywords_normalized()


def _detect_query_categories(query_text):
    """Detecta categorías activas a partir de coincidencias de frases en el query."""
    q = _normalize_text(query_text)
    active = set()
    for category, phrases in _CATEGORY_KEYWORDS_NORM.items():
        if any(phrase in q for phrase in phrases):
            active.add(category)
    return active


def _keyword_category_score(doc_text, active_categories):
    """Score por cobertura de palabras clave priorizadas.
    Da mayor peso a categorías detectadas en el query, sin excluir las demás."""
    if not doc_text:
        return 0.0

    text = _normalize_text(doc_text)
    score = 0.0
    for category, phrases in _CATEGORY_KEYWORDS_NORM.items():
        matches = 0
        for phrase in phrases:
            if phrase and phrase in text:
                matches += 1
        if matches == 0:
            continue
        coverage = matches / max(len(phrases), 1)
        category_weight = 1.6 if category in active_categories else 1.0
        score += coverage * category_weight

    # Escalar score al rango [0, 1] para combinarlo con otras señales.
    return min(score, 1.0)


def _generate_ngrams(text, ns=(1, 2, 3)):
    """Genera conjuntos de n-gramas de palabras a partir de texto preprocesado.
    Incluye unigramas, bigramas y trigramas. Excluye stopwords para unigramas."""
    words = preprocess_text(text).split()
    ngrams = set()
    for n in ns:
        if n == 1:
            ngrams.update(w for w in words if w not in _STOPWORDS_ES and len(w) > 2)
        else:
            for i in range(len(words) - n + 1):
                ngram = ' '.join(words[i:i + n])
                ngrams.add(ngram)
    return ngrams


def _ngram_similarity(query_ngrams, doc_ngrams):
    """Calcula similitud Jaccard entre conjuntos de n-gramas."""
    if not query_ngrams or not doc_ngrams:
        return 0.0
    intersection = query_ngrams & doc_ngrams
    union = query_ngrams | doc_ngrams
    return len(intersection) / len(union) if union else 0.0


def _ngram_overlap_ratio(query_ngrams, doc_ngrams):
    """Calcula qué fracción de los n-gramas del query aparecen en el documento.
    Más útil que Jaccard cuando el documento es mucho más largo que el query."""
    if not query_ngrams:
        return 0.0
    intersection = query_ngrams & doc_ngrams
    return len(intersection) / len(query_ngrams)


def _build_source_dataframe(records, source_name):
    """Construye DataFrame estandar para una fuente externa de convocatorias."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df['processed_text'] = df.apply(
        lambda row: preprocess_text(
            f"{row.get('titulo', '')} {row.get('descripcion', '')} {row.get('entidad', '')} {row.get('tipo', '')}"
        ),
        axis=1,
    )
    df['embedding_text'] = df.apply(
        lambda row: re.sub(
            r'\s+',
            ' ',
            f"{row.get('titulo', '')} {row.get('descripcion', '')} {row.get('entidad', '')} {row.get('tipo', '')}".lower().strip(),
        ),
        axis=1,
    )
    df['source'] = source_name
    return df


def _extract_records_from_links(base_url, html_text, entidad, min_title_len=18, max_records=180):
    """Extrae posibles convocatorias desde enlaces de una pagina HTML con filtros heurísticos."""
    soup = BeautifulSoup(html_text, 'html.parser')
    records = []
    seen = set()

    include_terms = [
        'opportunit', 'procurement', 'tender', 'bid', 'bidding', 'rfx', 'rfp', 'rfq', 'eo i',
        'notice', 'call', 'convocatoria', 'licitacion', 'subasta', 'competition', 'funding',
        'grant', 'proposal', 'supplier', 'adjudic', 'consult', 'expression of interest',
    ]
    exclude_terms = ['login', 'register', 'cookie', 'privacy', 'terms', 'contact', 'faq', 'about']

    for a in soup.find_all('a', href=True):
        title = a.get_text(' ', strip=True)
        href = (a.get('href') or '').strip()
        if not href or href.startswith('#') or href.lower().startswith('javascript:'):
            continue
        if len(title) < min_title_len:
            continue

        full_url = urljoin(base_url, href)
        key = full_url.lower()
        if key in seen:
            continue

        haystack = f"{title} {full_url}".lower()
        if any(term in haystack for term in exclude_terms):
            continue
        if not any(term in haystack for term in include_terms):
            continue

        # Intentar capturar contexto cercano del enlace para enriquecer la descripcion.
        container = a.find_parent(['article', 'li', 'div', 'tr'])
        context = container.get_text(' ', strip=True) if container else title
        context = re.sub(r'\s+', ' ', context)
        if len(context) > 420:
            context = context[:420] + '...'

        seen.add(key)
        records.append({
            'titulo': title,
            'descripcion': context,
            'entidad': entidad,
            'url': full_url,
            'estado': 'Abierta',
        })
        if len(records) >= max_records:
            break

    return records


def scrape_generic_source(base_url, source_name, entidad, min_title_len=18, max_records=180):
    """Scraper generico para portales de oportunidades con estructura HTML variable."""
    try:
        print(f"  Conectando a {entidad}...")
        resp = requests.get(base_url, headers=SCRAPER_HEADERS, timeout=30)
        if resp.status_code != 200:
            print(f"  Error en {source_name}: HTTP {resp.status_code}")
            return pd.DataFrame()

        records = _extract_records_from_links(
            base_url=base_url,
            html_text=resp.text,
            entidad=entidad,
            min_title_len=min_title_len,
            max_records=max_records,
        )
        if not records:
            print(f"  {source_name}: no se detectaron convocatorias (posible sitio dinamico con JavaScript).")
            return pd.DataFrame()

        df = _build_source_dataframe(records, source_name)
        print(f"  {source_name}: {len(df)} oportunidades detectadas.")
        return df
    except Exception as e:
        print(f"  Error scraping {source_name}: {e}")
        return pd.DataFrame()


def download_secop_data(start_date=None, end_date=None, max_records=1000):
    if start_date is None or end_date is None:
        start_date, end_date = _get_date_range()
    all_data = []
    limit = min(5000, max_records)
    offset = 0
    where_clause = f"fecha_de_ultima_publicaci >= '{start_date}' AND fecha_de_ultima_publicaci <= '{end_date}'"
    if SECOP_BOGOTA_ONLY:
        where_clause = f"departamento_entidad = 'Distrito Capital de Bogotá' AND {where_clause}"
    while True:
        params = {
            '$limit': limit,
            '$offset': offset,
            '$where': where_clause,
            '$order': 'fecha_de_ultima_publicaci ASC'
        }
        try:
            response = requests.get(API_SECOP_URL, params=params, timeout=30)
        except requests.exceptions.Timeout:
            print(f"Timeout en SECOP (offset={offset}), continuando...")
            break
        except requests.exceptions.RequestException as e:
            print(f"Error de conexión SECOP: {e}")
            break
        if response.status_code == 200:
            batch = response.json()
            if not batch:
                break
            all_data.extend(batch)
            print(f"  SECOP: {len(all_data)} registros descargados...")
            if len(all_data) >= max_records:
                all_data = all_data[:max_records]
                break
            if len(batch) < limit:
                break
            offset += limit
        else:
            print(f"Error en la API Secop: {response.status_code}")
            break
    df = pd.DataFrame(all_data)
    if not df.empty:
        df['fecha_de_ultima_publicaci'] = pd.to_datetime(df['fecha_de_ultima_publicaci'], errors='coerce')

        # Excluir contratos de prestación de servicios para personas naturales
        _pn_pattern = r'prestaci[oó]n\s+de\s+servicios.*persona\s+natural|persona\s+natural.*prestaci[oó]n\s+de\s+servicios|contrataci[oó]n\s+directa.*persona\s+natural'
        texto_completo = df.apply(
            lambda row: f"{row.get('nombre_del_procedimiento', '')} {row.get('descripci_n_del_procedimiento', '')}".lower(), axis=1)
        mask_pn = texto_completo.str.contains(_pn_pattern, na=False, regex=True)
        excluidos_pn = mask_pn.sum()
        if excluidos_pn > 0:
            print(f"  SECOP: Excluidos {excluidos_pn} contratos de prestación de servicios persona natural.")
        df = df[~mask_pn]

        # Excluir contratos de infraestructura / obra pública
        _infra_pattern = (
            r'infraestructura|obra\s+(p[uú]blica|civil)|construcci[oó]n\s+(de\s+)?(v[ií]a|puente|edifici|alcantarillad|acueducto|paviment)'
            r'|mantenimiento\s+(vial|de\s+v[ií]as)|pavimentaci[oó]n|adoquin|alcantarillad|acueducto'
            r'|interventor[ií]a\s+de\s+obra|se[nñ]alizaci[oó]n\s+vial|demolici[oó]n'
        )
        texto_completo2 = df.apply(
            lambda row: f"{row.get('nombre_del_procedimiento', '')} {row.get('descripci_n_del_procedimiento', '')}".lower(), axis=1)
        mask_infra = texto_completo2.str.contains(_infra_pattern, na=False, regex=True)
        excluidos_infra = mask_infra.sum()
        if excluidos_infra > 0:
            print(f"  SECOP: Excluidos {excluidos_infra} contratos de infraestructura / obra pública.")
        df = df[~mask_infra]

        df['processed_text'] = df.apply(
            lambda row: preprocess_text(
                f"{row.get('nombre_del_procedimiento', '')} {row.get('descripci_n_del_procedimiento', '')} {row.get('entidad', '')}"), axis=1)
        # Texto natural para embeddings (BGE-M3 funciona mejor sin eliminar acentos/puntuación)
        df['embedding_text'] = df.apply(
            lambda row: re.sub(r'\s+', ' ',
                f"{row.get('nombre_del_procedimiento', '')} {row.get('descripci_n_del_procedimiento', '')} {row.get('entidad', '')}".lower().strip()),
            axis=1)
        df['source'] = 'secop'
        # Usar la descripción completa como título (nombre_del_procedimiento suele truncarse en SECOP)
        if 'descripci_n_del_procedimiento' in df.columns and 'nombre_del_procedimiento' in df.columns:
            desc_ok = (
                df['descripci_n_del_procedimiento'].notna()
                & (df['descripci_n_del_procedimiento'].astype(str) != 'nan')
                & (df['descripci_n_del_procedimiento'].astype(str).str.strip().str.len() > 0)
            )
            df.loc[desc_ok, 'nombre_del_procedimiento'] = df.loc[desc_ok, 'descripci_n_del_procedimiento']
        # Extraer URL del proceso desde el campo urlproceso (dict con key 'url')
        df['url'] = df['urlproceso'].apply(
            lambda x: x.get('url', '') if isinstance(x, dict) else (str(x) if pd.notna(x) else '')
        ) if 'urlproceso' in df.columns else ''
    return df


def download_grantsgov_data():
    """Descarga oportunidades de Grants.gov usando el endpoint CSV público."""
    csv_url = 'https://apply07.grants.gov/grantsws/rest/opportunities/search/csv/download'
    try:
        print("  Conectando a Grants.gov CSV endpoint...")
        response = requests.get(csv_url, timeout=30)
        if response.status_code == 200:
            import io
            df = pd.read_csv(io.StringIO(response.text))
            if not df.empty:
                # Mapear columnas del CSV a formato esperado
                column_mapping = {
                    'OPPORTUNITY NUMBER': 'opportunityNumber',
                    'OPPORTUNITY TITLE': 'title',
                    'AGENCY NAME': 'agencyName',
                    'ESTIMATED FUNDING': 'estimatedFunding',
                    'ESTIMATED POST DATE': 'postDate',
                    'ESTIMATED APPLICATION DUE DATE': 'closeDate',
                    'POSTED DATE': 'postedDate',
                    'OPPORTUNITY STATUS': 'opportunityStatus',
                    'GRANTOR CONTACT': 'description'
                }
                df = df.rename(columns=column_mapping)
                
                # Extraer opportunityId de la columna OPPORTUNITY NUMBER (formato: =HYPERLINK("url","ID"))
                if 'opportunityNumber' in df.columns:
                    df['opportunityId'] = df['opportunityNumber'].apply(
                        lambda x: str(x).split(',')[1].strip('")') if pd.notna(x) and 'HYPERLINK' in str(x) else x
                    )
                
                # Construir URL de la convocatoria
                if 'opportunityId' in df.columns:
                    df['url'] = df['opportunityId'].apply(
                        lambda x: f"https://www.grants.gov/search-results-detail/{x}" if pd.notna(x) else ''
                    )
                
                # Generar texto procesado y de embedding
                df['processed_text'] = df.apply(
                    lambda row: preprocess_text(' '.join(str(row.get(col, '')) for col in ['title', 'agencyName', 'description'] if col in df.columns and pd.notna(row.get(col)))),
                    axis=1
                )
                df['embedding_text'] = df.apply(
                    lambda row: ' '.join(str(row.get(col, '')) for col in ['title', 'agencyName', 'description'] if col in df.columns and pd.notna(row.get(col))).lower().strip(),
                    axis=1
                )
                df['source'] = 'grantsgov'
                
                print(f"  grantsgov: {len(df)} oportunidades descargadas.")
                return df
            else:
                print("  grantsgov: CSV vacío.")
                return pd.DataFrame()
        else:
            print(f"  Error en Grants.gov CSV: {response.status_code}")
            return pd.DataFrame()
    except Exception as e:
        print(f"  Error descargando Grants.gov: {e}")
        return pd.DataFrame()


def scrape_innovamos():
    """Scrapea convocatorias abiertas desde la API de innovamos.gov.co."""
    def _build_innovamos_url(item):
        friendly = str(item.get('friendlyName') or '').strip().strip('/')
        content_id = item.get('contentID')
        if friendly:
            # Muchos registros funcionan mejor cuando el slug incluye el contentID al final.
            if content_id and not re.search(r'-\d+$', friendly):
                friendly = f"{friendly}-{content_id}"
            return f"https://www.innovamos.gov.co/instrumentos/{friendly}"
        return ''

    try:
        print("  Conectando a API de Innovamos...")
        api_url = f"{INNOVAMOS_URL}api/v1/contents/"
        records = []
        page = 1
        page_size = 100

        while True:
            api_headers = {**SCRAPER_HEADERS, 'Accept': 'application/json'}
            resp = requests.get(api_url, params={'page': page, 'pageSize': page_size},
                                headers=api_headers, timeout=30)
            if resp.status_code != 200:
                print(f"  Error en Innovamos API: HTTP {resp.status_code}")
                break

            data = resp.json()
            results = data.get('results', [])
            meta = data.get('meta', {})

            for item in results:
                days_left = item.get('daysLeft')
                if days_left is not None and days_left > 0 and item.get('name'):
                    raw_benefits = item.get('benefits') or ''
                    raw_orgs = item.get('organizations') or ''
                    benefits = raw_benefits if isinstance(raw_benefits, str) else ', '.join(b.get('name', '') if isinstance(b, dict) else str(b) for b in raw_benefits)
                    orgs = raw_orgs if isinstance(raw_orgs, str) else ', '.join(o.get('name', '') if isinstance(o, dict) else str(o) for o in raw_orgs)
                    detail_url = _build_innovamos_url(item)
                    external_url = str(item.get('embedURL') or '').strip()
                    records.append({
                        'titulo': item.get('name', ''),
                        'descripcion': (item.get('metaDescription') or '').strip(),
                        'etiqueta': benefits,
                        'entidad': orgs,
                        'fecha': item.get('startingDate', ''),
                        'fecha_cierre': item.get('closingDate', ''),
                        'url': INNOVAMOS_URL,
                        'url_detalle': detail_url,
                        'url_externa': external_url,
                        'content_id': item.get('contentID'),
                        'estado': 'Abierta',
                    })
                    if len(records) >= INNOVAMOS_MAX_RECORDS:
                        break

            print(f"  Innovamos: página {page}, {len(results)} items procesados, {len(records)} activas...")

            if len(records) >= INNOVAMOS_MAX_RECORDS:
                print(f"  Innovamos: límite aplicado ({INNOVAMOS_MAX_RECORDS} registros).")
                break

            if not meta.get('hasNextPage', False):
                break
            page += 1

        if not records:
            print("  Innovamos: No se encontraron convocatorias activas.")
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df['processed_text'] = df.apply(
            lambda row: preprocess_text(
                f"{row.get('titulo', '')} {row.get('descripcion', '')} {row.get('etiqueta', '')} {row.get('entidad', '')}"),
            axis=1
        )
        df['embedding_text'] = df.apply(
            lambda row: re.sub(r'\s+', ' ',
                f"{row.get('titulo', '')} {row.get('descripcion', '')} {row.get('etiqueta', '')} {row.get('entidad', '')}".lower().strip()),
            axis=1
        )
        df['source'] = 'innovamos'
        print(f"  Innovamos: {len(df)} convocatorias activas encontradas.")
        return df
    except Exception as e:
        print(f"  Error scraping Innovamos: {e}")
        return pd.DataFrame()


def scrape_pnud():
    """Scrapea ofertas abiertas del PNUD Colombia desde procurement-notices.undp.org."""
    try:
        print("  Conectando a PNUD procurement notices...")
        pnud_url = "https://procurement-notices.undp.org/"
        resp = requests.get(pnud_url, headers=SCRAPER_HEADERS, timeout=30)
        if resp.status_code != 200:
            print(f"  Error PNUD: HTTP {resp.status_code}")
            return pd.DataFrame()

        soup = BeautifulSoup(resp.text, 'html.parser')
        records = []

        for link in soup.find_all('a', href=True):
            text = link.get_text()
            if 'COLOMBIA' not in text:
                continue

            href = link.get('href', '')
            if not href.startswith('http'):
                href = f"https://procurement-notices.undp.org/{href}"

            # Parse structured fields from the link text
            titulo = ''
            referencia = ''
            proceso = ''
            deadline = ''
            posted = ''

            parts = text.split('Title')
            if len(parts) > 1:
                rest = parts[1]
                # Extract title (between Title and Ref No)
                ref_split = rest.split('Ref No')
                titulo = ref_split[0].strip()
                if len(ref_split) > 1:
                    rest2 = ref_split[1]
                    # Extract ref (between Ref No and UNDP Office/Country)
                    office_split = rest2.split('UNDP Office/Country')
                    referencia = office_split[0].strip()
                    if len(office_split) > 1:
                        rest3 = office_split[1]
                        proc_split = rest3.split('Process')
                        if len(proc_split) > 1:
                            rest4 = proc_split[1]
                            dead_split = rest4.split('Deadline')
                            proceso = dead_split[0].strip()
                            if len(dead_split) > 1:
                                rest5 = dead_split[1]
                                post_split = rest5.split('Posted')
                                deadline = post_split[0].strip()
                                if len(post_split) > 1:
                                    posted = post_split[1].strip()

            if titulo:
                records.append({
                    'titulo': titulo,
                    'tipo': proceso,
                    'entidad': 'PNUD Colombia',
                    'referencia': referencia,
                    'fecha': posted,
                    'fecha_cierre': deadline,
                    'url': href,
                    'estado': 'Abierta',
                })

        if not records:
            print("  PNUD: No se encontraron ofertas para Colombia.")
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df['processed_text'] = df.apply(
            lambda row: preprocess_text(f"{row.get('titulo', '')} {row.get('tipo', '')} {row.get('entidad', '')}"),
            axis=1
        )
        df['embedding_text'] = df.apply(
            lambda row: re.sub(r'\s+', ' ',
                f"{row.get('titulo', '')} {row.get('tipo', '')} {row.get('entidad', '')}".lower().strip()),
            axis=1
        )
        df['source'] = 'pnud'
        print(f"  PNUD: {len(df)} ofertas Colombia encontradas.")
        return df
    except Exception as e:
        print(f"  Error scraping PNUD: {e}")
        return pd.DataFrame()


def scrape_ccb():
    """Scrapea convocatorias desde el Portal de Contratacion de la CCB."""
    all_records = []

    for page in range(1, 5):
        try:
            url = f"{CCB_LIST_URL}?page={page}" if page > 1 else CCB_LIST_URL
            print(f"  CCB: Cargando pagina {page}...")
            resp = requests.get(url, headers=SCRAPER_HEADERS, timeout=30)

            if resp.status_code != 200:
                print(f"  Error en CCB pagina {page}: HTTP {resp.status_code}")
                continue

            soup = BeautifulSoup(resp.text, 'html.parser')

            for table in soup.find_all('table'):
                rows = table.find_all('tr')
                for row in rows:
                    cells = row.find_all('td')
                    if len(cells) < 3:
                        continue

                    referencia = cells[0].get_text(strip=True)
                    titulo = cells[1].get_text(strip=True)
                    tipo = cells[2].get_text(strip=True) if len(cells) > 2 else ''
                    fecha = cells[3].get_text(strip=True) if len(cells) > 3 else ''

                    data_id = row.get('data-id', '')
                    url_link = ''
                    for cell in cells:
                        a_tag = cell.find('a', href=True)
                        if a_tag:
                            url_link = a_tag['href']
                            if not url_link.startswith('http'):
                                url_link = f"{CCB_BASE_URL}{url_link}"
                            break

                    if not url_link:
                        url_link = f"{CCB_LIST_URL}?page={page}"

                    if titulo and not titulo.startswith('OBJETO'):
                        all_records.append({
                            'titulo': titulo,
                            'referencia': referencia,
                            'tipo': tipo,
                            'fecha': fecha,
                            'url': url_link,
                            'entidad': 'Cámara de Comercio de Bogotá',
                            'estado': 'Abierta',
                        })
        except Exception as e:
            print(f"  Error scraping CCB página {page}: {e}")
            continue

    if not all_records:
        print("  CCB: No se encontraron negociaciones (el sitio puede requerir JavaScript).")
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    df['processed_text'] = df.apply(
        lambda row: preprocess_text(f"{row.get('titulo', '')} {row.get('tipo', '')} {row.get('entidad', '')}"),
        axis=1
    )
    df['embedding_text'] = df.apply(
        lambda row: re.sub(r'\s+', ' ',
            f"{row.get('titulo', '')} {row.get('tipo', '')} {row.get('entidad', '')}".lower().strip()),
        axis=1
    )
    df['source'] = 'ccb'
    print(f"  CCB: {len(df)} convocatorias encontradas.")
    return df


def fetch_iadb_beo():
    """Obtiene oportunidades activas desde la API REST de BID BEO Procurement."""
    try:
        import cloudscraper
        print("  Conectando a BID BEO Procurement (API REST)...")
        scraper = cloudscraper.create_scraper()
        headers = {**SCRAPER_HEADERS, 'X-Requested-With': 'XMLHttpRequest'}
        all_records = []
        page = 1
        total_pages = 1

        while page <= total_pages:
            params = {'page': page}
            resp = scraper.get(IADB_BEO_API_VIEW, headers=headers, params=params, timeout=30)
            if resp.status_code != 200:
                print(f"  Error en iadb_beo: HTTP {resp.status_code}")
                break

            data = resp.json()
            if data.get('status') != 200:
                print(f"  iadb_beo API status: {data.get('status')}")
                break

            paginator = data.get('paginator', {})
            total_pages = paginator.get('lastPage', 1)

            for item in data.get('response', []):
                nid = str(item.get('nid', ''))
                ref = item.get('field_procurement_process_number_value', '')
                titulo = item.get('field_title_of_consultancy_value', '')
                deadline_raw = item.get('field_oei_deadline_date_extended_value', '') or item.get('field_deadline_date_value', '')
                pub_date = item.get('field_publication_date_value', '')
                country = item.get('country_name', '')
                sector = item.get('sector_name', '')
                project = item.get('field_project_name_value', '')
                op_number = item.get('field_operation_number_value', '')
                doc_id = item.get('field_document_id_value', '')
                doc_type = str(item.get('field_document_type_target_id', ''))
                financing = item.get('field_financing_atn_value', '')

                if doc_type == '13':
                    tipo = 'REOI (Actualizacion)'
                elif doc_type == '14':
                    continue
                else:
                    tipo = 'REOI'

                title_clean = ' '.join(titulo.split()) if titulo else ref
                descripcion_parts = [
                    f"Referencia: {ref}",
                    f"Pais: {country}",
                    f"Sector: {sector}",
                ]
                if project:
                    descripcion_parts.append(f"Proyecto: {project}")
                if op_number:
                    descripcion_parts.append(f"Operacion: {op_number}")
                if financing and financing != 'NA':
                    descripcion_parts.append(f"Financiamiento: {financing}")
                if pub_date:
                    descripcion_parts.append(f"Publicado: {pub_date}")
                if deadline_raw:
                    descripcion_parts.append(f"Cierre: {deadline_raw}")

                url = IADB_BEO_URL
                if op_number:
                    url = IADB_BEO_PROJECT_URL.replace('{op_num}', op_number)
                elif doc_id:
                    url = IADB_BEO_DOCUMENT_URL.replace('{doc_id}', doc_id)
                elif nid:
                    url = IADB_BEO_OPPORTUNITY_URL.replace('{nid}', nid)

                deadline_parsed = None
                if deadline_raw:
                    try:
                        deadline_parsed = datetime.strptime(deadline_raw, '%Y-%m-%d').strftime('%d-%b-%Y')
                    except ValueError:
                        deadline_parsed = deadline_raw

                all_records.append({
                    'titulo': title_clean,
                    'referencia': ref,
                    'fecha_cierre': deadline_parsed or deadline_raw,
                    'entidad': 'BID - BEO Procurement',
                    'tipo': tipo,
                    'url': url,
                    'estado': 'Abierta',
                    'descripcion': ' | '.join(descripcion_parts),
                    'pais': country,
                    'sector': sector,
                })

            page += 1

        if not all_records:
            print("  iadb_beo: no se detectaron oportunidades activas.")
            return pd.DataFrame()

        df = _build_source_dataframe(all_records, 'iadb_beo')
        print(f"  iadb_beo: {len(df)} oportunidades detectadas.")
        return df
    except Exception as e:
        print(f"  Error en iadb_beo: {e}")
        return pd.DataFrame()


def scrape_bidfortheamericas():
    """Scrapea oportunidades desde Bid for the Americas (actuales y futuras)."""
    try:
        pages = [BID_FOR_AMERICAS_URL, urljoin(BID_FOR_AMERICAS_URL + '/', 'futureTenders')]
        records = []
        for page in pages:
            resp = requests.get(page, headers=SCRAPER_HEADERS, timeout=30)
            if resp.status_code != 200:
                continue
            records.extend(
                _extract_records_from_links(
                    base_url=page,
                    html_text=resp.text,
                    entidad='Bid for the Americas (ConnectAmericas)',
                    min_title_len=20,
                    max_records=160,
                )
            )

        if not records:
            print("  bidfortheamericas: no se detectaron convocatorias (sitio probablemente dinamico/login).")
            return pd.DataFrame()

        # Deduplicar por URL
        dedup = {}
        for r in records:
            dedup[r.get('url', '').lower()] = r
        df = _build_source_dataframe(list(dedup.values()), 'bidfortheamericas')
        print(f"  bidfortheamericas: {len(df)} oportunidades detectadas.")
        return df
    except Exception as e:
        print(f"  Error scraping bidfortheamericas: {e}")
        return pd.DataFrame()


WB_PROCNOTICES_API = "https://search.worldbank.org/api/v2/procnotices"

def scrape_worldbank_geprocure():
    """Obtiene avisos de procurement desde la API REST del World Bank.
    Filtro: notices publicados y activos (Specific Procurement Notices preferidos)."""
    try:
        print("  Conectando a World Bank Procurement Notices API...")
        records = []
        page = 1
        max_pages = 10
        seen_ids = set()

        while page <= max_pages:
            params = {
                'format': 'json',
                'rows': 50,
                'page': page,
                'status': 'Published',
            }
            resp = requests.get(WB_PROCNOTICES_API, params=params, headers=SCRAPER_HEADERS, timeout=30)
            if resp.status_code != 200:
                print(f"  Error en worldbank API: HTTP {resp.status_code}")
                break

            data = resp.json()
            notices = data.get('procnotices', [])
            if not notices:
                break

            for item in notices:
                nid = item.get('id', '')
                if not nid or nid in seen_ids:
                    continue
                seen_ids.add(nid)

                title = item.get('project_name', '') or item.get('bid_description', '') or nid
                ref = item.get('bid_reference_no', '') or nid
                country = item.get('project_ctry_name', '')
                notice_type = item.get('notice_type', '')
                notice_status = item.get('notice_status', '')
                notice_date = item.get('noticedate', '')
                deadline = item.get('submission_deadline_date', '')
                procurement_method = item.get('procurement_method_name', '')
                contact_email = item.get('contact_email', '')
                contact_url = item.get('contact_web_url', '')

                desc_parts = [f"Reference: {ref}"]
                if country:
                    desc_parts.append(f"Country: {country}")
                if notice_type:
                    desc_parts.append(f"Type: {notice_type}")
                if procurement_method:
                    desc_parts.append(f"Method: {procurement_method}")
                if notice_date:
                    desc_parts.append(f"Published: {notice_date}")
                if deadline:
                    desc_parts.append(f"Deadline: {deadline}")
                if contact_email:
                    desc_parts.append(f"Contact: {contact_email}")

                detail_url = contact_url or f"https://projects.worldbank.org/en/projects-operations/procurement/{nid}"

                records.append({
                    'titulo': title,
                    'referencia': ref,
                    'fecha': notice_date,
                    'fecha_cierre': deadline,
                    'entidad': 'World Bank',
                    'url': detail_url,
                    'estado': 'Abierta' if notice_status.lower() == 'published' else notice_status,
                    'descripcion': ' | '.join(desc_parts),
                    'pais': country,
                    'tipo': notice_type,
                })

            total = int(data.get('total', 0))
            rows = int(data.get('rows', 50))
            if page * rows >= total or len(notices) < rows:
                break
            page += 1

        if not records:
            print("  worldbank: no se detectaron oportunidades activas.")
            return pd.DataFrame()

        df = _build_source_dataframe(records, 'worldbank')
        print(f"  worldbank: {len(df)} oportunidades detectadas.")
        return df
    except Exception as e:
        print(f"  Error scraping worldbank: {e}")
        return pd.DataFrame()


UKRI_RSS_URL = "https://www.ukri.org/opportunity/feed/"

def scrape_ukri_opportunities():
    """Obtiene convocatorias desde el RSS feed de UKRI opportunities."""
    try:
        print("  Conectando a UKRI RSS feed...")
        resp = requests.get(UKRI_RSS_URL, headers=SCRAPER_HEADERS, timeout=30)
        if resp.status_code != 200:
            print(f"  Error en ukri RSS: HTTP {resp.status_code}")
            return pd.DataFrame()

        root = ET.fromstring(resp.content)
        channel = root.find('channel')
        if channel is None:
            print("  ukri: No se encontró channel en RSS.")
            return pd.DataFrame()

        records = []
        seen = set()
        ns = {
            'content': 'http://purl.org/rss/1.0/modules/content/',
            'dc': 'http://purl.org/dc/elements/1.1/',
        }

        for item in channel.findall('item'):
            title = (item.findtext('title') or '').strip()
            link = (item.findtext('link') or '').strip()
            pub_date = (item.findtext('pubDate') or '').strip()
            description = (item.findtext('description') or '').strip()
            categories = [cat.text for cat in item.findall('category') if cat.text]

            if not title or not link:
                continue
            if len(title) < 8:
                continue

            key = link.lower()
            if key in seen:
                continue
            seen.add(key)

            # Extraer council/funder de las categorías
            funder = ', '.join(categories) if categories else 'UK Research and Innovation'

            # Limpiar HTML de la descripción
            soup_desc = BeautifulSoup(description, 'html.parser')
            desc_text = soup_desc.get_text(' ', strip=True)
            if len(desc_text) > 500:
                desc_text = desc_text[:500] + '...'

            records.append({
                'titulo': title,
                'descripcion': desc_text,
                'entidad': funder,
                'fecha': pub_date,
                'url': link,
                'estado': 'Abierta',
                'tipo': 'Grant',
            })

        if not records:
            print("  ukri: RSS vacío.")
            return pd.DataFrame()

        df = _build_source_dataframe(records, 'ukri')
        print(f"  ukri: {len(df)} oportunidades detectadas.")
        return df
    except Exception as e:
        print(f"  Error scraping ukri: {e}")
        return pd.DataFrame()


def scrape_caf_calls():
    """Scrapea convocatorias desde CAF calls, con fallback a pagina de work-with-us."""
    try:
        print("  Conectando a CAF calls...")
        urls = [CAF_CALLS_URL, "https://www.caf.com/en/work-with-us/"]
        records = []
        for url in urls:
            resp = requests.get(url, headers=SCRAPER_HEADERS, timeout=30)
            if resp.status_code != 200:
                continue
            records.extend(
                _extract_records_from_links(
                    base_url=url,
                    html_text=resp.text,
                    entidad='CAF - Banco de Desarrollo de America Latina y el Caribe',
                    min_title_len=18,
                    max_records=180,
                )
            )

        if not records:
            print("  caf: no se detectaron convocatorias (sitio posiblemente protegido o dinamico).")
            return pd.DataFrame()

        dedup = {}
        for r in records:
            dedup[r.get('url', '').lower()] = r
        df = _build_source_dataframe(list(dedup.values()), 'caf')
        print(f"  caf: {len(df)} oportunidades detectadas.")
        return df
    except Exception as e:
        print(f"  Error scraping caf: {e}")
        return pd.DataFrame()


def scrape_banca_oportunidades():
    """Scrapea convocatorias desde Banca de las Oportunidades iterando páginas de Drupal.
    Prioriza convocatorias vigentes/abiertas."""
    try:
        print("  Conectando a Banca de las Oportunidades...")
        records = []
        seen = set()
        max_pages = 5

        for page in range(max_pages):
            page_url = f"{BANCA_OPORTUNIDADES_URL}?page={page}"
            resp = requests.get(page_url, headers=SCRAPER_HEADERS, timeout=30)
            if resp.status_code != 200:
                print(f"  Error en banca_oportunidades página {page+1}: HTTP {resp.status_code}")
                continue

            soup = BeautifulSoup(resp.text, 'html.parser')
            page_records = 0

            for a in soup.find_all('a', href=True):
                href = a.get('href', '')
                if 'convocatorias-vigentes' not in href and 'convocatorias-cerradas' not in href and 'convocatorias-adjudicadas' not in href and 'convocatorias-desiertas' not in href:
                    continue

                title = a.get_text(' ', strip=True)
                if len(title) < 12:
                    continue

                container = a.find_parent(['article', 'li', 'div', 'tr'])
                context = container.get_text(' ', strip=True) if container else title
                context_norm = preprocess_text(context)

                estado = 'Abierta'
                if 'estado cerrada' in context_norm:
                    estado = 'Cerrada'
                elif 'estado adjudicada' in context_norm:
                    estado = 'Adjudicada'
                elif 'estado desierta' in context_norm:
                    estado = 'Desierta'
                elif 'estado abierta' in context_norm:
                    estado = 'Abierta'

                # Si la convocatoria está cerrada/adjudicada/desierta, omitirla
                if estado != 'Abierta':
                    continue

                fecha_inicio = ''
                fecha_cierre = ''
                m_inicio = re.search(r'Fecha\s+de\s+inicio\s*([0-9]{1,2}/[0-9]{1,2}/[0-9]{4})', context, flags=re.IGNORECASE)
                if m_inicio:
                    fecha_inicio = m_inicio.group(1)
                m_cierre = re.search(r'Fecha\s+de\s+cierre\s*([0-9]{1,2}/[0-9]{1,2}/[0-9]{4})', context, flags=re.IGNORECASE)
                if m_cierre:
                    fecha_cierre = m_cierre.group(1)

                full_url = urljoin(BANCA_OPORTUNIDADES_URL, href)
                key = full_url.lower()
                if key in seen:
                    continue
                seen.add(key)

                desc = re.sub(r'\s+', ' ', context)
                if len(desc) > 420:
                    desc = desc[:420] + '...'

                records.append({
                    'titulo': title,
                    'descripcion': desc,
                    'entidad': 'Banca de las Oportunidades',
                    'fecha': fecha_inicio,
                    'fecha_cierre': fecha_cierre,
                    'url': full_url,
                    'estado': estado,
                })
                page_records += 1

            # Si no hay convocatorias abiertas en esta página, detenerse
            if page_records == 0:
                break

        if not records:
            print("  banca_oportunidades: no se detectaron convocatorias abiertas.")
            return pd.DataFrame()

        df = _build_source_dataframe(records, 'banca_oportunidades')
        print(f"  banca_oportunidades: {len(df)} convocatorias abiertas detectadas.")
        return df
    except Exception as e:
        print(f"  Error scraping banca_oportunidades: {e}")
        return pd.DataFrame()


def load_all_data():
    """Carga y combina datos de todas las fuentes."""
    all_dfs = []

    print("Cargando datos de SECOP...")
    secop_df = download_secop_data(max_records=SECOP_MAX_RECORDS)
    if not secop_df.empty:
        all_dfs.append(secop_df)

    print("Cargando datos de Grants.gov...")
    grants_api_df = download_grantsgov_data()
    if not grants_api_df.empty:
        all_dfs.append(grants_api_df)

    print("Cargando datos de PNUD...")
    pnud_df = scrape_pnud()
    if not pnud_df.empty:
        all_dfs.append(pnud_df)

    print("Cargando datos de Cámara de Comercio de Bogotá...")
    ccb_df = scrape_ccb()
    if not ccb_df.empty:
        all_dfs.append(ccb_df)

    print("Cargando datos de BID BEO Procurement...")
    iadb_beo_df = fetch_iadb_beo()
    if not iadb_beo_df.empty:
        all_dfs.append(iadb_beo_df)

    print("Cargando datos de World Bank...")
    worldbank_df = scrape_worldbank_geprocure()
    if not worldbank_df.empty:
        all_dfs.append(worldbank_df)

    print("Cargando datos de UKRI...")
    ukri_df = scrape_ukri_opportunities()
    if not ukri_df.empty:
        all_dfs.append(ukri_df)

    print("Cargando datos de Banca de las Oportunidades...")
    banca_df = scrape_banca_oportunidades()
    if not banca_df.empty:
        all_dfs.append(banca_df)

    # NOTA: ConnectAmericas y CAF están deshabilitados temporalmente
    # ConnectAmericas: Requiere JavaScript para renderizar contenido (necesita Selenium)
    # CAF: Problemas de certificado SSL que no se pueden resolver con cloudscraper
    # Para reactivar estas fuentes, se requiere implementar Selenium con Chrome/ChromeDriver
    
    # print("Cargando datos de Bid for the Americas...")
    # bidfortheamericas_df = scrape_bidfortheamericas()
    # if not bidfortheamericas_df.empty:
    #     all_dfs.append(bidfortheamericas_df)

    # print("Cargando datos de CAF...")
    # caf_df = scrape_caf_calls()
    # if not caf_df.empty:
    #     all_dfs.append(caf_df)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        try:
            by_source = combined['source'].value_counts().to_dict()
            print("Resumen por fuente:")
            for source_name, count in by_source.items():
                print(f"  - {source_name}: {count}")
        except Exception:
            pass
        return combined
    return pd.DataFrame(columns=['processed_text', 'source'])


def _detect_crosslingual_query(query):
    """Detecta si un query parece ser un término que tiene equivalente cross-lingual.
    
    Identifica palabras comunes en inglés que tienen equivalentes directos en español
    para ajustar el scoring y favorecer los embeddings sobre métodos léxicos.
    """
    # Palabras comunes en inglés con equivalentes en español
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
        'tender': ['convocatoria'],  # Eliminar 'licitación' para evitar falsos positivos
        'grant': ['subvención', 'subvencion', 'beca'],  # Eliminar 'ayuda' por ser muy genérico
        'funding': ['financiación', 'financiamento', 'fondos'],
    }
    
    query_lower = query.lower().strip()
    query_words = set(query_lower.split())
    
    # Verificar si el query coincide exactamente con algún término
    for en_term, es_equivalents in crosslingual_terms.items():
        if query_lower == en_term or query_lower in es_equivalents:
            return True
    
    # Verificar si alguna palabra del query coincide con términos cross-linguales
    for word in query_words:
        # Solo considerar palabras de 4+ caracteres para evitar falsos positivos
        if len(word) < 4:
            continue
        for en_term, es_equivalents in crosslingual_terms.items():
            if word == en_term or word in es_equivalents:
                return True
    
    return False


def search_tenders(query, top_n=50):
    """Busca convocatorias relevantes usando similitud coseno con embeddings semanticos
    + n-gramas sobre las descripciones para mejorar precision.
    Soporte cross-lingual ingles-espanol via embeddings multilingues."""
    with _data_lock:
        current_data = data
        current_embeddings = embeddings

    if current_data.empty:
        return pd.DataFrame()

    def _get_doc_description(row):
        """Extrae el texto descriptivo mas completo de cada convocatoria."""
        parts = []
        for col in ['descripci_n_del_procedimiento', 'descripcion', 'synopsis',
                     'nombre_del_procedimiento', 'titulo', 'title',
                     'etiqueta', 'tipo', 'entidad']:
            val = row.get(col)
            if val is not None and pd.notna(val) and str(val).lower() != 'nan':
                parts.append(str(val))
        return ' '.join(parts)

    # Detectar si es un query cross-lingual para ajustar pesos
    is_crosslingual = _detect_crosslingual_query(query)
    
    # Ajustar pesos según tipo de query
    if is_crosslingual:
        # Para queries cross-linguales, confiar casi exclusivamente en embeddings
        w_embed = 0.95
        w_ngram = 0.00  # Eliminar n-gramas para queries cross-linguales
        w_keywords = 0.05
    else:
        # Para queries en lenguaje natural, usar mezcla normal
        w_embed = 0.85
        w_ngram = 0.05
        w_keywords = 0.10

    # Fallback: si embeddings aun no estan listos, usar ranking lexico liviano.
    if current_embeddings is None:
        results = current_data.copy()
        q_tokens = [t for t in preprocess_text(query).split() if len(t) > 2 and t not in _STOPWORDS_ES]
        if not q_tokens:
            q_tokens = [preprocess_text(query).strip()]

        if 'processed_text' not in results.columns:
            results['processed_text'] = results.apply(
                lambda row: preprocess_text(_get_doc_description(row)),
                axis=1,
            )

        token_set = set(q_tokens)
        results['similarity'] = results['processed_text'].apply(
            lambda txt: (
                sum(1 for tok in token_set if tok and tok in str(txt)) / max(len(token_set), 1)
            )
        )

        active_categories = _detect_query_categories(query)
        if active_categories:
            results['similarity'] = results['similarity'] + results['processed_text'].apply(
                lambda txt: 0.15 * _keyword_category_score(txt, active_categories)
            )

        results = results.sort_values('similarity', ascending=False)
        results = results[results['similarity'] > 0.0].head(top_n)
        return results

    # --- Paso 1: Similitud semantica con embeddings ---
    # IMPORTANTE: No aplicar .lower() antes de codificar - el modelo maneja mayúsculas/minúsculas
    query_embedding = model.encode([query.strip()], normalize_embeddings=True)
    similarities = cosine_similarity(query_embedding, current_embeddings).flatten()

    # Tomar un pool amplio de candidatos para luego re-rankear
    candidate_n = min(top_n * 3, len(current_data))
    top_indices = similarities.argsort()[::-1][:candidate_n]
    results = current_data.iloc[top_indices].copy()
    results['similarity_embedding'] = similarities[top_indices]

    if results.empty:
        return results

    # --- Paso 2: Similitud basada en n-gramas (bigramas + trigramas) ---
    # Solo calcular si no es cross-lingual (para queries cross-linguales, w_ngram=0)
    if not is_crosslingual:
        query_ngrams = _generate_ngrams(query, ns=(1, 2, 3))
        active_categories = _detect_query_categories(query)

        doc_descriptions = results.apply(_get_doc_description, axis=1)
        doc_ngrams_list = doc_descriptions.apply(lambda t: _generate_ngrams(t, ns=(1, 2, 3)))

        results['similarity_ngram'] = doc_ngrams_list.apply(
            lambda dng: _ngram_overlap_ratio(query_ngrams, dng)
        )

        # --- Paso 2b: Score de palabras clave por categorias estrategicas ---
        results['similarity_keywords'] = doc_descriptions.apply(
            lambda txt: _keyword_category_score(txt, active_categories)
        )
    else:
        # Para queries cross-linguales, evitar n-gramas que no funcionan cross-lingual
        results['similarity_ngram'] = 0.0
        results['similarity_keywords'] = 0.0

    # --- Paso 3: Score combinado ---
    results['similarity'] = (
        w_embed * results['similarity_embedding'] +
        w_ngram * results['similarity_ngram'] +
        w_keywords * results['similarity_keywords']
    )

    # Boost suave cuando hay senal fuerte de categorias priorizadas (solo si no es cross-lingual)
    if not is_crosslingual and 'similarity_keywords' in results.columns:
        keyword_strong = results['similarity_keywords'] >= 0.25
        results.loc[keyword_strong, 'similarity'] = results.loc[keyword_strong, 'similarity'] * 1.10

    # Re-ordenar por score combinado
    results = results.sort_values('similarity', ascending=False)

    # Boost: subir relevancia a resultados que contengan palabras clave de consultoria/administracion (bilingue)
    # Solo aplicar si no es cross-lingual para no sesgar resultados
    if not is_crosslingual and 'processed_text' in results.columns:
        _keywords_boost = (
            r'consultor[ií]a|asesor[ií]a|estudio|diagn[oó]stico|evaluaci[oó]n|an[aá]lisis'
            r'|investigaci[oó]n|fortalecimiento|capacitaci[oó]n|planeaci[oó]n|gesti[oó]n'
            r'|pol[ií]tica\s+p[uú]blica|desarrollo\s+organizacional|estrateg'
            r'|consult(ing|ancy)|advisory|study|diagnostic|evaluation|analysis'
            r'|research|strengthening|training|planning|management'
            r'|public\s+policy|organizational\s+development|strateg'
        )
        is_consultoria = results['processed_text'].str.contains(_keywords_boost, na=False, regex=True)
        results.loc[is_consultoria, 'similarity'] = results.loc[is_consultoria, 'similarity'] * 1.15
        results = results.sort_values('similarity', ascending=False)

    # Limitar al top_n final
    results = results.head(top_n)

    # Limpiar columnas auxiliares
    results = results.drop(columns=['similarity_embedding', 'similarity_ngram', 'similarity_keywords'], errors='ignore')

    return results


def _save_index_cache(current_data, current_embeddings, refresh_time):
    """Guarda cache local de datos y embeddings para reusar en reinicios."""
    try:
        current_data.to_pickle(INDEX_DATA_PATH)
        if current_embeddings is not None:
            np.save(INDEX_EMBEDDINGS_PATH, current_embeddings, allow_pickle=False)
        meta = {
            'version': INDEX_CACHE_VERSION,
            'embedding_model': EMBEDDING_MODEL,
            'sources': [src['key'] for src in ACTIVE_SOURCES],
            'saved_at': refresh_time.isoformat() if refresh_time else '',
        }
        with open(INDEX_META_PATH, 'w', encoding='utf-8') as fh:
            json.dump(meta, fh)
        print(f"Cache de índice guardada en {CACHE_DIR}.")
    except Exception as e:
        print(f"No se pudo guardar la cache del índice: {e}")


def _load_index_cache():
    """Carga datos y embeddings desde cache local si son compatibles."""
    global data, embeddings, _last_refresh, _last_refresh_source_counts

    try:
        if not (os.path.exists(INDEX_DATA_PATH) and os.path.exists(INDEX_EMBEDDINGS_PATH) and os.path.exists(INDEX_META_PATH)):
            return False

        with open(INDEX_META_PATH, 'r', encoding='utf-8') as fh:
            meta = json.load(fh)

        if meta.get('version') != INDEX_CACHE_VERSION:
            return False
        if meta.get('embedding_model') != EMBEDDING_MODEL:
            return False
        if meta.get('sources') != [src['key'] for src in ACTIVE_SOURCES]:
            return False

        cached_data = pd.read_pickle(INDEX_DATA_PATH)
        cached_embeddings = np.load(INDEX_EMBEDDINGS_PATH, allow_pickle=False)
        saved_at = meta.get('saved_at')
        refresh_time = datetime.fromisoformat(saved_at) if saved_at else datetime.now()

        with _data_lock:
            data = cached_data
            embeddings = cached_embeddings
            _last_refresh = refresh_time
            if not cached_data.empty and 'source' in cached_data.columns:
                _last_refresh_source_counts = cached_data['source'].value_counts().to_dict()
            else:
                _last_refresh_source_counts = {}

        print(f"Cache de índice cargada desde {CACHE_DIR}: {len(cached_data)} registros.")
        return True
    except Exception as e:
        print(f"No se pudo cargar la cache del índice: {e}")
        return False


def _encode_in_chunks(texts, batch_size):
    """Genera embeddings por bloques para mantener la app responsiva durante la indexación."""
    if not texts:
        return None

    chunk_size = int(os.environ.get('BIACO_EMBED_CHUNK_SIZE', 128 if IS_HUGGINGFACE_SPACE else 512))
    total = len(texts)
    chunks = []

    for idx in range(0, total, chunk_size):
        part = texts[idx: idx + chunk_size]
        emb_part = model.encode(
            part,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=batch_size,
        )
        chunks.append(np.asarray(emb_part))

        done = min(idx + chunk_size, total)
        print(f"Embeddings: {done}/{total} registros procesados...")

        # Ceder CPU brevemente para mejorar latencia de solicitudes web concurrentes.
        if IS_HUGGINGFACE_SPACE:
            time.sleep(0.01)

    if not chunks:
        return None
    return np.vstack(chunks)


# --- Carga de modelo y datos al iniciar ---
print(f"Cargando modelo de embeddings {EMBEDDING_MODEL}...")
model = SentenceTransformer(EMBEDDING_MODEL)
print("Modelo cargado.")

# Lock para acceso thread-safe a data/embeddings durante recarga
_data_lock = threading.Lock()
data = pd.DataFrame()
embeddings = None
_last_refresh = None
_last_refresh_source_counts = {}
_last_refresh_error = ""
_is_refreshing = False
_refresh_thread = None


def _refresh_data():
    """Recarga datos de todas las fuentes y regenera embeddings.
    Thread-safe: actualiza las variables globales bajo lock."""
    global data, embeddings, _last_refresh, _last_refresh_source_counts, _last_refresh_error, _is_refreshing
    with _data_lock:
        if _is_refreshing:
            return False
        _is_refreshing = True
        _last_refresh_error = ""

    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Iniciando actualización de datos...")
    try:
        new_data = load_all_data()

        # Publicar datos sin esperar embeddings para habilitar búsqueda léxica temporal.
        with _data_lock:
            data = new_data
            embeddings = None
            _last_refresh = datetime.now()
            if not new_data.empty and 'source' in new_data.columns:
                _last_refresh_source_counts = new_data['source'].value_counts().to_dict()
            else:
                _last_refresh_source_counts = {}

        if not new_data.empty:
            if 'embedding_text' not in new_data.columns:
                new_data['embedding_text'] = new_data['processed_text']
            new_data['embedding_text'] = new_data['embedding_text'].fillna(new_data['processed_text'])
            print(f"Generando embeddings para {len(new_data)} registros...")
            emb_start = time.perf_counter()
            new_embeddings = _encode_in_chunks(
                new_data['embedding_text'].tolist(),
                batch_size=EMBEDDING_BATCH_SIZE,
            )
            emb_elapsed = time.perf_counter() - emb_start
            print(f"Embeddings generados en {emb_elapsed:.1f}s (batch_size={EMBEDDING_BATCH_SIZE}, modelo={EMBEDDING_MODEL}).")
        else:
            new_embeddings = None

        with _data_lock:
            data = new_data
            embeddings = new_embeddings
            _last_refresh = datetime.now()
            if not new_data.empty and 'source' in new_data.columns:
                _last_refresh_source_counts = new_data['source'].value_counts().to_dict()
            else:
                _last_refresh_source_counts = {}

        if not new_data.empty and new_embeddings is not None:
            _save_index_cache(new_data, new_embeddings, _last_refresh)

        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Datos actualizados: {len(data)} registros.")
        return True
    except Exception as e:
        with _data_lock:
            _last_refresh_error = str(e)
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Error actualizando datos: {e}")
        return False
    finally:
        with _data_lock:
            _is_refreshing = False


def _start_refresh_thread():
    """Lanza una recarga de datos en segundo plano si no hay una en curso."""
    global _refresh_thread
    if _refresh_thread and _refresh_thread.is_alive():
        return _refresh_thread

    _refresh_thread = threading.Thread(target=_refresh_data, daemon=True)
    _refresh_thread.start()
    return _refresh_thread


def _scheduler_loop():
    """Hilo en segundo plano que actualiza datos diariamente a la hora configurada."""
    import time
    while True:
        now = datetime.now()
        # Calcular próxima ejecución a las DATA_REFRESH_HOUR:00
        target = now.replace(hour=DATA_REFRESH_HOUR, minute=0, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        wait_seconds = (target - now).total_seconds()
        print(f"[Scheduler] Próxima actualización programada: {target.strftime('%Y-%m-%d %H:%M')} "
              f"(en {wait_seconds/3600:.1f} horas)")
        time.sleep(wait_seconds)
        try:
            _refresh_data()
        except Exception as e:
            print(f"[Scheduler] Error durante actualización automática: {e}")


# Carga inicial de datos en segundo plano para no bloquear el arranque del servidor.
_load_index_cache()
_start_refresh_thread()

# Iniciar hilo de actualización diaria (daemon=True para que se cierre con la app)
_scheduler_thread = threading.Thread(target=_scheduler_loop, daemon=True)
_scheduler_thread.start()


def generate_excel(results, query):
    file_name = f"{sanitize_filename(query)}_convocatorias_relevantes.xlsx"
    file_path = os.path.join(EXPORT_DIR, file_name)

    if 'source' not in results.columns:
        results['source'] = 'desconocido'

    writer = pd.ExcelWriter(file_path, engine='xlsxwriter')
    workbook = writer.book

    header_format = workbook.add_format({
        'bold': True,
        'bg_color': '#0F3D59',
        'color': 'white',
        'border': 1,
        'align': 'center',
        'valign': 'vcenter'
    })

    price_format = workbook.add_format({'num_format': '#,##0.00', 'align': 'right'})

    for source, df_group in results.groupby('source'):
        sheet_name = source[:31]
        df_group = df_group.copy()
        # El reporte no incluye el score/porcentaje de similitud.
        df_group.drop(columns=['similarity'], inplace=True, errors='ignore')
        df_group.dropna(axis=1, how='all', inplace=True)

        if 'precio_base' in df_group.columns:
            df_group['precio_base'] = pd.to_numeric(df_group['precio_base'], errors='coerce')

        df_group.to_excel(writer, index=False, sheet_name=sheet_name)
        worksheet = writer.sheets[sheet_name]

        for col_num, value in enumerate(df_group.columns.values):
            worksheet.write(0, col_num, value, header_format)
            try:
                column_len = max(df_group[value].astype(str).map(len).max(), len(value)) + 2
            except Exception:
                column_len = len(value) + 2
            worksheet.set_column(col_num, col_num, column_len)

        if 'precio_base' in df_group.columns:
            price_col_idx = df_group.columns.get_loc('precio_base')
            worksheet.set_column(price_col_idx, price_col_idx, 18, price_format)

        for col_num, col_name in enumerate(df_group.columns.values):
            if 'url' in col_name.lower():
                for row_num, url in enumerate(df_group[col_name], start=1):
                    if isinstance(url, dict) and 'url' in url:
                        worksheet.write_url(row_num, col_num, url['url'], string=url['url'])
                    elif isinstance(url, str) and url.startswith("http"):
                        worksheet.write_url(row_num, col_num, url, string=url)

    writer.close()
    return file_path


def obtener_detalle_convocatoria(url, content_id=None):
    """Visita la URL de una convocatoria y extrae el contenido principal.
    Para Innovamos, usa la API de detalle en vez de scraping HTML."""
    resultado = {"contenido": "", "titulo_pagina": "", "exito": False, "error": ""}

    if not url and not content_id:
        resultado["error"] = "No se proporciono URL ni content_id."
        return resultado

    # Innovamos: usar API de detalle
    if content_id:
        try:
            cid_int = int(content_id)
            if cid_int <= 0:
                raise ValueError("content_id invalido")
            api_url = f"https://www.innovamos.gov.co/api/v1/contents/{cid_int}/"
            resp = requests.get(api_url, headers={**SCRAPER_HEADERS, 'Accept': 'application/json'}, timeout=30)
            if resp.status_code != 200:
                resultado["error"] = f"API Innovamos HTTP {resp.status_code}"
                return resultado
            data = resp.json()
            body_html = data.get("body", "")
            resultado["titulo_pagina"] = data.get("name", "")
            if body_html:
                soup = BeautifulSoup(body_html, 'html.parser')
                texto = soup.get_text(separator="\n", strip=True)
            else:
                texto = data.get("metaDescription", "")

            # Agregar info de archivos adjuntos
            files = data.get("files") or []
            if files:
                texto += "\n\n--- Archivos adjuntos ---"
                for f in files:
                    name = f.get("name", "")
                    file_url = f.get("filePath") or f.get("link") or ""
                    desc = f.get("description", "")
                    texto += f"\n- {name}"
                    if file_url:
                        texto += f" ({file_url})"
                    if desc:
                        texto += f": {desc}"

            lineas = [l.strip() for l in texto.split("\n") if l.strip()]
            texto_limpio = "\n".join(lineas)
            if len(texto_limpio) > 8000:
                texto_limpio = texto_limpio[:8000] + "\n\n[... contenido truncado ...]"
            resultado["contenido"] = texto_limpio
            resultado["exito"] = bool(texto_limpio)
            if not resultado["exito"]:
                resultado["error"] = "No se pudo extraer contenido de la API."
            return resultado
        except Exception as e:
            resultado["error"] = f"Error API Innovamos: {e}"
            return resultado

    # Scraping HTML para otras fuentes
    try:
        resp = requests.get(url, headers=SCRAPER_HEADERS, timeout=30)
        if resp.status_code != 200:
            resultado["error"] = f"HTTP {resp.status_code}"
            return resultado

        soup = BeautifulSoup(resp.text, 'html.parser')

        title_tag = soup.find("title")
        resultado["titulo_pagina"] = title_tag.get_text(strip=True) if title_tag else ""

        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "iframe"]):
            tag.decompose()

        main_content = (
            soup.find("main")
            or soup.find("article")
            or soup.find("div", class_=lambda c: c and any(
                kw in str(c).lower() for kw in ["content", "body", "main", "detail", "detalle"]
            ))
            or soup.find("div", id=lambda i: i and any(
                kw in str(i).lower() for kw in ["content", "body", "main", "detail"]
            ))
        )

        if main_content:
            texto = main_content.get_text(separator="\n", strip=True)
        else:
            body = soup.find("body")
            texto = body.get_text(separator="\n", strip=True) if body else ""

        lineas = [l.strip() for l in texto.split("\n") if l.strip()]
        texto_limpio = "\n".join(lineas)

        if len(texto_limpio) > 8000:
            texto_limpio = texto_limpio[:8000] + "\n\n[... contenido truncado ...]"

        texto_norm = preprocess_text(texto_limpio)
        login_tokens = ('iniciar sesion', 'inicia sesion', 'ingresar', 'registrate')
        is_login_page = any(tok in texto_norm for tok in login_tokens)
        has_instrument_hint = ('convocatoria' in texto_norm) or ('terminos de referencia' in texto_norm)
        looks_blocked = is_login_page and not has_instrument_hint

        resultado["contenido"] = texto_limpio
        resultado["exito"] = bool(texto_limpio) and not looks_blocked
        if not texto_limpio:
            resultado["error"] = "No se pudo extraer contenido de la página."
        elif looks_blocked:
            resultado["error"] = "La página requiere iniciar sesión o no muestra el detalle público."

    except requests.exceptions.Timeout:
        resultado["error"] = "Timeout al conectar con la página."
    except requests.exceptions.RequestException as e:
        resultado["error"] = f"Error de conexión: {e}"
    except Exception as e:
        resultado["error"] = f"Error inesperado: {e}"

    return resultado


def _llamar_groq(mensajes, max_tokens=2048, temperature=0.7):
    """Llama a la API de Groq y retorna el texto de respuesta."""
    api_key = _get_groq_key()
    if not api_key:
        return ""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": mensajes,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
        else:
            print(f"Error Groq API: HTTP {resp.status_code} — {resp.text[:200]}")
            return ""
    except requests.exceptions.Timeout:
        print("Timeout llamando a Groq API.")
        return ""
    except Exception as e:
        print(f"Error inesperado Groq: {e}")
        return ""


def analizar_terminos_referencia(convocatoria, contenido_pagina):
    """
    Agente IA que analiza los términos de referencia de una convocatoria
    y genera un informe de elegibilidad, requisitos y recomendaciones.
    """
    info = f"""**Convocatoria:** {convocatoria.get('nombre_del_procedimiento') or convocatoria.get('titulo') or convocatoria.get('title', 'Sin título')}
**Fuente:** {convocatoria.get('source', 'Desconocida')}
**Entidad:** {convocatoria.get('entidad', 'No especificada')}
**Estado:** {convocatoria.get('estado', 'Desconocido')}"""

    system_prompt = """Eres un agente experto en análisis de convocatorias públicas y licitaciones en Colombia y a nivel internacional.
Tu rol es analizar los términos de referencia de convocatorias y generar informes claros y accionables.
Responde SIEMPRE en español, de forma clara, concreta y estructurada. Usa viñetas (•) para listas."""

    prompt_usuario = f"""Analiza los términos de referencia de la siguiente convocatoria a partir del contenido extraído de su página web.

--- INFORMACIÓN DE LA CONVOCATORIA ---
{info}

--- CONTENIDO EXTRAÍDO DE LA PÁGINA ---
{contenido_pagina if contenido_pagina else 'No se pudo extraer contenido de la página.'}

--- FIN DEL CONTENIDO ---

Genera un análisis completo que incluya:

1. **Resumen de la convocatoria**: Qué ofrece, a quién va dirigida y cuáles son los principales beneficios o el objeto del contrato.
2. **Requisitos identificados**: Lista de requisitos, condiciones o criterios de elegibilidad encontrados.
3. **Documentos necesarios**: Lista de documentos o información que probablemente se necesite para postularse.
4. **Plazos y fechas clave**: Si hay fechas límite visibles, resáltalas.
5. **Recomendaciones para la postulación**: Consejos prácticos y específicos para preparar una postulación competitiva.
6. **Aspectos a tener en cuenta**: Riesgos, cláusulas importantes o condiciones especiales.

Si el contenido de la página es insuficiente o no se pudo extraer, indica qué información falta y sugiere cómo obtenerla manualmente visitando la URL original."""

    mensajes = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt_usuario},
    ]

    return _llamar_groq(mensajes, max_tokens=3000, temperature=0.5)


@app.route("/")
def home():
    return render_template("index.html", available_sources=ACTIVE_SOURCES)


@app.route("/buscar", methods=["POST"])
def buscar():
    query = request.form.get("query")
    filtro_valor = request.form.get("valor", "")
    filtro_secop = request.form.get("tipo_secop", "")
    filtro_estado = request.form.get("estado", "")
    filtro_plataformas = request.form.getlist("plataforma")

    with _data_lock:
        data_ready = not data.empty
        is_refreshing = _is_refreshing
        refresh_error = _last_refresh_error
        semantic_ready = embeddings is not None

    if not data_ready:
        if refresh_error:
            mensaje = "BIACO no pudo terminar la carga inicial de datos. Revisa el log del servidor e intenta de nuevo."
        elif is_refreshing:
            mensaje = "BIACO está cargando las fuentes y generando embeddings. Intenta de nuevo en unos minutos."
        else:
            _start_refresh_thread()
            mensaje = "BIACO está iniciando la indexación de convocatorias. Intenta de nuevo en unos minutos."
        return render_template(
            "index.html",
            error=mensaje,
            available_sources=ACTIVE_SOURCES,
        )

    if not query:
        return render_template(
            "index.html",
            error="Por favor ingresa un término de búsqueda.",
            available_sources=ACTIVE_SOURCES,
        )

    results = search_tenders(query)

    if is_refreshing and not semantic_ready and not results.empty:
        print("[Buscar] Resultado servido con ranking léxico temporal mientras finaliza embedding.")

    if results.empty:
        return render_template(
            "index.html",
            error="No se encontraron resultados relevantes con los filtros aplicados.",
            available_sources=ACTIVE_SOURCES,
        )

    # Filtro SECOP / No SECOP
    if filtro_secop == "secop":
        results = results[results['source'] == 'secop']
    elif filtro_secop == "no_secop":
        results = results[results['source'] != 'secop']

    # Filtro por plataforma
    if filtro_plataformas:
        results = results[results['source'].isin(filtro_plataformas)]

    # Filtro por estado
    if filtro_estado:
        estado_col = None
        for col in ['estado', 'estado_del_procedimiento']:
            if col in results.columns:
                estado_col = col
                break
        if estado_col:
            if filtro_estado == 'abierta':
                results = results[results[estado_col].str.lower().str.contains('abiert|open|vigente|activ', na=False)]
            elif filtro_estado == 'cerrada':
                results = results[results[estado_col].str.lower().str.contains('cerrad|closed|vencid|adjudicad', na=False)]

    # Filtro por valor en millones de pesos
    if filtro_valor:
        precio_col = None
        for col in ['precio_base', 'valor_del_contrato', 'cuantia']:
            if col in results.columns:
                precio_col = col
                break
        if precio_col:
            precios = pd.to_numeric(results[precio_col], errors='coerce')
            rangos = {
                '0-10': (0, 10_000_000),
                '10-50': (10_000_000, 50_000_000),
                '50-100': (50_000_000, 100_000_000),
                '100-500': (100_000_000, 500_000_000),
                '500-1000': (500_000_000, 1_000_000_000),
                '1000+': (1_000_000_000, None),
            }
            if filtro_valor in rangos:
                min_val, max_val = rangos[filtro_valor]
                if max_val is not None:
                    results = results[(precios >= min_val) & (precios < max_val)]
                else:
                    results = results[precios >= min_val]

    if results.empty:
        return render_template(
            "index.html",
            error="No se encontraron resultados relevantes con los filtros aplicados.",
            available_sources=ACTIVE_SOURCES,
        )

    top_results = results.head(8).copy()

    if 'precio_base' in top_results.columns:
        top_results['precio_base'] = top_results['precio_base'].apply(format_price)

    other_results = top_results.iloc[1:].copy()
    excel_path = generate_excel(results, query)
    source_counts = results['source'].value_counts().to_dict()

    filtros_list = []
    if filtro_valor:
        filtros_list.append(f"Valor: {filtro_valor} M")
    if filtro_secop:
        filtros_list.append(f"Tipo: {'SECOP' if filtro_secop == 'secop' else 'No SECOP'}")
    if filtro_plataformas:
        filtros_list.append(f"Plataformas: {', '.join(filtro_plataformas)}")
    if filtro_estado:
        filtros_list.append(f"Estado: {filtro_estado.capitalize()}")
    filtros_activos = ' | '.join(filtros_list) if filtros_list else None

    def clean_nan(records):
        """Reemplaza valores NaN por None para que Jinja no muestre 'nan'."""
        cleaned = []
        for record in records:
            cleaned_record = {}
            for k, v in record.items():
                try:
                    if pd.isna(v):
                        cleaned_record[k] = None
                        continue
                except (TypeError, ValueError):
                    pass
                cleaned_record[k] = v
            cleaned.append(cleaned_record)
        return cleaned

    # Asignar índice a cada resultado para poder referenciarlo en detalle
    top_cleaned = clean_nan(top_results.to_dict("records"))
    for idx, rec in enumerate(top_cleaned):
        rec["_idx"] = idx

    other_cleaned = top_cleaned[1:]

    # Guardar en cache server-side (evita límite 4KB de cookie)
    cache_id = str(uuid.uuid4())
    _resultados_cache[cache_id] = {
        "resultados": top_cleaned,
        "total_results": len(results),
        "displayed_results": len(top_results),
        "excel_path": excel_path,
        "source_counts": source_counts,
        "filtros_activos": filtros_activos,
    }
    session["cache_id"] = cache_id

    # PRG: redirigir a GET para evitar el diálogo de reenvío de formulario al volver atrás
    return redirect(url_for("resultados"))


@app.route("/resultados")
def resultados():
    cache_id = session.get("cache_id", "")
    entrada = _resultados_cache.get(cache_id)
    if not entrada or not isinstance(entrada, dict) or "resultados" not in entrada:
        return redirect(url_for("home"))

    top_cleaned = entrada["resultados"]
    other_cleaned = top_cleaned[1:]
    return render_template(
        "results.html",
        top_results=top_cleaned,
        other_results=other_cleaned,
        total_results=entrada["total_results"],
        displayed_results=entrada["displayed_results"],
        excel_path=entrada["excel_path"],
        source_counts=entrada["source_counts"],
        filtros_activos=entrada["filtros_activos"],
    )

@app.route("/detalle/<int:idx>")
def detalle(idx):
    cache_id = session.get("cache_id", "")
    entrada = _resultados_cache.get(cache_id, {})
    resultados = entrada.get("resultados", []) if isinstance(entrada, dict) else []

    if idx < 0 or idx >= len(resultados):
        return "Convocatoria no encontrada. <a href='/'>Realiza una nueva b\u00fasqueda</a>", 404

    convocatoria = resultados[idx]

    # Obtener la URL de la convocatoria
    url = convocatoria.get("url", "")
    if isinstance(url, dict):
        url = url.get("url", "")

    # Para Innovamos, usar la API de detalle via content_id
    content_id = None
    if convocatoria.get("source") == "innovamos":
        cid_raw = convocatoria.get("content_id")
        if cid_raw is not None and str(cid_raw) not in ("", "nan", "NaN", "None"):
            try:
                content_id = int(cid_raw)
            except (ValueError, TypeError):
                content_id = None

    # Scrape del contenido
    detalle_data = obtener_detalle_convocatoria(url, content_id=content_id)

    # Fallback Innovamos: si la API de detalle falla, intentar scraping de url_detalle
    if convocatoria.get("source") == "innovamos" and not detalle_data.get("exito"):
        url_detalle = convocatoria.get("url_detalle", "")
        if url_detalle.startswith("http"):
            detalle_alt = obtener_detalle_convocatoria(url_detalle, content_id=None)
            if detalle_alt.get("exito"):
                detalle_data = detalle_alt

    # Fallback Innovamos: mostrar info basica desde los datos de lista si todo fallo
    if convocatoria.get("source") == "innovamos" and not detalle_data.get("exito"):
        info_basica = []
        if convocatoria.get("titulo"):
            info_basica.append(f"Titulo: {convocatoria['titulo']}")
        if convocatoria.get("descripcion"):
            info_basica.append(f"Descripcion: {convocatoria['descripcion']}")
        if convocatoria.get("entidad"):
            info_basica.append(f"Entidad: {convocatoria['entidad']}")
        if convocatoria.get("etiqueta"):
            info_basica.append(f"Beneficios: {convocatoria['etiqueta']}")
        if convocatoria.get("fecha_cierre"):
            info_basica.append(f"Fecha de cierre: {convocatoria['fecha_cierre']}")
        if info_basica:
            detalle_data = {
                "contenido": "\n".join(info_basica),
                "titulo_pagina": convocatoria.get("titulo", ""),
                "exito": True,
                "error": "",
            }

    # Análisis IA de términos de referencia
    analisis_tdr = ""
    if groq_disponible():
        analisis_tdr = analizar_terminos_referencia(convocatoria, detalle_data.get("contenido", ""))

    return render_template(
        "detalle.html",
        convocatoria=convocatoria,
        detalle=detalle_data,
        analisis_tdr=analisis_tdr,
        ia_activa=groq_disponible(),
    )


@app.route("/descargar")
def descargar():
    excel_path = request.args.get("file")
    if not excel_path or not os.path.exists(excel_path):
        return "Archivo no encontrado", 404
    return send_file(excel_path, as_attachment=True)


@app.route("/estado")
def estado():
    """Endpoint para verificar el estado de la última actualización de datos."""
    with _data_lock:
        n_registros = len(data)
        ultimo_refresh = _last_refresh.strftime('%Y-%m-%d %H:%M:%S') if _last_refresh else 'Nunca'
        source_counts = dict(_last_refresh_source_counts)
        cargando = _is_refreshing
        ultimo_error = _last_refresh_error
        semantic_ready = embeddings is not None
    start, end = _get_date_range()
    now = datetime.now()
    target = now.replace(hour=DATA_REFRESH_HOUR, minute=0, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return {
        "registros": n_registros,
        "ultima_actualizacion": ultimo_refresh,
        "proxima_actualizacion": target.strftime('%Y-%m-%d %H:%M:%S'),
        "cargando": cargando,
        "semantic_ready": semantic_ready,
        "ultimo_error": ultimo_error,
        "rango_fechas_secop": {"desde": start, "hasta": end},
        "registros_por_fuente": source_counts,
    }


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
 