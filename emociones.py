"""Preparación, reglas y regresión logística multinomial para mensajes breves."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import itertools
import math
from pathlib import Path
import re
import unicodedata

import numpy as np


CLASSES = ('afecto', 'alegria', 'enojo', 'tristeza', 'neutral')
LABELS = (18, 17, 2, 25, 27)
SPLITS = ('train', 'validation', 'test')
PALETTE = {
    'afecto': ('Amor o afecto', '#fce1ec'),
    'alegria': ('Alegría', '#fff0b0'),
    'enojo': ('Enojo', '#ffd9d7'),
    'tristeza': ('Tristeza', '#dbeafe'),
    'neutral': ('Neutral', '#e7e9ef'),
}
EXAMPLES = (
    'Te quiero mucho, vení que te doy un abrazo.', '¡Aprobé el examen! 😄',
    'Me da bronca que cancelen a último momento.', 'Hoy te extraño mucho 😢',
    'La reunión empieza a las tres.',
)
DATA_SHA256 = {
    'train': 'dd5ce58a07178fabc4c5c02b9a8057a039baf86fd0c0250af84387a3fee42260',
    'validation': 'b630d4d985d527d3116de0ddc613cafb24169b9e11b3311091640476d7d0838f',
    'test': 'c23b0e860766ad3faf480839809f3f905f4ae90ef403813baf8adbc15f2a2921',
}
FILES = dict(zip(SPLITS, (
    'train-00000-of-00001-1a52cf3c7c7bc803.parquet',
    'validation-00000-of-00001-f19ff191d245b1cc.parquet',
    'test-00000-of-00001-b851a1e51ef87315.parquet',
)))
ROOT = Path(__file__).resolve().parent
DATASET = 'mrm8488/go_emotions-es-mt'
DATA_URL = f'https://huggingface.co/datasets/{DATASET}/resolve/main/data/'
MAX_CHARS = 280
SEED = 20261206
RULES = {
    'afecto': ['te amo', 'te quiero', 'te adoro', 'un abrazo', 'te abrazo',
               'mucho cariño', 'todo mi amor', 'me encanta', 'me encantan', 'cariño', 'adoro', 'querido',
               'beso', 'abrazos', 'afecto', '❤️', '❤', '💕', '🥰', '😘', '😍'],
    'alegria': ['qué alegría', 'qué bueno', 'qué felicidad', 'me alegra',
                'lo logramos', 'por fin', 'feliz', 'felicidad',
                'alegría', 'contento', 'contenta', 'genial', 'increíble',
                'buenísimo', 'buenísima', 'celebrar', 'aprobé', 'jajaja',
                '😄', '😁', '😊', '😂', '🎉', '🥳'],
    'enojo': ['me da bronca', 'estoy harto', 'estoy harta', 'qué rabia',
              'me molesta', 'qué injusticia', 'no lo soporto', 'odio', 'rabia',
              'enojado', 'enojada', 'enojados', 'enojadas', 'enfurece', 'indigna', 'furioso', 'furiosa',
              'bronca', 'mierda', 'imbécil', '😡', '🤬', '😠'],
    'tristeza': ['me duele', 'me entristece', 'qué pena', 'qué tristeza',
                 'te extraño', 'me hace falta', 'no paro de llorar', 'triste',
                 'tristeza', 'desolado', 'deprimido', 'deprimida', 'llorar',
                 'llorando', 'lloré', '😢', '😭', '💔', '😞'],
}
PRIVATE = re.compile(
    r'https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[\w-]+|'
    r'(?<!\w)(?:@|[ur]/)[\w.-]+|(?:\+?\d[\d ().-]{7,}\d)|'
    r'\[name\]|\[nombre\]|\[deleted\]|\[removed\]',
    re.IGNORECASE,
)
TOKEN = re.compile(r"[^\W_]+|[\U0001F000-\U0001FAFF\u2600-\u27BF]|[!?¡¿]", re.UNICODE)
NEGATION = {'no', 'nunca', 'jamás', 'tampoco', 'ni'}
IGNORABLE = str.maketrans('', '', '\ufe0e\ufe0f')


def anonymize(text):
    return PRIVATE.sub('[dato]', unicodedata.normalize('NFKC', text))


def normalize(text):
    return ' '.join(anonymize(text).lower().translate(IGNORABLE).split())


def tokenize(text):
    return TOKEN.findall(normalize(text))


def signature(text):
    # Conservar palabras, números y emojis. Ignorar puntuación y mayúsculas.
    return ' '.join(token for token in tokenize(text) if token not in '!?¡¿')


def ngrams(text):
    tokens = tokenize(text)
    return tokens + [' '.join(pair) for pair in zip(tokens, tokens[1:])]


COMPILED_RULES = {
    label: sorted({tuple(tokenize(term)) for term in terms}, key=lambda t: (-len(t), t))
    for label, terms in RULES.items()
}


def predict_rule(text, variant='negacion'):
    tokens = tokenize(text)
    scores = dict.fromkeys(CLASSES[:-1], 0)
    matches = []
    for label, patterns in COMPILED_RULES.items():
        used = set()
        for pattern in patterns:
            size = len(pattern)
            for start in range(len(tokens) - size + 1):
                span = set(range(start, start + size))
                if span & used or tuple(tokens[start:start + size]) != pattern:
                    continue
                previous = tokens[start - 1] if start else ''
                if variant == 'negacion' and previous in NEGATION:
                    continue
                used.update(span)
                scores[label] += 2 if size > 1 else 1
                matches.append((label, ' '.join(pattern)))
    top = max(scores.values())
    leaders = [label for label, score in scores.items() if score == top]
    if not top:
        return 'neutral', 'sin señales', matches
    if len(leaders) > 1:
        return 'neutral', 'empate', matches
    return leaders[0], 'coincidencia', matches


@dataclass(frozen=True)
class Message:
    id: str
    original: str
    text: str
    label: str
    group: str = ''


def prepare(raw):
    """Respeta las particiones de origen y da prioridad a test en duplicados."""
    counts = {split: Counter() for split in SPLITS}
    candidates = {}
    mapping = dict(zip(LABELS, CLASSES))
    for split in SPLITS:
        rows = list(raw[split])
        counts[split]['originales'] = len(rows)
        candidates[split] = []
        for row in rows:
            labels = row['labels']
            text = row['text_es']
            if not labels or len(labels) != 1:
                counts[split]['cero_o_multiples_etiquetas'] += 1
            elif labels[0] not in mapping:
                counts[split]['otra_etiqueta'] += 1
            elif not isinstance(text, str) or not signature(text):
                counts[split]['vacio_o_sin_tokens'] += 1
            elif len(text.strip()) > MAX_CHARS:
                counts[split]['excede_280_caracteres'] += 1
            else:
                candidates[split].append(Message(
                    str(row['id']), row['text'] or '', text.strip(), mapping[labels[0]],
                    str(row.get('group') or ''),
                ))

    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def keys(message):
        result = [('id', message.id), ('es', signature(message.text))]
        if signature(message.original):
            result.append(('en', signature(message.original)))
        return result

    for message in itertools.chain.from_iterable(candidates.values()):
        message_keys = keys(message)
        for key in message_keys[1:]:
            parents[root(key)] = root(message_keys[0])

    by_key = {}
    groups = {}
    data = {split: [] for split in SPLITS}
    for split in reversed(SPLITS):
        for message in candidates[split]:
            key = root(('id', message.id))
            previous = by_key.get(key)
            if (message.group and message.group in groups and
                    groups[message.group] != split):
                counts[split]['grupo_en_otra_particion'] += 1
            elif previous:
                reason = 'duplicado_interno' if previous == split else 'duplicado_entre_particiones'
                counts[split][reason] += 1
            else:
                by_key[key] = split
                if message.group:
                    groups[message.group] = split
                data[split].append(message)
        counts[split]['conservados'] = len(data[split])
        counts[split].update(message.label for message in data[split])

    for field in ('id', 'group'):
        fields = [{getattr(m, field) for m in data[s] if getattr(m, field)} for s in SPLITS]
        assert all(a.isdisjoint(b) for a, b in itertools.combinations(fields, 2))
    for field in ('text', 'original'):
        fields = [{signature(getattr(m, field)) for m in data[s]} - {''} for s in SPLITS]
        assert all(a.isdisjoint(b) for a, b in itertools.combinations(fields, 2))
    return data, counts


def load_rows(directory):
    directory = Path(directory)
    from leer_parquet import read_goemotions

    try:
        import pyarrow.parquet as pq
    except ImportError:
        pq = None
    rows = {}
    checksums = {}
    for split, filename in FILES.items():
        path = directory / filename
        checksum = sha256(path)
        if checksum != DATA_SHA256[split]:
            raise ValueError(f'La versión o integridad de {filename} no coincide con el protocolo.')
        rows[split] = pq.read_table(path).to_pylist() if pq else read_goemotions(path)
        checksums[filename] = checksum
    return rows, checksums, 'pyarrow' if pq else 'lector incluido'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Tfidf:
    def fit(self, messages, min_df):
        df = Counter(term for text in messages for term in set(ngrams(text)))
        terms = sorted(term for term, frequency in df.items() if frequency >= min_df)
        self.vocabulary = {term: i for i, term in enumerate(terms)}
        self.idf = np.array([math.log((1 + len(messages)) / (1 + df[t])) + 1 for t in terms])
        return self

    def transform(self, messages):
        rows = []
        for text in messages:
            counts = Counter(self.vocabulary[t] for t in ngrams(text) if t in self.vocabulary)
            indices = np.array(sorted(counts), dtype=np.int32)
            values = np.array([1 + math.log(counts[i]) for i in indices]) * self.idf[indices]
            if len(values):
                values /= np.linalg.norm(values)
            rows.append((indices, values))
        return rows


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def pack(rows, indices):
    selected = [rows[i] for i in indices]
    positions = np.repeat(np.arange(len(selected)), [len(row[0]) for row in selected])
    columns = np.concatenate([row[0] for row in selected])
    values = np.concatenate([row[1] for row in selected])
    return positions, columns, values


def fit_model(messages, min_df, penalty, balanced, epochs=55):
    texts = [message.text for message in messages]
    y = np.array([CLASSES.index(message.label) for message in messages])
    vectorizer = Tfidf().fit(texts, min_df)
    if not vectorizer.vocabulary:
        raise ValueError('El entrenamiento no contiene suficientes términos.')
    rows = vectorizer.transform(texts)
    feature_count = len(vectorizer.vocabulary)
    class_count = len(CLASSES)
    weights = np.zeros((feature_count, class_count))
    bias = np.zeros(class_count)
    frequencies = np.bincount(y, minlength=class_count)
    if min(frequencies) == 0:
        raise ValueError('Todas las clases deben estar presentes en entrenamiento.')
    sample_weights = len(y) / (class_count * frequencies[y]) if balanced else np.ones(len(y))
    rng = np.random.default_rng(SEED)
    for epoch in range(epochs):
        rate = 0.45 / (1 + 0.035 * epoch)
        order = rng.permutation(len(y))
        for start in range(0, len(order), 128):
            selection = order[start:start + 128]
            row, column, value = pack(rows, selection)
            scores = np.broadcast_to(bias, (len(selection), class_count)).copy()
            np.add.at(scores, row, weights[column] * value[:, None])
            residual = softmax(scores)
            residual[np.arange(len(selection)), y[selection]] -= 1
            residual *= sample_weights[selection, None] / len(selection)
            weights *= 1 - rate * penalty
            np.add.at(weights, column, -rate * residual[row] * value[:, None])
            bias -= rate * residual.sum(axis=0)
    return vectorizer, weights, bias


def predict_model(model, texts):
    vectorizer, weights, bias = model
    return [
        CLASSES[int(np.argmax(bias + values @ weights[indices]))]
        for indices, values in vectorizer.transform(texts)
    ]


def metrics(reference, predictions):
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for truth, prediction in zip(reference, predictions, strict=True):
        matrix[CLASSES.index(truth), CLASSES.index(prediction)] += 1
    detail = {}
    for i, label in enumerate(CLASSES):
        hit, actual, predicted = (int(x) for x in (matrix[i, i], matrix[i].sum(), matrix[:, i].sum()))
        detail[label] = {
            'precision': hit / predicted if predicted else 0.0,
            'recall': hit / actual if actual else 0.0,
            'f1': 2 * hit / (actual + predicted) if actual + predicted else 0.0,
            'support': actual,
        }
    size = int(matrix.sum())
    return {
        'f1_macro': sum(d['f1'] for d in detail.values()) / len(CLASSES),
        'accuracy': int(matrix.trace()) / size if size else 0.0,
        'n': size, 'per_class': detail, 'matrix': matrix.tolist(),
    }
