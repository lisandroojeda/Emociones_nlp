"""Compara el mismo clasificador con y sin datos adicionales en español."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from emociones import (
    CLASSES, MAX_CHARS, Message, fit_model, load_rows, metrics, predict_model,
    predict_rule, prepare, sha256, signature,
)
from evaluar import csv_file, write_json

ROOT = Path(__file__).resolve().parent
SOURCE_REVISION = '513a7e8bef7ef6370ac416ced97efba338c47c97'
SOURCE_HASH = {
    'train': '136e5a49e3fd0f270e40985b66c7c804cca649888a606ce47d0536082ea412d7',
    'dev': '3bd2d0cabe03fcd09cc1fc4b39b2e9b554f5170fc7ac5415449bc4f55b8d0b41',
    'test': 'e82f7295d0123fd2bfa420671005398a1305f7303c1719c65582a03d8750bd48',
}
FEATURES = ('anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise')
MAP = {'anger': 'enojo', 'joy': 'alegria', 'sadness': 'tristeza'}
SPANISH_CLASSES = ('alegria', 'enojo', 'tristeza')
SETTINGS = dict(min_df=2, penalty=0.0001, balanced=True, epochs=55)
RULE = 'negacion'


def load_spanish(directory, original_signatures):
    """Filtra primero y conserva cualquier duplicado en la partición posterior."""
    seen_ids = set()
    seen_texts = set(original_signatures)
    data = {}
    counts = {}
    for split in ('test', 'dev', 'train'):
        path = directory / f'{split}.csv'
        if sha256(path) != SOURCE_HASH[split]:
            raise ValueError(f'La integridad de {path.name} no coincide con la fuente fijada.')
        data[split] = []
        counts[split] = Counter()
        with path.open(encoding='utf-8-sig', newline='') as file:
            for row in csv.DictReader(file):
                counts[split]['originales'] += 1
                active = [label for label in FEATURES if row[label] == '1']
                text = row['text'].strip()
                key = signature(text)
                if len(active) > 1:
                    reason = 'multietiqueta'
                elif active and active[0] not in MAP:
                    reason = 'otra_emocion'
                elif not key or len(text) > MAX_CHARS:
                    reason = 'texto_fuera_de_alcance'
                elif row['id'] in seen_ids or key in seen_texts:
                    reason = 'duplicado'
                else:
                    label = MAP[active[0]] if active else 'neutral'
                    data[split].append(Message(row['id'], '', text, label))
                    seen_ids.add(row['id'])
                    seen_texts.add(key)
                    counts[split][label] += 1
                    reason = 'conservados'
                counts[split][reason] += 1
    return data, counts


def scores(reference, predicted, scored_classes):
    result = metrics(reference, predicted)
    result.pop('f1_macro')
    result['f1_macro'] = (
        sum(result['per_class'][label]['f1'] for label in scored_classes) / len(scored_classes)
    )
    matrix = np.asarray(result['matrix'])
    pos = [i for i, label in enumerate(CLASSES) if label != 'neutral']
    neutral = CLASSES.index('neutral')
    true_alarms = int(matrix[np.ix_(pos, pos)].sum())
    false_alarms = int(matrix[neutral, pos].sum())
    exact = int(matrix[pos, pos].sum())
    actual_emotion = int(matrix[pos].sum())
    predicted_emotion = true_alarms + false_alarms
    actual_neutral = int(matrix[neutral].sum())
    result.update(
        falsas_alarmas=false_alarms if actual_neutral else None,
        neutros=actual_neutral,
        recall_deteccion=true_alarms / actual_emotion if actual_emotion else 0.0,
        precision_emocion_exacta=exact / predicted_emotion if predicted_emotion else 0.0,
    )
    return result


def run(data_dir, out_dir):
    raw, _, reader = load_rows(data_dir)
    original, original_counts = prepare(raw)
    train = original['train']
    original_signatures = {signature(m.text) for messages in original.values() for m in messages}
    spanish, counts = load_spanish(data_dir / 'brighter', original_signatures)
    print(f'Entrenamiento original: {len(train)}. Adicional: {len(spanish["train"])}.', flush=True)
    base = fit_model(train, **SETTINGS)
    extended = fit_model(train + spanish['train'], **SETTINGS)
    results = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = (
        ('desarrollo_goemotions', original['validation'], CLASSES),
        ('dev', spanish['dev'], SPANISH_CLASSES),
        ('test', spanish['test'], SPANISH_CLASSES),
    )
    for split, subset, scored_classes in splits:
        texts = [m.text for m in subset]
        labels = [m.label for m in subset]
        predictions = {
            'reglas': [predict_rule(text, RULE)[0] for text in texts],
            'tfidf_original': predict_model(base, texts),
            'tfidf_ampliado': predict_model(extended, texts),
        }
        results[split] = {key: scores(labels, pred, scored_classes) for key, pred in predictions.items()}
        columns = ('id', 'referencia', *predictions)
        rows = (
            dict(zip(columns, (message.id, message.label, *(predictions[key][i] for key in predictions))))
            for i, message in enumerate(subset)
        )
        csv_file(out_dir / f'predicciones_{split}.csv', columns, rows)
    write_json(out_dir / 'metricas.json', {
        'revision': SOURCE_REVISION,
        'sha256': SOURCE_HASH,
        'orden_matriz': CLASSES,
        'clases_f1_macro': {split: classes for split, _, classes in splits},
        'original_train': original_counts['train'],
        'brighter': counts,
        'hiperparametros_fijos': SETTINGS,
        'reglas': RULE,
        'lector_goemotions': reader,
        'resultados': results,
    })
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'datos')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'resultados' / 'ampliacion')
    args = parser.parse_args()
    run(args.data_dir, args.out_dir)
