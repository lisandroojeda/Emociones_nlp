"""Ejecuta el protocolo y escribe métricas, predicciones y demo reproducibles."""
import argparse
from collections import Counter
import csv
from datetime import date
import itertools
import json
from pathlib import Path
import platform
from urllib.request import urlopen

import numpy as np

from emociones import (
    CLASSES, DATASET, DATA_URL, EXAMPLES, FILES, MAX_CHARS, PALETTE, ROOT, SEED,
    SPLITS, anonymize, fit_model, load_rows, metrics, predict_model, predict_rule,
    prepare, sha256, tokenize,
)


GRID = list(itertools.product((1, 2), (0.0001, 0.001, 0.01), (True, False)))
VARIANTS = ('negacion', 'simple')


def download_full(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for filename in FILES.values():
        path = directory / filename
        if not path.exists():
            with urlopen(DATA_URL + filename, timeout=90) as response:
                data = response.read()
            if not data.startswith(b'PAR1') or not data.endswith(b'PAR1'):
                raise ValueError(f'La descarga de {filename} no es un Parquet válido.')
            path.write_bytes(data)


def reference(messages):
    return [message.label for message in messages]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def csv_file(path, fieldnames, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def review_sample(messages, output):
    rng = np.random.default_rng(SEED)
    sample = []
    for label in CLASSES:
        choices = [m for m in messages if m.label == label]
        for index in sorted(rng.choice(len(choices), min(5, len(choices)), replace=False)):
            m = choices[index]
            sample.append({
                'id': m.id, 'original_en': anonymize(m.original),
                'traduccion_es': anonymize(m.text), 'referencia': label,
            })
    csv_file(output, ['id', 'original_en', 'traduccion_es', 'referencia'], sample)


def select_rules(validation):
    texts, y = [m.text for m in validation], reference(validation)
    scores = []
    for variant in VARIANTS:
        result = [predict_rule(text, variant)[0] for text in texts]
        scores.append({'variante': variant, 'f1_macro': metrics(y, result)['f1_macro']})
    return max(scores, key=lambda row: row['f1_macro'])['variante'], scores


def select_model(train, validation):
    texts, y = [m.text for m in validation], reference(validation)
    scores = []
    best_model = None
    best_score = -1
    for min_df, penalty, balanced in GRID:
        model = fit_model(train, min_df, penalty, balanced)
        score = metrics(y, predict_model(model, texts))['f1_macro']
        row = {'min_df': min_df, 'l2': penalty, 'balanceado': balanced, 'f1_macro': score}
        scores.append(row)
        print(f'Validación TF-IDF + RL {row}', flush=True)
        if score > best_score:
            best_model, best_score, best = model, score, row
    return best_model, best, scores


def export_demo(model, rule_variant, output):
    from emociones import COMPILED_RULES, NEGATION

    vectorizer, weights, bias = model
    payload = {
        'classes': CLASSES, 'palette': PALETTE, 'examples': EXAMPLES,
        'rules': COMPILED_RULES, 'negation': sorted(NEGATION),
        'rulesVariant': rule_variant, 'maxChars': MAX_CHARS,
        'terms': list(vectorizer.vocabulary), 'idf': vectorizer.idf.tolist(),
        'weights': weights.tolist(), 'bias': bias.tolist(),
    }
    data = json.dumps(payload, ensure_ascii=True, separators=(',', ':')).replace('<', '\\u003c')
    template = (ROOT / 'chat_plantilla.html').read_text(encoding='utf-8')
    (output / 'Chat_Emociones.html').write_text(template.replace('/*MODELO_JSON*/', data),
                                                  encoding='utf-8')


def run(data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    raw, checksums, reader = load_rows(data_dir)
    expected = {'train': 43410, 'validation': 5426, 'test': 5427}
    observed = {split: len(raw[split]) for split in SPLITS}
    if observed != expected:
        raise ValueError(f'Cantidad inesperada en los archivos de origen: {observed}')
    data, counts = prepare(raw)
    for split in SPLITS:
        missing_classes = set(CLASSES) - {m.label for m in data[split]}
        if missing_classes:
            raise ValueError(f'Faltan clases en {split}: {sorted(missing_classes)}')
    for split in SPLITS:
        if sum(counts[split][name] for name in (
            'cero_o_multiples_etiquetas', 'otra_etiqueta', 'vacio_o_sin_tokens',
            'excede_280_caracteres', 'grupo_en_otra_particion', 'duplicado_interno',
            'duplicado_entre_particiones', 'conservados',
        )) != counts[split]['originales']:
            raise ValueError(f'Los recuentos de {split} no cierran.')

    train, validation, test = (data[split] for split in SPLITS)
    review_sample(validation, output / 'muestra_auditoria_desarrollo.csv')
    variant, rule_scores = select_rules(validation)
    model, parameters, grid_scores = select_model(train, validation)
    protocol = {
        'dataset': DATASET, 'lector_parquet': reader,
        'sha256_datos': checksums, 'sha256_codigo': {
            name: sha256(ROOT / name) for name in ('emociones.py', 'evaluar.py', 'leer_parquet.py')
        },
        'fecha_ejecucion_local': str(date.today()),
        'python': platform.python_version(), 'numpy': np.__version__, 'semilla': SEED,
        'max_caracteres': MAX_CHARS, 'clases': CLASSES, 'soportes_y_filtros': counts,
        'reglas_elegidas': variant, 'reglas_validacion': rule_scores,
        'modelo_elegido': parameters, 'grilla_validacion': grid_scores,
        'epocas': 55, 'lote': 128, 'tamano_vocabulario': len(model[0].vocabulary),
    }
    write_json(output / 'protocolo_ejecutado.json', protocol)

    texts = [m.text for m in test]
    labels = reference(test)
    rule_results = [predict_rule(text, variant) for text in texts]
    rule_predictions = [row[0] for row in rule_results]
    model_predictions = predict_model(model, texts)
    scores = {
        'reglas': metrics(labels, rule_predictions),
        'supervisado': metrics(labels, model_predictions),
        'mayoria_train': metrics(labels, [Counter(reference(train)).most_common(1)[0][0]] * len(test)),
    }
    scores['diferencia_f1_macro'] = scores['supervisado']['f1_macro'] - scores['reglas']['f1_macro']
    write_json(output / 'metricas.json', scores)

    fieldnames = ['id', 'referencia', 'reglas', 'supervisado', 'motivo_reglas',
                  'coincidencias_reglas', 'tokens']
    rows = []
    for m, rule, ml in zip(test, rule_results, model_predictions, strict=True):
        predicted, reason, matches = rule
        rows.append({
            'id': m.id, 'referencia': m.label, 'reglas': predicted, 'supervisado': ml,
            'motivo_reglas': reason,
            'coincidencias_reglas': ', '.join(f'{label}={term}' for label, term in matches),
            'tokens': len(tokenize(m.text)),
        })
    csv_file(output / 'predicciones_test.csv', fieldnames, rows)
    # Los textos se conservan únicamente en una revisión local temporal.
    review = [dict(row, texto_es=anonymize(m.text), original_en=anonymize(m.original))
              for m, row in zip(test, rows, strict=True)]
    examples = [
        {'mensaje': text, 'reglas': predict_rule(text, variant)[0], 'supervisado': prediction}
        for text, prediction in zip(EXAMPLES, predict_model(model, EXAMPLES), strict=True)
    ]
    write_json(output / 'ejemplo_extremo_a_extremo.json', examples)
    export_demo(model, variant, output)
    return protocol, scores, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datos', type=Path, default=ROOT / 'datos')
    parser.add_argument('--salida', type=Path, default=ROOT / 'resultados')
    parser.add_argument('--descargar', action='store_true')
    parser.add_argument('--revision-local', type=Path)
    args = parser.parse_args()
    if args.descargar:
        download_full(args.datos)
    _, scores, review = run(args.datos, args.salida)
    if args.revision_local:
        write_json(args.revision_local, review)
    for name in ('reglas', 'supervisado', 'mayoria_train'):
        result = scores[name]
        print(f"{name:14} F1 macro {result['f1_macro']:.4f}  exactitud {result['accuracy']:.4f}  n={result['n']}")


if __name__ == '__main__':
    main()
