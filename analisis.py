"""Resume la diferencia pareada de F1 y el desempeño por longitud del mensaje."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emociones import CLASSES, ROOT, SEED, metrics


def f1_from_codes(codes, class_count):
    matrix = np.bincount(codes, minlength=class_count ** 2).reshape(class_count, class_count)
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(class_count),
                   where=denominator != 0)
    return float(f1.mean())


def analyze(path):
    with path.open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    class_count = len(CLASSES)
    truth = np.array([CLASSES.index(row['referencia']) for row in rows])
    codes = {
        name: truth * class_count + [CLASSES.index(row[name]) for row in rows]
        for name in ('supervisado', 'reglas')
    }
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(2000):
        sample = rng.integers(len(rows), size=len(rows))
        boot.append(f1_from_codes(codes['supervisado'][sample], class_count)
                    - f1_from_codes(codes['reglas'][sample], class_count))

    ranges = [
        ('hasta 5 tokens', [r for r in rows if int(r['tokens']) <= 5]),
        ('6 a 12 tokens', [r for r in rows if 6 <= int(r['tokens']) <= 12]),
        ('13 tokens o más', [r for r in rows if int(r['tokens']) >= 13]),
    ]
    return {
        'bootstrap_pareado': {
            'replicas': len(boot), 'semilla': SEED,
            'percentiles_2_5_y_97_5': np.quantile(boot, [0.025, 0.975]).tolist(),
            'unidad': 'mensaje',
        },
        'longitud_descriptiva': [
            {'segmento': label, 'n': len(subset), **{
                name: metrics([r['referencia'] for r in subset],
                              [r[name] for r in subset])['f1_macro']
                for name in codes
            }}
            for label, subset in ranges
        ],
        'sin_senales_reglas': sum(r['motivo_reglas'] == 'sin señales' for r in rows),
        'empates_reglas': sum(r['motivo_reglas'] == 'empate' for r in rows),
        'ambos_aciertan': sum(r['referencia'] == r['reglas'] == r['supervisado'] for r in rows),
        'solo_reglas_acierta': sum(r['referencia'] == r['reglas'] != r['supervisado'] for r in rows),
        'solo_supervisado_acierta': sum(r['referencia'] == r['supervisado'] != r['reglas'] for r in rows),
        'ambos_fallan': sum(r['referencia'] not in (r['reglas'], r['supervisado']) for r in rows),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resultados', type=Path, default=ROOT / 'resultados')
    options = parser.parse_args()
    value = analyze(options.resultados / 'predicciones_test.csv')
    text = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    (options.resultados / 'analisis_complementario.json').write_text(text, encoding='utf-8')
    print(text)
