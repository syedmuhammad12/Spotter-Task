import argparse
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def locate(folder, name):
    for parent in (folder, folder / 'data'):
        for spelling in (name, name.replace('_', '-')):
            candidate = parent / spelling
            if candidate.is_file():
                return candidate
    raise ValueError(f'Cannot locate {name} beneath {folder}')


def verify(folder, predictions):
    
    expected = ['load_id', 'predicted_rate']
    header, rows = read(predictions)
    th, template = read(locate(folder, 'validation_predictions_template.csv'))
    _, loads = read(locate(folder, 'validation.csv'))
    
    if header != expected or th != expected:
        raise ValueError('Expected exactly load_id,predicted_rate in the submission and template.')
    ids = [r['load_id'] for r in rows]
    if not (len(rows) == len(template) == len(loads) == len(set(ids)) == 12_000):
        raise ValueError('Expected exactly 12,000 unique predictions and 12,000 input rows.')
    if ids != [r['load_id'] for r in template] or set(ids) != {r['load_id'] for r in loads}:
        raise ValueError('IDs must match the input loads and follow the original template order.')
    for r in rows:
        if not r['load_id'] or None in r:
            raise ValueError('Blank ID or extra field found.')
        try:
            value = Decimal(r['predicted_rate'])
        except (TypeError, InvalidOperation) as exc:
            raise ValueError(f"Invalid prediction for {r['load_id']}") from exc
        if not value.is_finite() or value <= 0:
            raise ValueError(f"Non-finite or non-positive prediction for {r['load_id']}")
    
    print('PASS: exactly load_id,predicted_rate; all 12,000 unique input IDs in template order; all rates finite and positive.')


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='Original extracted assessment folder')
    parser.add_argument('--predictions', default=Path('validation_predictions.csv'), type=Path)
    args = parser.parse_args()
    try:
        verify(args.data, args.predictions)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'FAIL: {exc}\n')
