import csv
from pathlib import Path

SRC = Path('Data') / 'exercise.csv'
OUT = Path('Data') / 'exercise_clean.csv'
BACKUP = Path('Data') / 'exercise_backup.csv'

def clean():
    if not SRC.exists():
        print('Source file not found:', SRC)
        return
    # backup
    if not BACKUP.exists():
        SRC.replace(BACKUP)
        print('Backup created at', BACKUP)
    else:
        print('Backup already exists at', BACKUP)

    with open(BACKUP, 'r', encoding='utf-8', errors='ignore', newline='') as rf, \
         open(OUT, 'w', encoding='utf-8', newline='') as wf:
        reader = csv.reader(rf)
        writer = csv.writer(wf)
        header = next(reader)
        writer.writerow(header)
        expected = len(header)
        skipped = 0
        kept = 0
        for i, row in enumerate(reader, start=2):
            if len(row) == expected:
                writer.writerow(row)
                kept += 1
            else:
                skipped += 1
                if skipped <= 10:
                    print(f'Skipped line {i}: expected {expected}, got {len(row)}')

    # replace original with cleaned
    OUT.replace(SRC)
    print(f'Cleaning done. Kept {kept} rows, skipped {skipped} rows. Replaced original file.')

if __name__ == '__main__':
    clean()
