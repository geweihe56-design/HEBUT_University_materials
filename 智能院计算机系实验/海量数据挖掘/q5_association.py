from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from itertools import combinations
from collections import Counter
import csv

ROOT = Path(__file__).resolve().parent / 'results' / 'q5'
ROOT.mkdir(parents=True, exist_ok=True)
URL = 'https://archive.ics.uci.edu/static/public/2/adult.zip'
FEATURES = ['workclass', 'education', 'marital-status','occupation', 'relationship', 'race', 'sex']
INDEX = [1, 3, 5, 6, 7, 8, 9]
MIN_SUPPORT, MIN_CONFIDENCE = 0.05, 0.80

def main():
    archive = ROOT / 'adult.zip'
    if not archive.exists():
        archive.write_bytes(urlopen(URL, timeout=60).read())
    transactions = []
    total = high = missing = 0
    with ZipFile(archive) as z:
        for name in ['adult.data', 'adult.test']:
            lines = z.read(name).decode('ascii').splitlines()
            for row in csv.reader(lines, skipinitialspace=True):
                if len(row) != 15:
                    continue  # 跳过空行和测试集首行说明
                row = [v.strip() for v in row]
                total += 1
                if row[-1].rstrip('.') != '>50K':
                    continue
                high += 1
                values = [row[i] for i in INDEX]
                if '?' in values:
                    missing += 1
                    continue
                transactions.append(tuple(sorted(
                    f'{f}={v}' for f, v in zip(FEATURES, values))))
    n = len(transactions)
    counts = Counter()

    for t in transactions:
        for k in range(1, 8):
            counts.update(combinations(t, k))
    frequent = {s: c for s, c in counts.items()
                if c / n >= MIN_SUPPORT}
    rules = []
    for items, count in frequent.items():
        for k in range(1, len(items)):
            for a in combinations(items, k):
                b = tuple(x for x in items if x not in a)
                support = count / n
                confidence = count / counts[a]
                lift = confidence / (counts[b] / n)
                if confidence < MIN_CONFIDENCE or lift <= 1:
                    continue
                rules.append(dict(a=list(a), b=list(b), count=count,
                    support=support, confidence=confidence, lift=lift))
    # 全精度排序；并列时依次比较置信度、支持度、规则长度、字典序。
    rules.sort(key=lambda r: (-r['lift'], -r['confidence'],
        -r['support'], len(r['a'])+len(r['b']), r['a'], r['b']))
    top = rules[:10]
    # 对前10条直接扫描事务复算，独立于子集计数过程。
    for r in top:
        a, b = set(r['a']), set(r['b'])
        na = sum(a <= set(t) for t in transactions)
        nb = sum(b <= set(t) for t in transactions)
        nab = sum(a | b <= set(t) for t in transactions)
        assert nab == r['count']
        assert abs(nab/na - r['confidence']) < 1e-12
        assert abs(nab*n/(na*nb) - r['lift']) < 1e-12
    export_results(top, n)
    print(f'total={total}, income>50K={high}, missing={missing}, N={n},frequent={len(frequent)}, rules={len(rules)}')
    print('All top-10 direct-count checks passed.')

def export_results(top, n):
    from PIL import Image, ImageDraw, ImageFont
    fields = ['rank', 'antecedent', 'consequent', 'count','support', 'confidence', 'lift']
    with (ROOT / 'top10_rules.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(top, 1):
            writer.writerow(dict(rank=i, antecedent=' & '.join(r['a']),
                consequent=' & '.join(r['b']), count=r['count'],
                support=r['support'], confidence=r['confidence'], lift=r['lift']))
    im = Image.new('RGB', (1400, 920), 'white')
    draw = ImageDraw.Draw(im)
    font_path = 'C:/Windows/Fonts/arial.ttf'
    font = ImageFont.truetype(font_path, 24)
    title_font = ImageFont.truetype(font_path, 32)
    draw.text((45, 25), 'Adult >50K: Top 10 association rules',font=title_font, fill='black')
    draw.text((45, 80), f'N={n} | support >={MIN_SUPPORT:.0%} | 'f'confidence >={MIN_CONFIDENCE:.0%} | lift >1',font=font, fill='black')
    draw.text((45, 125), 'Rank                      Lift (axis starts at 0)                                                    Lift                    Support              Confidence',font=font, fill='black')
    for i, r in enumerate(top):
        y = 185 + i * 63
        draw.text((50, y), str(i + 1), font=font, fill='black')
        draw.rectangle((150, y, 150 + r['lift']/12 * 620, y + 32),fill='#396c9e')
        draw.text((785, y), f"{r['lift']:.6f}", font=font, fill='black')
        draw.text((1010, y), f"{r['support']:.2%}", font=font, fill='black')
        draw.text((1200, y), f"{r['confidence']:.2%}", font=font, fill='black')
    im.save(ROOT / 'association_rules.png')

if __name__ == '__main__':
    main()