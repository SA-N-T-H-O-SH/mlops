"""
Wildlife Intrusion Detection - Dataset Preparation
Merges the original forest-animals dataset with extra Roboflow datasets into
data/merged/, keeping only the classes we need and capping images per class.

Usage:
    python prepare_dataset.py <wildsense_dir> <elephants19_dir>
where each dir is an extracted Roboflow YOLOv8 export (contains data.yaml).
"""

import glob
import hashlib
import os
import random
import shutil
import sys
from collections import Counter, defaultdict

import yaml

# Final class list (index = class ID). Must match data/data.yaml.
CLASSES = ['fox', 'rabbit', 'moose', 'person', 'wolf', 'bear',
           'elephant', 'leopard', 'tiger', 'wild_boar', 'monkey',
           'dog', 'cow', 'goat']

# Per source dataset: source class name -> final class name (unlisted classes are dropped)
SOURCES = {
    'forest': {n: n for n in ['fox', 'rabbit', 'moose', 'person', 'wolf', 'bear']},
    'wildsense': {
        'Elephant': 'elephant', 'Leopard': 'leopard', 'Tiger': 'tiger',
        'WildBoar': 'wild_boar', 'Monkey': 'monkey',
        'Human': 'person', 'person': 'person',
        'dog': 'dog', 'gaurd dog': 'dog', 'goat': 'goat',
    },
    'elephants19': {
        'elephant': 'elephant', 'pig': 'wild_boar',  # 'pig' is wild boar on camera traps
        'cow': 'cow', 'person': 'person',
    },
}

# Max images per (source, class) - keeps classes balanced and training fast
CAPS = {
    'wildsense': {'elephant': 450, 'tiger': 850, 'person': 350, 'dog': 450, 'goat': 400},
    'elephants19': {'elephant': 450, 'person': 150},
}

# Sources exported with Roboflow augmentation (several copies of each photo)
AUGMENTED = {'elephants19'}

OUT = 'data/merged'
SPLITS = {'train': 0.8, 'valid': 0.1, 'test': 0.1}


def photo_id(path):
    """Roboflow names augmented copies '<photo>.rf.<hash>' - group them by <photo>"""
    return os.path.basename(path).split('.rf.')[0]


def pick_split(source, pid):
    """Deterministic split by original photo, so copies never leak across splits"""
    h = int(hashlib.md5(f'{source}/{pid}'.encode()).hexdigest(), 16) % 1000 / 1000
    return 'train' if h < SPLITS['train'] else 'valid' if h < SPLITS['train'] + SPLITS['valid'] else 'test'


def to_box(values):
    """Convert a polygon (segmentation) label to a YOLO box; boxes pass through"""
    if len(values) == 4:
        return values
    xs, ys = values[0::2], values[1::2]
    x0, x1, y0, y1 = max(min(xs), 0), min(max(xs), 1), max(min(ys), 0), min(max(ys), 1)
    return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


def load_source(name, root, names):
    """Return {photo_id: [(image_path, [label lines in final class IDs])]}"""
    mapping = SOURCES[name]
    photos = defaultdict(list)
    # Index images by filename stem once (globbing per label file is very slow on big folders)
    images = {os.path.join(os.path.dirname(os.path.dirname(p)), 'labels',
                           os.path.splitext(os.path.basename(p))[0]): p
              for p in glob.glob(f'{root}/*/images/*')}
    for lf in glob.glob(f'{root}/*/labels/*.txt'):
        lines = []
        for line in open(lf).read().splitlines():
            p = line.split()
            if len(p) < 5 or names[int(p[0])] not in mapping:
                continue
            box = to_box([float(v) for v in p[1:]])
            cid = CLASSES.index(mapping[names[int(p[0])]])
            lines.append(f"{cid} {' '.join(f'{v:.6f}' for v in box)}")
        img = images.get(os.path.join(os.path.dirname(os.path.dirname(lf)), 'labels',
                                      os.path.basename(lf)[:-4]))
        if img:
            photos[photo_id(lf)].append((img, lines))
    return photos


def main(wildsense_dir, elephants19_dir):
    random.seed(0)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for s in SPLITS:
        os.makedirs(f'{OUT}/{s}/images'); os.makedirs(f'{OUT}/{s}/labels')

    sources = [
        ('forest', 'data', CLASSES[:6]),
        ('wildsense', wildsense_dir, yaml.safe_load(open(f'{wildsense_dir}/data.yaml'))['names']),
        ('elephants19', elephants19_dir, yaml.safe_load(open(f'{elephants19_dir}/data.yaml'))['names']),
    ]
    totals = Counter()
    for name, root, names in sources:
        photos = load_source(name, root, names)
        caps = CAPS.get(name, {})
        used = Counter()
        pids = sorted(photos); random.shuffle(pids)
        for pid in pids:
            copies = photos[pid]
            # Elephants_19 was exported with 3 augmented copies per photo - keep one
            if name in AUGMENTED:
                copies = copies[:1]
            classes = {CLASSES[int(l.split()[0])] for _, lines in copies for l in lines}
            if name != 'forest':
                if not classes:
                    continue  # nothing we want in this photo
                # Take the photo only if at least one of its classes is still under its cap
                if all(used[c] >= caps.get(c, float('inf')) for c in classes):
                    continue
            for c in classes:
                used[c] += 1
            split = pick_split(name, pid)
            for img, lines in copies:
                base = f"{name}_{os.path.basename(img).rsplit('.', 1)[0]}"
                shutil.copy2(img, f"{OUT}/{split}/images/{base}{os.path.splitext(img)[1]}")
                with open(f'{OUT}/{split}/labels/{base}.txt', 'w') as f:
                    f.write('\n'.join(lines) + ('\n' if lines else ''))
                for l in lines:
                    totals[(split, CLASSES[int(l.split()[0])])] += 1
        print(f'{name}: photos used per class {dict(used)}')

    print(f"\n{'class':10s} {'train':>6s} {'valid':>6s} {'test':>6s}   (boxes)")
    for c in CLASSES:
        print(f"{c:10s} {totals[('train', c)]:6d} {totals[('valid', c)]:6d} {totals[('test', c)]:6d}")
    for s in SPLITS:
        print(f'{s}: {len(os.listdir(f"{OUT}/{s}/images"))} images')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
