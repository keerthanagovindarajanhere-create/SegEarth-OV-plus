import os, random, shutil, sys
from pathlib import Path
root = sys.argv[1]; out = 'data/OpenEarthMap'; n = 300
names = [l.strip() for l in open(os.path.join(root, 'train.txt')) if l.strip()]
imgs = {p.name: p for p in Path(root).rglob('*.tif') if '/images/' in str(p)}
print('train.txt:', len(names), 'available:', sum(nm in imgs for nm in names))
names = sorted(nm for nm in names if nm in imgs)
random.Random(0).shuffle(names); names = sorted(names[:n])
for d in ('img_dir/tune', 'ann_dir/tune'): os.makedirs(os.path.join(out, d), exist_ok=True)
for nm in names:
    src = imgs[nm]
    shutil.copy(src, os.path.join(out, 'img_dir/tune', nm))
    shutil.copy(str(src).replace('/images/', '/labels/'), os.path.join(out, 'ann_dir/tune', nm))
print('copied', len(names))
