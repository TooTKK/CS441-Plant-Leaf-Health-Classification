import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score
from torchvision.models import resnet18

root = Path(sys.argv[1]).resolve()
work = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'runs' / 'domain_shift'))
from diagnose import OUT, half_size_leaf, photo, read_csv, solid_match

run = root / 'runs' / 'resnet18'
frozen = json.loads((run / 'final_evaluation/metrics.json').read_text())
config = json.loads((run / 'metrics.json').read_text())
checkpoint = run / 'best.pt'
manifest = root / 'metadata/final_evaluation.csv'
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == frozen['checkpoint_sha256']
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == frozen['manifest_sha256']
assert config['decision_threshold_diseased'] == 0.5

final = read_csv(manifest)
validation = read_csv(OUT / 'validation_masks.csv')
assert len(validation) == 90
val_manifest = {r['relative_path']:r for r in read_csv(root / 'metadata/val.csv')}
assert all(val_manifest[r['relative_path']]['label'] == '0' for r in validation)
crops = ['Apple', 'Grape', 'Tomato']
scenes = {}
for crop in crops:
    candidates = [r for r in final if r['species'] == crop and r['label'] == '0']
    assert len(candidates) == 8
    scenes[crop] = [(r['image_id'], photo(r['relative_path']).resize((256,256), Image.Resampling.BILINEAR))
                    for r in candidates]

torch.set_num_threads(6)
model = resnet18(weights=None, num_classes=2)
model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
model.to(memory_format=torch.channels_last).eval()
mean = torch.tensor(config['mean'])[None,:,None,None]
std = torch.tensor(config['std'])[None,:,None,None]
size = (config['image_size'],) * 2
case = {crop: next(r['relative_path'] for r in validation if r['species'] == crop) for crop in crops}
show_scene = {'Apple':'inat_565860132','Grape':'inat_457946788','Tomato':'inat_559577491'}
conditions = ['original','full_flat','full_scene','half_scene']
preview = {}
inputs, waiting, rows = [], [], []

@torch.inference_mode()
def flush():
    if not inputs:
        return
    data = torch.from_numpy(np.stack(inputs)).permute(0,3,1,2)
    scores = model((data.float() / 255 - mean) / std).softmax(1)[:,1].tolist()
    for r, score in zip(waiting,scores):
        r['p_diseased'] = score
        r['predicted_diseased'] = int(score > 0.5)
        rows.append(r)
    waiting.clear()
    inputs.clear()

def add(row, name, image, scene=''):
    pixels = image.resize(size, Image.Resampling.BILINEAR)
    record = dict(validation_image=row['relative_path'], crop=row['species'], scene_id=scene, condition=name)
    if row['relative_path'] == case[row['species']] and name in conditions and scene in ('',show_scene[row['species']]):
        preview[row['species'],name] = (pixels.copy(),record)
    inputs.append(np.asarray(pixels))
    waiting.append(record)
    if len(inputs) == 32:
        flush()

for sample in validation:
    leaf = photo(sample['relative_path'])
    with Image.open(OUT / sample['keep_mask']) as f:
        keep = f.convert('L')
    assert keep.size == leaf.size == (256,256)
    protected = np.asarray(keep) == 255
    replace_weight = 255 - np.asarray(keep)
    small, small_keep = half_size_leaf(leaf, keep)
    add(sample,'original',leaf)
    for image_id, scene in scenes[sample['species']]:
        flat = solid_match(scene,replace_weight)
        full_flat = Image.composite(leaf,flat,keep)
        full_scene = Image.composite(leaf,scene,keep)
        assert np.array_equal(np.asarray(full_flat)[protected], np.asarray(full_scene)[protected])
        add(sample,'full_flat',full_flat,image_id)
        add(sample,'full_scene',full_scene,image_id)
        add(sample,'half_flat',Image.composite(small,flat,small_keep),image_id)
        add(sample,'half_scene',Image.composite(small,scene,small_keep),image_id)
flush()

previous = {r['relative_path']:r for r in read_csv(run / 'val_predictions.csv')}
original = [r for r in rows if r['condition'] == 'original']
assert len(original) == 90 and all(r['predicted_diseased'] == int(previous[r['validation_image']]['predicted_label']) for r in original)
groups = defaultdict(list)
for r in rows:
    groups[r['condition']].append(r)

def summarize(records):
    n = len(records)
    d = sum(r['predicted_diseased'] for r in records)
    return dict(count=n,called_diseased=d,called_diseased_fraction=d/n,
                median_p_diseased=float(np.median([r['p_diseased'] for r in records])))

preds = read_csv(run / 'final_evaluation/predictions.csv')
assert len(preds) == 48 and all(r['predicted_label'] == '1' for r in preds)
final_disease = np.array([int(r['true_label']) for r in preds])
final_scores = np.array([float(r['p_diseased']) for r in preds])
out = work / 'field_context'
out.mkdir(exist_ok=True)
with (out/'paired_scores.csv').open('w',encoding='utf-8',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
report = {
    'checkpoint_sha256':frozen['checkpoint_sha256'], 'final_manifest_sha256':frozen['manifest_sha256'],
    'method': {
        'leaf_sample':'The 90 previously sampled PlantVillage healthy validation photos with existing foreground keep masks, 30 per crop.',
        'distinct_validation_leaf_ids':len({val_manifest[r['relative_path']]['leaf_id'] for r in validation}),
        'scene_sample':'All 24 apparently healthy final-evaluation photos, eight per crop. Every validation photo was paired with all eight scenes of its crop. Scenes include other foliage and objects.',
        'repetitions':'Each full and half-size condition contains the same 720 leaf-scene pairings. The experimental unit is a pairing and validation photos and field scenes are reused.',
        'flat':'Uniform background matching mean RGB in the replacement region of the corresponding scene at full size. The same color was kept for the half-size condition.',
        'full':'The original validation photo pixels were retained in the saved leaf mask, including its margin and feathered outer band. The mean-color and real-scene versions have identical pixels inside the protected mask.',
        'half':'Resize the original leaf plus mask to half the width and height about its centroid and composite onto the same backdrop. See runs/domain_shift/diagnose.py.',
        'inference':'Fixed epoch 6 checkpoint in eval mode, CPU float32, original RGB preprocessing and threshold p(disease) > 0.5. These are post-evaluation diagnostic composites.',
    },
    'by_condition':{k:summarize(rs) for k,rs in groups.items()},
    'by_species':{s:{k:summarize([r for r in rs if r['crop'] == s]) for k,rs in groups.items()} for s in crops},
    'validation_original_decisions_matching_saved_evaluation':len(original),
    'final_roc_auc_from_saved_probabilities':float(roc_auc_score(final_disease,final_scores)),
    'final_score_distributions':{name:{'count':int((final_disease==lab).sum()),'min':float(final_scores[final_disease==lab].min()),
                                        'median':float(np.median(final_scores[final_disease==lab])),
                                        'above_0_99':int((final_scores[final_disease==lab]>0.99).sum())}
                                 for name,lab in [('apparently_healthy',0),('diseased',1)]},
}
assert {k:len(v) for k,v in groups.items()} == dict(original=90, full_flat=720, full_scene=720, half_flat=720, half_scene=720)
pairs = defaultdict(dict)
for row in rows:
    if row['scene_id']:
        pairs[row['validation_image'],row['scene_id']][row['condition']] = row['predicted_diseased']
assert len(pairs)==720 and all(len(p)==4 for p in pairs.values())
report['paired_flips']={}
for first,second in [('full_flat','full_scene'),('full_scene','half_scene'),('half_flat','half_scene')]:
    counts=Counter((p[first],p[second]) for p in pairs.values())
    report['paired_flips'][first+'__'+second]={'healthy_to_diseased':counts[0,1],'diseased_to_healthy':counts[1,0]}
ids = {r['image_id']:r for r in final}
report['illustration_credits']={}
for crop in crops:
    r=ids[show_scene[crop]]
    report['illustration_credits'][crop]={
        'validation_foreground':case[crop],'validation_image_source':'PlantVillage, CC BY-SA 3.0',
        'field_photo':r['image_id'],'field_photo_url':r['photo_page_url'],
        'field_creator':r['attribution'],'field_license':r['license_url'],
        'changes':'Masked validation leaf composited onto field scene, or flat color derived from that scene. Final column reduces leaf width and height by half.'}
(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print('conditions',json.dumps(report['by_condition']), 'paired flips',json.dumps(report['paired_flips']),flush=True)

font_dir=Path('/usr/share/fonts/truetype/dejavu')
def font(s,bold=False):
    return ImageFont.truetype(str(font_dir/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),s)
w,h=1120,840
sheet=Image.new('RGB',(w,h),'white')
draw=ImageDraw.Draw(sheet)
headers=['Validation original','Matched flat color','Field scene','Half-size leaf on scene']
for j,head in enumerate(headers):
    draw.text((104+248*j,12),head,font=font(17,True),fill='#18221e')
for i,crop in enumerate(crops):
    y=48+245*i
    draw.text((12,y+90),crop,font=font(17,True),fill='#18221e')
    for j,key in enumerate(conditions):
        pixels,r=preview[crop,key]
        x=104+248*j
        sheet.paste(pixels.resize((208,208),Image.Resampling.BILINEAR),(x,y))
        draw.text((x,y+213),'P(disease) '+format(r['p_diseased'],'.4f'),font=font(15),fill='#203028')
draw.text((12,789),'Validation leaves: PlantVillage (CC BY-SA 3.0). Backgrounds: Thomas Gyselinck, Ross Krisztina, Henry Miller (CC BY 4.0).',font=font(14),fill='#363d39')
draw.text((12,812),'Diagnostic composites. See summary.json for image IDs, source links, mask and scaling details.',font=font(14),fill='#363d39')
sheet.save(out/'paired_examples.png')
