"""Replot Figures 2–9; never train or tune a model.

Author: Mustafa Mulla
Date: 4 December 2026

Figures 2–4 use explicitly supplied aggregate summaries. Figures 5, 6, 8,
and 9 are calculated from out-of-fold predictions. Figure 7 additionally
requires the MRI cache and held-out attention maps. No patient data ship
with this module. See docs/FIGURE_REPRODUCTION.md for input formats.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
from metrics import aggregate, scores, NAMES

PROB = ['Probability_' + name for name in NAMES]
STEMS = {'tgcvit': 'TG_CViTNet', 'vgg16': 'VGG16_Baseline',
         'direct_fusion': 'CNN_ViT_Concat'}
MODEL_DIRS = {'tgcvit': 'tgcvit_original', 'vgg16': 'vgg16_original',
              'direct_fusion': 'direct_fusion'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def validate_rows(rows):
    """Reject partial OOF, duplicate slices, and patient overlap across folds."""
    assert len(rows) == 3064, 'Expected all 3,064 held-out slices.'
    indices = [int(r['Dataset_Index']) for r in rows]
    assert sorted(indices) == list(range(3064)), 'Missing/duplicate dataset indices.'
    patients = {}
    for r in rows:
        pid = str(r['Patient_ID'])
        identity = (int(r['Fold']), int(r['True_Label']))
        assert identity[0] in range(1, 6) and identity[1] in range(3)
        assert patients.setdefault(pid, identity) == identity, 'Patient overlaps test folds or labels.'
    assert len(patients) == 233 and {v[0] for v in patients.values()} == set(range(1, 6))
    y = np.array([int(r['True_Label']) for r in rows])
    p = np.array([[float(r[k]) for k in PROB] for r in rows])
    scores(y, p)  # Also validates probability shape/range/sums.
    assert np.array_equal(p.argmax(1), [int(r['Predicted_Label']) for r in rows])
    for r in rows:
        if 'Attention_Dice' in r:
            assert np.isfinite(float(r['Attention_Dice'])) and 0 <= float(r['Attention_Dice']) <= 1
    return rows


def load_predictions(args, key):
    if args.results:
        paths = sorted((args.results / MODEL_DIRS[key]).glob('fold*/result.json'))
        if not paths: return None, []
        records = [json.loads(p.read_text()) for p in paths]
        assert sorted(r['fold'] for r in records) == [1, 2, 3, 4, 5]
        rows = []
        for r in records:
            assert r['scope'] == 'original protocol outer test', 'Smoke/development predictions are not publication inputs.'
            d = r['slice_predictions']
            for i, index in enumerate(d['dataset_index']):
                rows.append(dict(Fold=r['fold'], Dataset_Index=index, Patient_ID=str(d['patient_id'][i]),
                                 True_Label=d['truth'][i], Predicted_Label=int(np.argmax(d['probabilities'][i])),
                                 **dict(zip(PROB, d['probabilities'][i]))))
    else:
        paths = [args.archive / (STEMS[key] + '_All_OOF_Slice_Predictions.csv')] if args.archive else []
        if not paths or not paths[0].is_file(): return None, []
        rows = read_csv(paths[0])
    return validate_rows(rows), paths


def arrays(rows):
    return (np.array([str(r['Patient_ID']) for r in rows]),
            np.array([int(r['True_Label']) for r in rows]),
            np.array([[float(r[k]) for k in PROB] for r in rows]))


def save(fig, output, number):
    for ext in ('pdf', 'png'):
        fig.savefig(output / f'figure_{number}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def summary_figures(summary, output):
    # Summary replotting does not claim to reconstruct training or image-wise folds.
    fig, ax = plt.subplots(figsize=(6.8, 4.9))
    for i, row in enumerate(summary['figure2']):
        mean, sd = np.array(row['mean']), np.array(row['sample_sd'])
        ax.errorbar([0, 1], mean, yerr=sd, marker=['o', 's'][i], capsize=5, linewidth=2, label=row['model'])
        for j, value in enumerate(mean):
            ax.annotate(f'{value:.2f}', (j, value), xytext=((-18 if i == 0 else 18), 12),
                        textcoords='offset points', ha='right' if i == 0 else 'left')
        ax.text(.5, 89.7 + 3.3*i, f"{row['model']}: −{mean[0]-mean[1]:.2f} pp",
                ha='center', bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
    ax.set(xticks=[0, 1], xticklabels=['Image-wise', 'Patient-disjoint'], ylabel='Slice accuracy (%)',
           xlim=(-.2, 1.2), ylim=(80, 101))
    ax.legend(frameon=False, loc='lower left'); ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); save(fig, output, 2)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    rows = summary['figure3']; values = [r['patient_accuracy'] for r in rows]
    bars = ax.bar(range(len(rows)), values)
    ax.bar_label(bars, fmt='%.2f', padding=4)
    ax.set(xticks=range(len(rows)), xticklabels=[r['model'] for r in rows],
           ylabel='Patient-level accuracy (%)', ylim=(70, 95))
    ax.tick_params(axis='x', labelrotation=15); ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); save(fig, output, 3)
    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    for i, row in enumerate(summary['figure4']):
        bars = ax.bar(np.arange(3)+(i-.5)*.35, row['sensitivity'], .35, label=row['model'])
        ax.bar_label(bars, fmt='%.1f', padding=3)
    ax.set(xticks=range(3), xticklabels=NAMES, ylabel='Slice class sensitivity (%)', ylim=(60, 104))
    ax.legend(frameon=False, loc='upper left', ncol=2); ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); save(fig, output, 4)


def discrimination(rows, output):
    _, y, p = arrays(rows)
    cm = confusion_matrix(y, p.argmax(1), labels=[0, 1, 2]); norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5.3))
    im = ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04, label='Proportion')
    ax.set(xticks=range(3), yticks=range(3), xticklabels=NAMES, yticklabels=NAMES,
           xlabel='Predicted class', ylabel='True class')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{cm[i,j]}\n({norm[i,j]*100:.1f}%)', ha='center', va='center',
                    color='white' if norm[i,j] > .5 else 'black')
    fig.tight_layout(); save(fig, output, 5)
    fig, ax = plt.subplots(figsize=(6.2, 5.2)); curves = []; class_auc = {}
    for i, name in enumerate(NAMES):
        fpr, tpr, _ = roc_curve(y == i, p[:, i]); curves.append((fpr, tpr))
        class_auc[name] = float(auc(fpr, tpr))
        ax.plot(fpr, tpr, label=f'{name} (AUC={class_auc[name]:.3f})')
    x = np.unique(np.concatenate([c[0] for c in curves]))
    mean = np.mean([np.interp(x, *c) for c in curves], axis=0)
    macro = float(auc(x, mean))
    ax.plot(x, mean, '--', linewidth=2.4, label=f'Macro-average (AUC={macro:.3f})')
    ax.plot([0, 1], [0, 1], ':', color='gray')
    ax.set(xlabel='False positive rate', ylabel='True positive rate', xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc='lower right', frameon=False); ax.grid(alpha=.2)
    fig.tight_layout(); save(fig, output, 6)
    return {'confusion_matrix': cm.tolist(), 'class_auc': class_auc, 'macro_interpolated_auc': macro}


def localization_association(rows, output):
    ids, y, p = arrays(rows); patient_ids, truth, means = aggregate(ids, y, p)
    dice = np.array([np.mean([float(r['Attention_Dice']) for r in rows if str(r['Patient_ID']) == pid])
                     for pid in patient_ids])
    correct = means.argmax(1) == truth; groups = [dice[correct], dice[~correct]]
    assert all(len(g) for g in groups), 'Both correct and incorrect patients are needed.'
    rng = np.random.default_rng(2029); differences = []
    for _ in range(10000):
        idx = rng.integers(0, len(dice), size=len(dice)); c = correct[idx]
        if c.any() and (~c).any(): differences.append(dice[idx][c].mean() - dice[idx][~c].mean())
    ci = np.percentile(differences, [2.5, 97.5]); delta = groups[0].mean() - groups[1].mean()
    fig, ax = plt.subplots(figsize=(5.3, 4.8))
    ax.boxplot(groups, tick_labels=[f'Correct\n(n={len(groups[0])})', f'Incorrect\n(n={len(groups[1])})'],
               showmeans=True, showfliers=False)
    rng = np.random.default_rng(100)
    for pos, group in enumerate(groups, 1): ax.scatter(rng.normal(pos, .035, len(group)), group, alpha=.35, s=14)
    ax.text(1.5, .98, f'Δ Dice = {delta:+.3f}\n95% CI [{ci[0]:.3f}, {ci[1]:.3f}]', ha='center', va='top')
    ax.set(ylabel='Patient-level mean Dice', ylim=(0, 1.08)); ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); save(fig, output, 8)
    return {'correct_n':len(groups[0]), 'incorrect_n':len(groups[1]),
            'correct_mean':float(groups[0].mean()), 'incorrect_mean':float(groups[1].mean()),
            'observed_difference':float(delta), 'bootstrap_mean':float(np.mean(differences)),
            'bootstrap_ci':ci.tolist(), 'bootstrap_samples':10000, 'bootstrap_seed':2029}


def calibration(predictions, output):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout='constrained'); report = {}
    for name, rows in predictions.items():
        ids, y, p = aggregate(*arrays(rows))
        report[name] = scores(y, p)
        bins = report[name]['top_label_calibration']['bins']
        axes[0].plot([b['probability'] for b in bins], [b['observed'] for b in bins], '-o', label=name)
    for c, name in enumerate(NAMES):
        bins = report['tgcvit']['classes'][name]['calibration']['bins']
        axes[c+1].plot([b['probability'] for b in bins], [b['observed'] for b in bins], '-', linewidth=1)
        axes[c+1].scatter([b['probability'] for b in bins], [b['observed'] for b in bins],
                          s=[12+2*b['n'] for b in bins])
        for b in bins:
            axes[c+1].annotate(str(b['n']), (b['probability'], b['observed']),
                              xytext=(3, 5), textcoords='offset points', fontsize=8)
        axes[c+1].set_title(f'({chr(98+c)}) {name} (one-vs-rest)')
    axes[0].set_title('(a) Top-label reliability'); axes[0].legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.plot([0,1], [0,1], 'k--', linewidth=1)
        ax.set(xlim=(-.02,1.02), ylim=(-.02,1.06), xlabel='Mean predicted probability', ylabel='Observed frequency')
    save(fig, output, 9)
    return report


def examples(rows, args):
    """Use fixed quantiles, never visually cherry-pick or substitute a fold."""
    # Dataset_Index is meaningful only in the exact original cache order.
    hashes = json.loads(Path(__file__).with_name('figure_cache_hashes.json').read_text())
    for name, expected in hashes.items():
        assert sha(args.data/name) == expected, f'Cache hash mismatch: {name}'
    correct = [r for r in rows if int(r['True_Label']) == int(r['Predicted_Label'])]
    incorrect = [r for r in rows if int(r['True_Label']) != int(r['Predicted_Label'])]
    selected = []
    for block, q, title in [(correct,.9,'High Dice / Correct'), (correct,.5,'Median Dice / Correct'),
                             (incorrect,.1,'Low Dice / Incorrect')]:
        assert block
        target = np.quantile([float(r['Attention_Dice']) for r in block], q)
        row = min(block, key=lambda r:abs(float(r['Attention_Dice'])-target))
        selected.append((row, title))
    images = np.load(args.data/'images.npy', mmap_mode='r'); masks = np.load(args.data/'masks.npy', mmap_mode='r')
    assert images.shape == masks.shape == (3064, 224, 224)
    if args.data.joinpath('patient_ids.npy').exists():
        cache_ids = np.load(args.data/'patient_ids.npy', allow_pickle=False).astype(str)
        assert all(cache_ids[int(r['Dataset_Index'])] == str(r['Patient_ID']) for r in rows)
    fig, axes = plt.subplots(3, 4, figsize=(11.5, 8.6)); provenance = []; sources = []
    for col, title in enumerate(['MRI','Reference mask','Predicted tumor attention','Attention overlay']):
        axes[0,col].set_title(title, fontsize=11)
    model = None; loaded_fold = None
    for j, (row, title) in enumerate(selected):
        index, fold = int(row['Dataset_Index']), int(row['Fold'])
        recomputed_pred = None
        if args.attention:
            path = args.attention/f'fold{fold}'/'attention.npz'
            with np.load(path, allow_pickle=False) as maps:
                positions = np.flatnonzero(maps['dataset_index'] == index)
                assert len(positions) == 1, 'Selected example missing from its held-out attention file.'
                attention = maps['attention'][positions[0]]
                if 'probabilities' in maps:
                    recomputed_pred = int(maps['probabilities'][positions[0]].argmax())
        else:
            # Optional three-example inference only; no training or model selection.
            import tensorflow as tf
            from original_models import build_model
            path = args.checkpoints/f'TumorGuided_Concat_Fold_{fold}.weights.h5'
            if loaded_fold != fold:
                if model is not None: del model
                tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(42)
                tf.keras.mixed_precision.set_global_policy('float32')
                model = build_model('guided'); model.load_weights(path); loaded_fold = fold
            out = model(images[index][None,...,None].astype(np.float32)/255,training=False)
            attention = out['tumor_attention'].numpy()[0,...,0]
            recomputed_pred = int(out['classification'].numpy()[0].argmax())
        assert attention.shape == (224,224) and np.isfinite(attention).all()
        assert attention.min() >= 0 and attention.max() <= 1
        mri, gt = images[index].astype(float)/255, masks[index] > 0
        binary = attention >= .5; intersection = (gt & binary).sum()
        dice = float(2*intersection/(gt.sum()+binary.sum()+1e-7))
        iou = float(intersection/((gt | binary).sum()+1e-7))
        axes[j,0].imshow(mri,cmap='gray'); axes[j,1].imshow(gt,cmap='gray',vmin=0,vmax=1)
        im = axes[j,2].imshow(attention,cmap='inferno',vmin=0,vmax=1)
        axes[j,3].imshow(mri,cmap='gray'); axes[j,3].imshow(attention,cmap='inferno',alpha=.45,vmin=0,vmax=1)
        axes[j,3].contour(gt,levels=[.5],colors='cyan',linewidths=1.2)
        axes[j,0].set_ylabel(f"{title}\nTrue: {NAMES[int(row['True_Label'])]}\n"
                             f"OOF pred: {NAMES[int(row['Predicted_Label'])]}\nDice={dice:.3f}, IoU={iou:.3f}",
                             rotation=0,labelpad=72,va='center',fontsize=9)
        provenance.append({'dataset_index':index,'fold':fold,'selection':title,
                           'selection_dice':float(row['Attention_Dice']),'displayed_map_dice':dice,
                           'displayed_map_iou':iou,'map_dice_difference':dice-float(row['Attention_Dice'])})
        provenance[-1]['map_inference_predicted_label'] = recomputed_pred
        provenance[-1]['oof_predicted_label'] = int(row['Predicted_Label'])
        sources.append(path)
    for ax in axes.flat: ax.set(xticks=[],yticks=[])
    fig.subplots_adjust(left=.2,right=.88,top=.93,bottom=.05,wspace=.08,hspace=.16)
    cax = fig.add_axes([.90,.20,.015,.60]); fig.colorbar(im,cax=cax,label='Tumor-attention probability')
    save(fig,args.output,7)
    return provenance, sorted(set(sources))


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    # Never leave stale images from a previous incomplete input configuration.
    assert not list(args.output.glob('figure_*.pdf')), 'Choose a new/empty output folder.'
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    manifest = {'figures':{},'inputs':{},'scope':'Replot aggregate summaries and/or recompute OOF diagnostics; no training.'}
    def record(number, status, detail): manifest['figures'][str(number)] = {'status':status,'detail':detail}
    def track(paths):
        for p in paths: manifest['inputs'][p.name if p.parent == args.archive else str(p)] = sha(p)
    if args.summary:
        summary = json.loads(args.summary.read_text()); summary_figures(summary,args.output); track([args.summary])
        for i in [2,3,4]: record(i,'generated',summary['provenance'])
    else:
        for i in [2,3,4]: record(i,'missing','Provide --summary; published and new-run values are never silently mixed.')
    predictions = {}
    for key in STEMS:
        rows, paths = load_predictions(args,key)
        if rows is not None: predictions[key] = rows; track(paths)
    tg = predictions.get('tgcvit')
    if tg:
        manifest['discrimination'] = discrimination(tg,args.output)
        for i in [5,6]: record(i,'generated','Pooled held-out slice predictions, not fold-mean ROC or patient ROC.')
        if all('Attention_Dice' in r for r in tg):
            manifest['localization_association'] = localization_association(tg,args.output)
            record(8,'generated','Average Dice within patient; classify mean slice probabilities; 10,000 patient bootstrap samples, seed 2029.')
            if args.data and (args.attention or args.checkpoints):
                manifest['examples'], paths = examples(tg,args); track(paths)
                for name in ['images.npy','masks.npy','patient_ids.npy']:
                    if (args.data/name).is_file(): track([args.data/name])
                record(7,'generated','Quantiles 0.90/0.50 of correct slices and 0.10 of incorrect slices; plotted overlap recalculated from supplied maps. Class labels refer to supplied OOF predictions.')
            else: record(7,'missing','Requires --data and either --attention maps or --checkpoints with original fold weights.')
        else:
            for i in [7,8]: record(i,'missing','OOF slice predictions must include Attention_Dice; training result.json files do not save attention overlap.')
    else:
        for i in [5,6,7,8]: record(i,'missing','Provide complete TG-CViTNet OOF slice predictions.')
    if set(predictions) == set(STEMS):
        reference = {int(r['Dataset_Index']):(str(r['Patient_ID']),int(r['True_Label']),int(r['Fold'])) for r in tg}
        for rows in predictions.values():
            assert {int(r['Dataset_Index']):(str(r['Patient_ID']),int(r['True_Label']),int(r['Fold'])) for r in rows} == reference
        manifest['calibration'] = calibration(predictions,args.output)
        record(9,'generated','233 equally weighted patients; 10 equal-width probability bins, empty bins omitted.')
    else: record(9,'missing','Needs complete TG-CViTNet, VGG16 and direct-fusion OOF predictions.')
    manifest['complete'] = all(r['status']=='generated' for r in manifest['figures'].values())
    (args.output/'figure_manifest.json').write_text(json.dumps(manifest,indent=2))
    for n,r in sorted(manifest['figures'].items(),key=lambda x:int(x[0])): print(f"Figure {n}: {r['status']} — {r['detail']}")
    if args.require_all and not manifest['complete']: raise RuntimeError('Missing inputs: see figure_manifest.json. No missing figure was fabricated.')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--archive',type=Path,help='Directory of original named OOF CSVs.')
    source.add_argument('--results',type=Path,help='Notebook01 output with model/fold*/result.json; Figures 5/6/9.')
    parser.add_argument('--summary',type=Path,help='Explicit aggregate inputs for Figures 2–4.')
    parser.add_argument('--data',type=Path,help='Verified MRI cache, used only for Figure 7.')
    parser.add_argument('--attention',type=Path,help='Held-out fold*/attention.npz files.')
    parser.add_argument('--checkpoints',type=Path,help='Original TumorGuided_Concat_Fold_N.weights.h5; optional selected-example inference.')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--require-all',action='store_true')
    run(parser.parse_args())
