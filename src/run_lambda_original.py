"""Original Table 3 lambda sensitivity; lock lambda using validation only."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import run_comparison as base
from original_models import build_model, tumor_loss
from metrics import aggregate, scores

LAMBDAS = (0.0, 0.1, 0.3, 0.5)
HERE = Path(__file__).resolve().parent


def compile_model(model, weight):
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
        loss={'classification': tf.keras.losses.CategoricalCrossentropy(), 'tumor_attention': tumor_loss},
        loss_weights={'classification': 1., 'tumor_attention': weight},
        metrics={'classification': [tf.keras.metrics.CategoricalAccuracy(name='accuracy')]},
        jit_compile=False)


def evaluate(model, data, indices):
    images, masks, y, patients = data
    ps, dice, iou = [], [], []
    for start in range(0, len(indices), 8):
        rows = indices[start:start+8]
        out = model(images[rows, ..., None].astype(np.float32)/255., training=False)
        ps.append(out['classification'].numpy())
        pred = out['tumor_attention'].numpy()[..., 0] >= .5
        truth = masks[rows].astype(bool)
        intersection = np.count_nonzero(pred & truth, axis=(1, 2))
        a = np.count_nonzero(pred, axis=(1, 2)); b = np.count_nonzero(truth, axis=(1, 2))
        dice.extend(((2*intersection+1e-12)/(a+b+1e-12)).tolist())
        iou.extend(((intersection+1e-12)/(a+b-intersection+1e-12)).tolist())
    p = np.concatenate(ps)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-5)
    ids, truth, means = aggregate(patients[indices], y[indices], p)
    return {'slice_metrics': scores(y[indices], p), 'patient_metrics': scores(truth, means),
        'slice_predictions': {'dataset_index': indices.tolist(), 'patient_id': patients[indices].tolist(),
                             'truth': y[indices].tolist(), 'probabilities': p.tolist(), 'dice': dice, 'iou': iou},
        'patient_predictions': {'id': ids.tolist(), 'truth': truth.tolist(), 'probabilities': means.tolist()},
        'localization': {'slice_mean_dice': float(np.mean(dice)), 'slice_mean_iou': float(np.mean(iou))}}


def train(weight, fold, data, target, identity, smoke):
    train_idx = np.asarray(fold['train']); val = np.asarray(fold['validation'])
    if smoke:
        train_idx = np.concatenate([train_idx[data[2][train_idx] == c][:2] for c in range(3)])
        val = np.concatenate([val[data[2][val] == c][:2] for c in range(3)])
    tf.keras.backend.clear_session(); gc.collect()
    tf.keras.utils.set_random_seed(42)
    aug = base.augmentation()
    training = base.dataset(data, train_idx, aug, guided=True, training=True)
    validation = base.dataset(data, val, aug, guided=True, training=False)
    tf.keras.utils.set_random_seed(fold['seed'])
    model = build_model('guided'); compile_model(model, weight)
    target.mkdir(parents=True, exist_ok=True)
    checkpoint = target/'best.weights.h5'
    monitor = 'val_classification_accuracy'
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor=monitor, mode='max', save_best_only=True, save_weights_only=True),
        tf.keras.callbacks.EarlyStopping(monitor=monitor, mode='max', patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', mode='min', factor=.5, patience=5, min_lr=1e-7),
        base.LearningRateHistory(), tf.keras.callbacks.CSVLogger(target/'history.csv'), tf.keras.callbacks.TerminateOnNaN()]
    history = model.fit(training, validation_data=validation, epochs=1 if smoke else 50, callbacks=callbacks, verbose=2).history
    assert all(np.isfinite(v).all() for v in history.values())
    model.load_weights(checkpoint)
    result = {'lambda': weight, 'fold': fold['fold'], 'identity': identity,
        'checkpoint_sha256': base.sha256(checkpoint), 'environment': base.environment(),
        'epochs_trained': len(history['loss']), 'best_epoch': int(np.argmax(history[monitor]))+1,
        'history': {k: list(map(float, v)) for k, v in history.items()},
        'validation': evaluate(model, data, val), 'scope': 'development smoke' if smoke else 'validation for lambda selection'}
    base.save(target/'validation_result.json', result)
    del model, training, validation; tf.keras.backend.clear_session(); gc.collect()
    return result


def run(args):
    if args.smoke: args.output = args.output/'development_smoke'
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.smoke and not tf.config.list_physical_devices('GPU'): raise RuntimeError('GPU required')
    if tf.__version__ != '2.20.0' or tf.keras.__version__ != '3.13.2': raise RuntimeError('Use pinned TF 2.20.0 / Keras 3.13.2')
    tf.keras.mixed_precision.set_global_policy('float32')
    tf.keras.utils.set_random_seed(42); tf.config.experimental.enable_op_determinism()
    spec = base.read(args.splits)
    config = {'experiment': 'lambda_original_table3_v1', 'lambdas': list(LAMBDAS), 'smoke': args.smoke,
        'max_epochs': 1 if args.smoke else 50, 'batch_size': 8, 'initial_lr': 1e-4,
        'model': 'original guided TG-CViTNet; lambda changes auxiliary loss weight only; gate remains at lambda=0',
        'checkpoint': 'maximum validation slice classification accuracy; earliest tie',
        'early_stopping': {'patience': 10, 'restore_best_weights': True},
        'scheduler': {'monitor': 'val_loss', 'factor': .5, 'patience': 5, 'min_lr': 1e-7},
        'lambda_selection': 'highest mean validation patient macro F1 across five splits; exact tie chooses smaller lambda',
        'outer_test_policy': 'no outer predictions until all 20 validation fits complete and selection is written',
        'scope': 'exploratory tuning on previously studied cohort; external evaluation follows frozen selection',
        'augmentation': 'original Cells 8/39; fresh seeded augmentation instance per fit',
        'model_seeds': [42, 43, 44, 45, 46], 'environment': base.environment(),
        'data_sha256': spec['data_sha256'], 'splits_sha256': base.sha256(args.splits),
        'code_sha256': {str(p.relative_to(HERE)): base.sha256(p) for p in sorted(HERE.rglob('*.py'))}}
    identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    with base.exclusive(args.output):
        path = args.output/'protocol.json'
        if path.exists() and base.read(path) != config: raise ValueError('Different protocol/runtime: use a separate folder')
        base.save(path, config)
        data = base.load_data(args.data, spec)
        folds = spec['folds'][:1] if args.smoke else spec['folds']
        records = {}
        for weight in LAMBDAS:
            records[weight] = []
            for fold in folds:
                target = args.output/f'lambda_{weight:.2f}'/f"fold{fold['fold']}"
                result_path = target/'validation_result.json'
                if result_path.exists():
                    r = base.read(result_path)
                    assert (r['identity'], r['lambda'], r['fold']) == (identity, weight, fold['fold'])
                    assert base.sha256(target/'best.weights.h5') == r['checkpoint_sha256']
                else:
                    print('LAMBDA_START', weight, fold['fold'], flush=True)
                    r = train(weight, fold, data, target, identity, args.smoke)
                records[weight].append(r)
                print('LAMBDA_VALIDATION_COMPLETE', weight, fold['fold'], r['validation']['patient_metrics']['macro_f1'], flush=True)
        ranking = [{'lambda': w, 'mean_validation_patient_macro_f1': float(np.mean([
            r['validation']['patient_metrics']['macro_f1'] for r in records[w]]))} for w in LAMBDAS]
        ranking.sort(key=lambda r: (-r['mean_validation_patient_macro_f1'], r['lambda']))
        selection = {'identity': identity, 'selected_lambda': ranking[0]['lambda'], 'ranking': ranking,
                     'selection_uses_outer_test': False, 'complete': not args.smoke,
                     'validation_fits': sum(map(len, records.values()))}
        selection_path = args.output/'lambda_selection.json'
        if selection_path.exists(): assert base.read(selection_path) == selection
        base.save(selection_path, selection)
        if args.smoke:
            print('LAMBDA_SMOKE_COMPLETE', flush=True); return
        # All validation-based selection is locked before accessing any outer-test images.
        test_records = {}
        for weight in LAMBDAS:
            test_records[weight] = []
            for fold in folds:
                target = args.output/f'lambda_{weight:.2f}'/f"fold{fold['fold']}"
                dst = target/'outer_test_result.json'
                if dst.exists():
                    result = base.read(dst)
                    assert result['identity'] == identity and result['selection_sha256'] == base.sha256(selection_path)
                else:
                    tf.keras.backend.clear_session(); gc.collect()
                    model = build_model('guided')
                    assert base.sha256(target/'best.weights.h5') == records[weight][fold['fold']-1]['checkpoint_sha256']
                    model.load_weights(target/'best.weights.h5')
                    result = {'identity': identity, 'lambda': weight, 'fold': fold['fold'],
                        'selection_sha256': base.sha256(selection_path), **evaluate(model, data, np.asarray(fold['test']))}
                    base.save(dst, result); del model
                test_records[weight].append(result)
        summary = {'selection': selection, 'scope': config['scope'], 'models': {}}
        for weight, runs in test_records.items():
            entry = {}
            for level in ('slice', 'patient'):
                _, truth, probs = base.pool(runs, level)
                entry['pooled_'+level] = scores(truth, probs)
                measures = ('accuracy', 'precision', 'sensitivity', 'specificity', 'macro_f1', 'macro_auc')
                entry[level+'_fold_mean_and_sd'] = {k: [float(np.mean([r[level+'_metrics'][k] for r in runs])),
                    float(np.std([r[level+'_metrics'][k] for r in runs], ddof=1))] for k in measures}
            entry['localization_fold_mean_and_sd'] = {k: [float(np.mean([r['localization'][k] for r in runs])),
                float(np.std([r['localization'][k] for r in runs], ddof=1))] for k in ('slice_mean_dice', 'slice_mean_iou')}
            summary['models'][f'{weight:.2f}'] = entry
        base.save(args.output/'lambda_summary.json', summary)
        print('LAMBDA_RESEARCH_COMPLETE', selection, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--splits', type=Path, default=HERE/'original_protocol_splits.json')
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
