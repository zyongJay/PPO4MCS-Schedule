"""Copy the exact historically evaluated comparison checkpoints; never move originals."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
EXTENDED = HERE.parent
ROOT = EXTENDED.parent
SELECTIONS = (
    ('XORSGAT', 'XORSGAT_best_ep880.pt',
     'experiments/candidate_cross_channel_v1/results/xor_attention/evaluations/best_latest_seeds4100_4199_20261102/best',
     85.01873445600302, 'xor_attention_candidate_cross_channel',
     'OURS; candidate-cross-channel XOR-Attention Best880; canonical cross-channel result directory.'),
    ('gat-mappo', 'gat-mappo_latest_ep1500.pt',
     'experiments/baselines/gat-mappo/results/formal/evaluations/latest_seeds4100_4199_20261027',
     84.12193697789887, 'gat-mappo',
     'Use latest1500 matching84.12%, not best1040 (84.1829%).'),
    ('handcrafted(4prior)', 'handcrafted_4prior_latest_ep1500.pt',
     'experiments/baselines/nodeonly/results/formal/evaluations/formal_business_v2_latest_seeds4100_4199_20261024',
     83.47442418701314, 'handcrafted(4prior)',
     'User-facing alias. Actual implementation is nodeonly_original_features with four neighborhood statistics; NOT experiments/baselines/handcrafted (83.7756%).'),
    ('MFCSCN', 'MFCSCN_best_ep1360.pt',
     'experiments/baselines/mfcscn/results/fixed100_best_20261028',
     78.8354649249633, 'MFCSCN',
     'Best1360; inference also requires the copied frozen forecaster.'),
    ('sa-madrl-m', 'sa-madrl-m_latest_ep1500.pt',
     'experiments/baselines/sa_madrl_m_optimized/results/formal/evaluations/latest_seeds4100_4199_20261028T124320_0800',
     80.95553461995512, 'sa-madrl-m',
     'User-facing alias. Actual implementation is SA-MADRL-M-optimized; do not substitute the other SA-MADRL-M variants.'),
    ('gat-d3qn-original', 'gat-d3qn-original_latest_ep1500.pt',
     'experiments/baselines/gat_d3qn_original/results/formal/evaluations/latest_seeds4100_4199_20261027',
     77.32195621907239, 'gat-d3qn-original',
     'Original GAT-D3QN latest1500; NOT the optimized or continued variants.'),
)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checked_copy(source, target, expected):
    if sha(source) != expected:
        raise ValueError('Source no longer matches its historical evaluation: ' + str(source))
    if target.exists():
        if not target.is_file() or sha(target) != expected:
            raise FileExistsError('Refuse to overwrite a different file: ' + str(target))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    if sha(target) != expected or sha(source) != expected:
        raise ValueError('Checkpoint copy verification failed')


def main():
    entries, plans = [], []
    for label, filename, reference, success, folder, note in SELECTIONS:
        ref = ROOT / reference
        manifest = json.loads((ref / 'manifest.json').read_text())
        summary = json.loads((ref / 'summary.json').read_text())
        summary = summary[0] if isinstance(summary, list) else summary
        kind = summary['checkpoint_kind']
        if 'checkpoint' in manifest:
            source = Path(manifest['checkpoint'])
            expected = manifest['checkpoint_sha256']
        else:
            source = Path(manifest['checkpoints'][kind]['path'])
            expected = manifest['checkpoints'][kind]['sha256']
        if abs(100 * summary['charge_success_rate'] - success) > 1e-10:
            raise ValueError('Wrong success-rate selection: ' + label)
        if manifest['seeds'] != list(range(4100, 4200)) or manifest['max_steps'] != 200:
            raise ValueError('Wrong historical test protocol')
        if sha(source) != expected:
            raise ValueError('Wrong source checkpoint: ' + label)
        result_folder = EXTENDED / folder
        if label != 'XORSGAT' and result_folder.exists() and any(result_folder.iterdir()):
            raise FileExistsError('Future result directory is not empty: ' + str(result_folder))
        entry = dict(display_name=label, actual_policy=summary.get('policy', manifest.get('model')),
            checkpoint=str(HERE / filename), checkpoint_kind=kind,
            checkpoint_episode=summary['checkpoint_episode'], checkpoint_sha256=expected,
            source_checkpoint=str(source), historical_evaluation=str(ref),
            historical_summary_sha256=sha(ref / 'summary.json'),
            historical_manifest_sha256=sha(ref / 'manifest.json'),
            historical_success_rate=summary['charge_success_rate'],
            historical_success_percent=success, scenarios=100, seeds=[4100, 4199],
            max_steps=200, result_directory=str(result_folder), note=note,
            source_config=str(source.parent.parent / 'config.json'))
        plans.append((source, HERE / filename, expected))
        if label == 'MFCSCN':
            original = source.parent.parent / 'forecaster'
            dest = HERE / 'MFCSCN_forecaster'
            entry['forecaster_directory'] = str(dest)
            entry['forecaster_sha256'] = {}
            for name in ('lightgbm.txt', 'metadata.json', 'completed.json'):
                digest = sha(original / name)
                if name == 'lightgbm.txt' and digest != manifest['forecaster_model_sha256']:
                    raise ValueError('Wrong MFCSCN forecaster model')
                if name == 'metadata.json' and digest != manifest['forecaster_metadata_sha256']:
                    raise ValueError('Wrong MFCSCN forecaster metadata')
                plans.append((original / name, dest / name, digest))
                entry['forecaster_sha256'][name] = digest
        entries.append(entry)
    # Resolve and validate ALL sources before creating any checkpoint copies.
    for source, target, digest in plans:
        checked_copy(source, target, digest)
    for entry in entries:
        if entry['display_name'] != 'XORSGAT':
            Path(entry['result_directory']).mkdir(exist_ok=True)
    (EXTENDED / 'Greedy-gap').mkdir(exist_ok=True)
    result = dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        checkpoints=entries, checkpoint_files=6, source_files_preserved=True,
        copied_files_verified=True, no_training_or_evaluation_started=True,
        XORSGAT_result_directory_untouched=True,
        nonlearned_policies=[dict(display_name='Greedy-gap', checkpoint=None,
            user_reported_success_percent=75.56, result_directory=str(EXTENDED / 'Greedy-gap'),
            note='Rule strategy; no model file to copy. Success number supplied by user.')])
    output = HERE / 'manifest.json'
    if output.exists():
        raise FileExistsError('Checkpoint registry already exists')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
