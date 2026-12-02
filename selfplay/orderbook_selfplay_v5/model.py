"""Exact V5 small-LLM identity; importing performs no download or model work.

The pin and payload identities were read from the official Hugging Face
repository at this exact revision. Git blob IDs identify framed Git objects;
LFS SHA256 values identify the actual downloaded payload, never its pointer.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json')
INDEX_FILE = 'model.safetensors.index.json'
ARCHITECTURE = {
    'architectures': ['Qwen3ForCausalLM'], 'model_type': 'qwen3',
    'hidden_size': 2048, 'intermediate_size': 6144, 'num_hidden_layers': 28,
    'num_attention_heads': 16, 'num_key_value_heads': 8, 'head_dim': 128,
    'vocab_size': 151936, 'tie_word_embeddings': True,
    'max_position_embeddings': 40960, 'rope_theta': 1000000,
    'rope_scaling': None, 'sliding_window': None, 'use_sliding_window': False,
    'hidden_act': 'silu', 'rms_norm_eps': 1e-6, 'attention_bias': False,
    'attention_dropout': 0.0,
}
# name: (payload size, payload SHA256, Git blob SHA1, LFS payload SHA256 or None)
PINNED_FILES = {
    'config.json': (726, '1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197',
        '044a86ecf7cb32238f3fae4184e55d354787edec', None),
    'model-00001-of-00002.safetensors': (3441185608,
        '169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5',
        '1414f1bda72e17b63551d847c05c68e3396ba717',
        '169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5'),
    'model-00002-of-00002.safetensors': (622329984,
        '912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9',
        '4aab3b30a4b8c6c1d0437a2576e0bea08507f12c',
        '912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9'),
    INDEX_FILE: (25605, '0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d',
        '986d7db875b47d21f68530f6baac038f1b297b39', None),
    'tokenizer.json': (11422654, 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
        'cd71f61a15a522601badb3dc960d800d9cb3766c',
        'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'),
    'tokenizer_config.json': (9732, 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101',
        '417d038a63fa3de29cfde265caedae14d1a58d92', None),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def validate_architecture(config):
    """Validate either the original JSON or a Transformers config object."""
    value = dict(config if isinstance(config, dict) else config.to_dict())
    # Transformers 5 stores the same default RoPE geometry in rope_parameters.
    # Accept this explicit representation change, not arbitrary scaling.
    if 'rope_theta' not in value and value.get('rope_parameters') == {
            'rope_theta': ARCHITECTURE['rope_theta'], 'rope_type': 'default'}:
        value['rope_theta'] = value['rope_parameters']['rope_theta']
    if any(value.get(key) != expected for key, expected in ARCHITECTURE.items()):
        raise ValueError('Exact pinned Qwen3-1.7B architecture required')
    return config


def safe_name(name):
    if (not isinstance(name, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) is None
            or name in ('.', '..')):
        raise ValueError('Unsafe model filename')
    return name


def weight_layout(names):
    """Support a real monolithic payload or a complete indexed shard set."""
    names = set(names)
    if not {'config.json', *TOKENIZER_FILES} <= names:
        raise ValueError('Incomplete model/tokenizer inventory')
    for name in names: safe_name(name)
    weights = {name for name in names if name.endswith('.safetensors')}
    if weights == {'model.safetensors'} and INDEX_FILE not in names:
        return 'monolithic', weights
    if 'model.safetensors' in weights or INDEX_FILE not in names or not weights:
        raise ValueError('Exactly one model weight layout required')
    matches = [re.fullmatch(r'model-(\d{5})-of-(\d{5})\.safetensors', name) for name in weights]
    if any(match is None for match in matches):
        raise ValueError('Canonical model shard names required')
    totals = {int(match[2]) for match in matches}
    if totals != {len(weights)} or {int(match[1]) for match in matches} != set(range(1, len(weights)+1)):
        raise ValueError('Complete contiguous model shard inventory required')
    return 'sharded', weights


def validate_metadata(metadata):
    if metadata.get('model') != MODEL or metadata.get('revision') != REVISION:
        raise ValueError('Exact pinned V5 small-model revision required')
    rows = metadata.get('files')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Model metadata file inventory required')
    names = [safe_name(row['name']) for row in rows]
    if len(names) != len(set(names)) or set(names) != set(PINNED_FILES):
        raise ValueError('Exact pinned model filename inventory required')
    weight_layout(names)
    for row in rows:
        size, sha, git, lfs = PINNED_FILES[row['name']]
        if (type(row.get('size')) is not int or row['size'] != size or row.get('sha256') != sha
                or row.get('git_blob_sha1') != git or row.get('lfs_sha256') != lfs):
            raise ValueError('Authoritative pinned file metadata differs: '+row['name'])
    return {row['name']: row['sha256'] for row in rows}


def input_identity(file_hashes):
    """Bind config, weight layout and every payload, without inventing an index."""
    weight_layout(file_hashes)
    if any(re.fullmatch('[0-9a-f]{64}', str(sha)) is None for sha in file_hashes.values()):
        raise ValueError('Payload SHA256 identities required')
    return {
        'model_manifest_sha256': digest({'model': MODEL, 'revision': REVISION,
            'files': {name: sha for name, sha in file_hashes.items() if name not in TOKENIZER_FILES}}),
        'tokenizer_files_sha256': digest({name: file_hashes[name] for name in TOKENIZER_FILES}),
    }


def _regular(folder, name):
    folder = Path(folder)
    path = folder/safe_name(name)
    if not path.is_file() or path.is_symlink():
        raise ValueError('Regular model file required: '+name)
    return path


def _hashes(path):
    size = path.stat().st_size
    sha, git = hashlib.sha256(), hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            sha.update(block); git.update(block)
    return size, sha.hexdigest(), git.hexdigest()


def _verify_layout(folder, names):
    layout, weights = weight_layout(names)
    folder = Path(folder)
    actual = {path.name for path in folder.iterdir() if path.name.endswith('.safetensors')}
    if actual != weights or (folder/INDEX_FILE).exists() != (layout == 'sharded'):
        raise ValueError('Unexpected/missing local model weight files')
    if layout == 'sharded':
        index = json.loads(_regular(folder, INDEX_FILE).read_text())
        mapping = index.get('weight_map')
        if (not isinstance(mapping, dict) or not mapping
                or any(not isinstance(key, str) or not key for key in mapping)
                or any(not isinstance(value, str) for value in mapping.values())
                or set(mapping.values()) != weights):
            raise ValueError('Weight index must refer to every and only pinned shard')
    validate_architecture(json.loads(_regular(folder, 'config.json').read_text()))


def index_model(model_dir, metadata_path):
    """Stream-hash actual staged files against exact authoritative metadata."""
    metadata_path, model_dir = Path(metadata_path), Path(model_dir)
    metadata = json.loads(metadata_path.read_text())
    expected = validate_metadata(metadata)
    _verify_layout(model_dir, expected)
    indexed = {}
    for row in metadata['files']:
        size, sha, git = _hashes(_regular(model_dir, row['name']))
        if size != row['size'] or sha != row['sha256']:
            raise ValueError('Model payload size/SHA256 differs: '+row['name'])
        if row.get('lfs_sha256'):
            if sha != row['lfs_sha256']: raise ValueError('LFS payload identity differs')
        elif git != row['git_blob_sha1']:
            raise ValueError('Regular Git blob identity differs')
        indexed[row['name']] = sha
    return {'repo': MODEL, 'revision': REVISION, 'files': indexed,
            **input_identity(indexed),
            'authoritative_metadata_sha256': _hashes(metadata_path)[1]}


def local_input_identity(folder):
    """Check local payloads even if a caller bypasses the staging entrypoint."""
    _verify_layout(folder, PINNED_FILES)
    hashes = {}
    for name, (expected_size, expected_sha, expected_git, lfs) in PINNED_FILES.items():
        size, sha, git = _hashes(_regular(folder, name))
        if size != expected_size or sha != expected_sha or (lfs is None and git != expected_git):
            raise ValueError('Pinned local model payload differs: '+name)
        hashes[name] = sha
    return input_identity(hashes)
