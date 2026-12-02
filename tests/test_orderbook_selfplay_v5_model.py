"""Tiny CPU byte fixtures exercise identity, never pretrained model execution."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from selfplay.orderbook_selfplay_v5 import model
from scripts.cloud import bootstrap_orderbook_selfplay_v5 as bootstrap


class ModelIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.folder=self.root/'model';self.folder.mkdir()

    def fixture(self, sharded=False):
        files={'config.json':json.dumps(model.ARCHITECTURE).encode(),
               'tokenizer.json':b'{"fixture_tokenizer":true}',
               'tokenizer_config.json':b'{"fixture_config":true}'}
        if sharded:
            weights={'model-00001-of-00002.safetensors':b'fake shard one',
                     'model-00002-of-00002.safetensors':b'fake shard two'}
            files.update(weights)
            files[model.INDEX_FILE]=json.dumps({'weight_map':dict(zip(('a','b'),weights))}).encode()
        else:files['model.safetensors']=b'fake monolithic weight payload'
        pin={}
        for name,data in files.items():
            (self.folder/name).write_bytes(data)
            sha=hashlib.sha256(data).hexdigest()
            # An LFS pointer's Git blob ID intentionally differs from its
            # actual payload's Git object hash, and must not be compared to it.
            lfs=sha if name.endswith('.safetensors') else None
            git='a'*40 if lfs else hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
            pin[name]=(len(data),sha,git,lfs)
        metadata={'model':model.MODEL,'revision':model.REVISION,'files':[
            {'name':name,'size':size,'sha256':sha,'git_blob_sha1':git,
             **({'lfs_sha256':lfs} if lfs else {})} for name,(size,sha,git,lfs) in pin.items()]}
        self.metadata=self.root/'metadata.json';self.metadata.write_text(json.dumps(metadata))
        patcher=patch.object(model,'PINNED_FILES',pin);patcher.start();self.addCleanup(patcher.stop)
        return metadata,pin

    def test_monolithic_identity_does_not_invent_a_shard_index(self):
        metadata,pin=self.fixture()
        result=model.index_model(self.folder,self.metadata)
        expected=model.input_identity({name:row[1] for name,row in pin.items()})
        self.assertEqual(model.local_input_identity(self.folder),expected)
        self.assertEqual(result['model_manifest_sha256'],expected['model_manifest_sha256'])
        self.assertFalse((self.folder/model.INDEX_FILE).exists())
        self.assertNotIn('model_index_sha256',expected)
        self.assertEqual(set(bootstrap.approved_files(metadata,model.MODEL,model.REVISION)),set(pin))

    def test_complete_sharded_payload_binds_index_and_all_shards(self):
        _,pin=self.fixture(sharded=True)
        result=model.index_model(self.folder,self.metadata)
        self.assertEqual(result['files'],{name:row[1] for name,row in pin.items()})
        identity=model.local_input_identity(self.folder)
        self.assertEqual(identity['model_manifest_sha256'],result['model_manifest_sha256'])
        altered=dict(result['files']);altered['model-00002-of-00002.safetensors']='b'*64
        self.assertNotEqual(model.input_identity(altered)['model_manifest_sha256'],identity['model_manifest_sha256'])

    def test_metadata_rejects_wrong_pin_payload_and_unsafe_or_duplicate_names(self):
        metadata,_=self.fixture()
        variants=[]
        wrong=deepcopy(metadata);wrong['revision']='a'*40;variants.append(wrong)
        wrong=deepcopy(metadata);wrong['model']='Qwen/Qwen3-8B';variants.append(wrong)
        wrong=deepcopy(metadata);wrong['files'][0]['sha256']='b'*64;variants.append(wrong)
        wrong=deepcopy(metadata);wrong['files'][0]['name']='../config.json';variants.append(wrong)
        wrong=deepcopy(metadata);wrong['files'].append(wrong['files'][0]);variants.append(wrong)
        for value in variants:
            with self.subTest(value=value),self.assertRaises(ValueError):model.validate_metadata(value)

    def test_actual_payload_corruption_or_symlink_fails(self):
        self.fixture();path=self.folder/'model.safetensors';data=path.read_bytes()
        path.write_bytes(b'X'+data[1:])
        with self.assertRaisesRegex(ValueError,'payload'):model.index_model(self.folder,self.metadata)
        with self.assertRaisesRegex(ValueError,'payload'):model.local_input_identity(self.folder)
        path.unlink();external=self.root/'external';external.write_bytes(data);path.symlink_to(external)
        with self.assertRaisesRegex(ValueError,'Regular model'):model.index_model(self.folder,self.metadata)

    def test_regular_git_identity_is_distinct_from_raw_sha_and_lfs_pointer(self):
        metadata,pin=self.fixture()
        model.index_model(self.folder,self.metadata)  # Fake LFS pointer Git IDs are correctly ignored.
        name='tokenizer_config.json';size,sha,_,lfs=pin[name]
        pin[name]=(size,sha,'b'*40,lfs)
        for row in metadata['files']:
            if row['name']==name:row['git_blob_sha1']='b'*40
        self.metadata.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError,'Git blob'):model.index_model(self.folder,self.metadata)

    def test_shard_index_rejects_unlisted_missing_or_unsafe_references(self):
        self.fixture(sharded=True)
        for mapping in ({'a':'../outside.safetensors'}, {'a':'model-00001-of-00002.safetensors'}, {}):
            (self.folder/model.INDEX_FILE).write_text(json.dumps({'weight_map':mapping}))
            with self.assertRaisesRegex(ValueError,'Weight index'):model.index_model(self.folder,self.metadata)

    def test_extra_weight_files_and_mixed_layout_fail(self):
        self.fixture()
        (self.folder/'extra.safetensors').write_bytes(b'x')
        with self.assertRaisesRegex(ValueError,'Unexpected'):model.local_input_identity(self.folder)
        for weights in ({'model.safetensors',model.INDEX_FILE},
                        {'model-00001-of-00002.safetensors',model.INDEX_FILE},
                        {'model-00000-of-00001.safetensors',model.INDEX_FILE}):
            with self.assertRaises(ValueError):model.weight_layout({'config.json',*model.TOKENIZER_FILES,*weights})

    def test_exact_small_architecture_and_transformers_rope_representation(self):
        original=deepcopy(model.ARCHITECTURE);model.validate_architecture(original)
        translated=deepcopy(original);translated.pop('rope_theta')
        translated['rope_parameters']={'rope_type':'default','rope_theta':1000000}
        model.validate_architecture(SimpleNamespace(to_dict=lambda:translated))
        for key,value in [('hidden_size',4096),('num_hidden_layers',32),('tie_word_embeddings',False),
                          ('rope_theta',10000),('num_key_value_heads',4)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                model.validate_architecture({**original,key:value})
        translated['rope_parameters']['rope_type']='dynamic'
        with self.assertRaises(ValueError):model.validate_architecture(translated)

    def test_authoritative_pin_uses_two_real_shards_and_full_payload_sha(self):
        # The official revision's storage layout is deliberately stated rather
        # than inferred from the model's advertised parameter count.
        self.assertEqual(model.MODEL,'Qwen/Qwen3-1.7B')
        layout,weights=model.weight_layout(model.PINNED_FILES)
        self.assertEqual(layout,'sharded');self.assertEqual(len(weights),2)
        self.assertEqual(sum(model.PINNED_FILES[name][0] for name in weights),4063515592)
        for name in weights:
            self.assertEqual(model.PINNED_FILES[name][1],model.PINNED_FILES[name][3])
            self.assertEqual(len(model.PINNED_FILES[name][2]),40)


if __name__=='__main__':unittest.main()
