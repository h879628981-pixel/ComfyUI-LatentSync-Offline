"""Offline regression checks without network, model files or a GPU."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import subprocess
import sys
import unittest
import weakref

ROOT = Path(__file__).resolve().parents[1]


def standalone(path):
    spec = importlib.util.spec_from_file_location(path.stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


budget = standalone(Path("_offline_memory.py"))
cache = standalone(Path("_vendor/deepcache.py"))
edges = standalone(Path("latentsync/pipelines/edges.py"))


class Block:
    def forward(self, x):
        return x


class ContractTests(unittest.TestCase):
    def test_edge_weights(self):
        def ramp(total, head, tail):
            return [edges.generated_weight(i, total, head, tail) for i in range(total)]
        self.assertEqual(ramp(5, 0, 0), [1, 1, 1, 1, 1])
        self.assertEqual(ramp(5, 3, 0), [0, .5, 1, 1, 1])
        self.assertEqual(ramp(5, 0, 3), [1, 1, 1, .5, 0])
        self.assertEqual(ramp(5, 1, 1), [0, 1, 1, 1, 0])
        self.assertEqual(ramp(1, 0, 0), [1])
        self.assertEqual(ramp(1, 5, 0), [0])
        self.assertEqual(ramp(5, 1000, 1000), [0, .25, .5, .25, 0])
        self.assertEqual(ramp(96, 25, 25)[15:18], [15/24, 16/24, 17/24])

    def test_blend_frame_and_budget_recovery(self):
        # Import as a package so the CPU budget check resolves just as in ComfyUI.
        subprocess.run([sys.executable, "-B", "-c", """
from importlib import import_module
import sys
from unittest.mock import patch
import numpy as np
budget = import_module(sys.argv[1] + '._offline_memory')
edges = import_module(sys.argv[1] + '.latentsync.pipelines.edges')
source = np.array([[[250, 10, 100]]], dtype=np.uint8)
generated = np.array([[[10, 250, 180]]], dtype=np.uint8)
out = np.zeros_like(source)
with patch.object(budget, 'check_allocation') as check:
    edges.write_frame(out, source, generated, 1.0)
    assert np.array_equal(out, generated)
    edges.write_frame(out, source, generated, 0.0)
    assert np.array_equal(out, source)
    check.assert_not_called()
    check.side_effect = budget.MemoryBudgetExceeded('insufficient RAM')
    try:
        edges.write_frame(out, source, generated, .25)
        raise AssertionError('budget failure was ignored')
    except budget.MemoryBudgetExceeded:
        assert np.array_equal(out, source)
    check.assert_called_once_with(12, 'cpu', 'LatentSync edge blend')
    check.side_effect = None
    edges.write_frame(out, source, generated, .25)
    assert out.tolist() == [[[190, 70, 120]]]
    assert source.tolist() == [[[250, 10, 100]]]
    assert generated.tolist() == [[[10, 250, 180]]]
""", ROOT.name], cwd=ROOT.parent, check=True)

    def test_discovery(self):
        # A fresh interpreter catches indirect imports from the package root.
        subprocess.run([sys.executable, "-B", "-c", """
from pathlib import Path
import importlib, json, sys, tomllib
root = Path(sys.argv[1])
package = importlib.import_module(root.name)
package_id = tomllib.loads((root / 'pyproject.toml').read_text())['project']['name']
assert package_id == 'comfyui-latentsync-offline'
manifest = json.loads((root / 'comfy-nodes.json').read_text())
assert set(package.NODE_CLASS_MAPPINGS) == {'LatentSyncLoader', 'LatentSyncSampler'}
for entry in manifest['nodes']:
    node = package.NODE_CLASS_MAPPINGS[entry['id']]
    schema = entry['schema']
    assert schema['python_module'] == 'custom_nodes.' + package_id
    inputs = json.loads(json.dumps(node.INPUT_TYPES()))
    assert inputs == schema['input']
    assert {k: list(v) for k,v in inputs.items()} == schema['input_order']
    assert list(node.RETURN_TYPES) == schema['output']
    assert list(node.RETURN_NAMES) == schema['output_name']
    assert callable(getattr(node, node.FUNCTION))
assert not set(('torch','numpy','onnxruntime','diffusers','insightface','cv2')).intersection(sys.modules)
""", str(ROOT)], cwd=ROOT.parent, check=True)

    def test_video_shape_has_no_clip_quota(self):
        for args in [(251, 1080, 1920, 1), (1, 1080, 1920, 251), (751, 720, 960, 751),
                     (63, 2160, 3840, 1), (1, 512, 4097, 1), (1, 4320, 7680, 1)]:
            with self.subTest(shape=args):
                self.assertEqual(budget.validate_frames(*args), args[1] * args[2])
        for pos in range(4):
            shape = [16, 512, 512, 16]
            shape[pos] = 0
            with self.assertRaises(ValueError):
                budget.validate_frames(*shape)

    def test_audio_uses_full_duration(self):
        for sr in (4000, 16000, 44100, 384000):
            for seconds in (30, 60, 120):
                self.assertEqual(budget.audio_frames((1, 9, sr * seconds), sr), seconds * 25)
                self.assertEqual(budget.audio_frames((1, 1, sr * seconds + 1), sr), seconds * 25 + 1)
        self.assertEqual(budget.audio_frames((1, 1, 1), 16000), 1)
        for shape, sr in [((1, 1, 0), 16000), ((1, 0, 16), 16000), ((2, 1, 16), 16000),
                          ((1, 16), 16000), ((1, 1, 16), 0)]:
            with self.assertRaises(ValueError):
                budget.audio_frames(shape, sr)

    def test_preflight_accounts_for_looped_output(self):
        pixels = 1920 * 1080
        required = budget.host_bytes(16, 1501, pixels, 960001, 16000)
        self.assertGreaterEqual(required, 1501 * pixels * 39)
        self.assertGreater(required, budget.host_bytes(16, 16, pixels, 10240, 16000))

    def test_cleanup_has_no_instance_cycle(self):
        for _ in range(100):
            root = Block()
            root.down_blocks, root.up_blocks, root.mid_block = [], [], Block()
            original = lambda value: value
            root.mid_block.forward = original
            helper = cache.DeepCacheSDHelper(SimpleNamespace(unet=root))
            helper.set_params(3, 0)
            helper.enable()
            helper.cached_output['x'] = object()
            helper.disable()
            helper.disable()
            self.assertFalse(helper.cached_output or helper.function_dict)
            self.assertNotIn("forward", vars(root))
            self.assertIs(root.mid_block.forward, original)
            ref = weakref.ref(root)
            del helper, root
            self.assertIsNone(ref())

    def test_partial_install_rollback(self):
        root = Block()
        helper = cache.DeepCacheSDHelper(SimpleNamespace(unet=root))
        def interrupt():
            helper._replace(root, lambda x: x)
            raise KeyboardInterrupt("cancel")
        helper.wrap_modules = interrupt
        with self.assertRaisesRegex(KeyboardInterrupt, "cancel"):
            helper.enable()
        self.assertNotIn("forward", vars(root))
        self.assertFalse(helper._restore)


if __name__ == "__main__":
    unittest.main()
