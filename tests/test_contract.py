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


class Block:
    def forward(self, x):
        return x


class ContractTests(unittest.TestCase):
    def test_discovery(self):
        # A fresh interpreter catches indirect imports from the package root.
        subprocess.run([sys.executable, "-B", "-c", """
from pathlib import Path
import importlib, json, sys
root = Path(sys.argv[1])
package = importlib.import_module(root.name)
manifest = json.loads((root / 'comfy-nodes.json').read_text())
assert set(package.NODE_CLASS_MAPPINGS) == {'LatentSyncLoader', 'LatentSyncSampler'}
for entry in manifest['nodes']:
    node = package.NODE_CLASS_MAPPINGS[entry['id']]
    schema = entry['schema']
    inputs = json.loads(json.dumps(node.INPUT_TYPES()))
    assert inputs == schema['input']
    assert {k: list(v) for k,v in inputs.items()} == schema['input_order']
    assert list(node.RETURN_TYPES) == schema['output']
    assert list(node.RETURN_NAMES) == schema['output_name']
    assert callable(getattr(node, node.FUNCTION))
assert not set(('torch','numpy','onnxruntime','diffusers','insightface','cv2')).intersection(sys.modules)
""", str(ROOT)], cwd=ROOT.parent, check=True)

    def test_limits_and_recovery(self):
        for valid, invalid in [
            ((250,1080,1920,250), (251,1080,1920,1)),
            ((1,1080,1920,250), (1,1080,1920,251)),
            ((1,720,960,750), (1,720,960,751)),
            ((62,2160,3840,62), (63,2160,3840,1)),
            ((1,512,4096,1), (1,512,4097,1)),
            ((1,2160,3840,1), (1,2161,3840,1)),
        ]:
            with self.subTest(valid=valid):
                budget.validate_frames(*valid)
                with self.assertRaises(budget.MemoryBudgetExceeded):
                    budget.validate_frames(*invalid)
                budget.validate_frames(16, 512, 512, 16)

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
