"""The VAE / Text Encoder names Forge's dropdown sends, turned into files."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from forge_ltx.contracts import LTXError


class ModulePathTests(unittest.TestCase):
    def test_module_names_with_their_folder_are_found(self):
        from forge_ltx import integration
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "LTX" / "vae.safetensors"
            path.parent.mkdir()
            path.write_bytes(b"")
            forge = types.ModuleType("modules_forge")
            forge.main_entry = types.SimpleNamespace(module_list={"vae.safetensors": str(path)})
            with mock.patch.dict(sys.modules, {"modules_forge": forge}):
                # the file name, the path under models/VAE, and the full path Forge keeps in its settings
                for value in ("vae.safetensors", str(Path("LTX") / "vae.safetensors"), str(path)):
                    with self.subTest(value=value):
                        self.assertEqual(integration.module_paths([value]), [str(path.resolve())])
                with self.assertRaisesRegex(LTXError, "unavailable: missing.safetensors"):
                    integration.module_paths([str(Path("LTX") / "missing.safetensors")])


if __name__ == "__main__":
    unittest.main()
