"""The ltx UI preset in both preset systems of Forge Neo: the registry (register_arch, from on_ui_settings) and the
older per-architecture tables (PresetArch member + presets.register). Stand-ins for Forge's modules, no Forge needed."""

import enum
import importlib
import sys
import types
import unittest
from unittest.mock import patch

# imported before the stand-ins go in: patch.dict drops the modules first imported under it, and torch (which the LTX
# schedules use) cannot be imported twice in a process
from forge_ltx.native import schedules  # noqa: F401

SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


def registry(builtin=("sd", "wan")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


class PresetCase(unittest.TestCase):
    def load(self, stubs):
        """forge_ltx.native.presets imported against the stand-ins, and dropped again after the test."""
        patcher = patch.dict(sys.modules, {"modules": module("modules"), "modules_forge": module("modules_forge"),
                                           **stubs})
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("forge_ltx.native.presets", None)
        self.addCleanup(sys.modules.pop, "forge_ltx.native.presets", None)
        return importlib.import_module("forge_ltx.native.presets")


class RegistryTests(PresetCase):
    def setUp(self):
        self.added = []
        self.callbacks = module("modules.script_callbacks", on_ui_settings=self.added.append)

    def test_registers_at_ui_settings(self):
        presets_module, registered = registry()
        presets = self.load({"modules_forge.presets": presets_module, "modules.script_callbacks": self.callbacks})
        self.assertTrue(presets.uses_registry())
        presets.register()  # the tables' path does nothing here
        self.assertEqual(registered, {})
        presets.hook()
        self.assertEqual(len(self.added), 1)
        self.added[0]()
        self.added[0]()  # a second UI build in the same run: already there, no error
        preset = registered["ltx"]
        self.assertEqual((preset["name"], preset["arch"], preset["shift"]), ("LTX Video", "ltx", True))
        self.assertEqual((preset["t2i"]["sampler"], preset["t2i"]["scheduler"], preset["t2i"]["step"],
                          preset["t2i"]["cfg"]), ("Euler a", "LTX Distilled", 8, 1.0))
        self.assertEqual(preset["hr"]["sampler"], "Use same sampler")
        # no frame rate: the LTX panel sets the frames on its 8n + 1 grid, so Forge keeps Batch size
        self.assertNotIn("fps", preset)
        self.assertEqual((preset["t2i"]["batch_size"], preset["i2i"]["batch_size"]), (1, 1))
        for part in ("t2i", "hr", "i2i"):
            self.assertLessEqual(set(preset[part]), SAMPLING)
            self.assertEqual((preset[part]["width"], preset[part]["height"], preset[part]["shift"]), (0, 0, 1.0))

    def test_leaves_a_built_in_ltx_alone(self):
        presets_module, registered = registry(builtin=("sd", "ltx"))
        presets = self.load({"modules_forge.presets": presets_module, "modules.script_callbacks": self.callbacks})
        presets.hook()
        self.added[0]()
        self.assertEqual(registered, {})


class TablesTests(PresetCase):
    def test_adds_member_and_options(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "wan": 2})
        tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG", "SHIFT")}

        def register(templates):
            for arch in PresetArch:
                templates[f"{arch.name}_t2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
                templates[f"forge_checkpoint_{arch.name}"] = types.SimpleNamespace(default=None)

        added = {}
        opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
        presets = self.load({"modules_forge.presets": module("modules_forge.presets", PresetArch=PresetArch,
                                                             register=register, **tables),
                             "modules.shared": module("modules.shared", opts=opts)})
        self.assertFalse(presets.uses_registry())
        presets.hook()  # nothing to hook without the registry
        presets.register()
        self.assertIn("ltx", PresetArch.__members__)
        self.assertEqual((tables["SCHEDULERS"][PresetArch["ltx"]], tables["SHIFT"][PresetArch["ltx"]]),
                         ("LTX Distilled", 1.0))
        self.assertEqual(sorted(added), ["forge_checkpoint_ltx", "ltx_t2i_step"])
        self.assertEqual(added["ltx_t2i_step"].default, 8)


if __name__ == "__main__":
    unittest.main()
