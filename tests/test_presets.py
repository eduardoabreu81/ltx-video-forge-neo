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


def forge_preset(name, arch, fps=0):
    """A Preset of the registry, as far as the helpers read it."""
    return types.SimpleNamespace(name=name, arch=arch, fps=fps)


class RegistryFpsTests(PresetCase):
    """preset_fps with the registry: the dropdown's value is a preset name, resolved through main_entry.ALL_PRESETS."""

    def setUp(self):
        ltx, wan = forge_preset("LTX Video", "ltx"), forge_preset("Wan 2.2", "wan", 16)
        self.main_entry = module("modules_forge.main_entry", DEFAULTS={"ltx": ltx, "wan": wan},
                                 ALL_PRESETS={p.name: p for p in (ltx, wan, forge_preset("My Wan", "wan"))})
        self.opts = types.SimpleNamespace(forge_preset="Wan 2.2")
        self.presets = self.load({"modules_forge.presets": registry()[0], "modules_forge.main_entry": self.main_entry,
                                  "modules.shared": module("modules.shared", opts=self.opts)})

    def test_frame_rate_by_name(self):
        self.assertEqual(self.presets.preset_fps("LTX Video"), 0)  # none on purpose: the LTX panel sets the frames
        self.assertEqual(self.presets.preset_fps("Wan 2.2"), 16)
        self.assertEqual(self.presets.preset_fps("My Wan"), 16)  # a user's preset without one: its architecture's
        self.assertEqual(self.presets.preset_fps("Gone"), 0)
        self.assertEqual(self.presets.preset_fps("ltx"), 0)  # an architecture is not a name any more

    def test_selected_preset_and_rebound_table(self):
        self.assertEqual(self.presets.preset_fps(), 16)
        self.opts.forge_preset = "LTX Video"
        self.assertEqual(self.presets.preset_fps(), 0)
        # Forge rebinds ALL_PRESETS at every UI build
        self.main_entry.ALL_PRESETS = {"LTX Video": forge_preset("LTX Video", "ltx", 24)}
        self.assertEqual(self.presets.preset_fps(), 24)

    def test_the_values_of_a_preset(self):
        self.main_entry.ALL_PRESETS["Wan 2.2"].t2i = part = types.SimpleNamespace(
            batch_size=81, sampler="Euler", scheduler="Simple", cfg=1.0, step=4)
        self.main_entry.ALL_PRESETS["Wan 2.2"].i2i = types.SimpleNamespace(**{**vars(part), "step": 0})
        self.assertEqual(self.presets.preset_values("Wan 2.2", False), (81, "Euler", "Simple", 1.0, 4))
        self.assertEqual(self.presets.preset_values("Wan 2.2", True), (81, "Euler", "Simple", 1.0, 0))
        self.assertIsNone(self.presets.preset_values("Gone", False))

    def test_entering_ltx_when_the_dropdown_already_shows_another_preset(self):
        ltx = types.SimpleNamespace(batch_size=1, sampler="Euler a", scheduler="LTX Distilled", cfg=1.0, step=8)
        wan = types.SimpleNamespace(batch_size=81, sampler="Euler", scheduler="Simple", cfg=1.0, step=0)
        for name, part in (("LTX Video", ltx), ("Wan 2.2", ltx), ("My Wan", wan)):
            self.main_entry.ALL_PRESETS[name].t2i = self.main_entry.ALL_PRESETS[name].i2i = part

        def entered(*args):
            return self.presets.entered_from_another(*args, lambda checkpoint: checkpoint == "ltx.safetensors")

        on_screen = (1, 3, "Euler a", "LTX Distilled", 1, 8)
        self.assertTrue(entered("Wan 2.2", False, on_screen))
        self.assertTrue(entered("Wan 2.2", True, on_screen))
        # the user's own values under Wan, an LTX preset in the dropdown, and a name Forge does not have
        self.assertFalse(entered("Wan 2.2", False, (33, 3, "Euler a", "LTX Distilled", 1, 8)))
        self.assertFalse(entered("LTX Video", False, on_screen))
        self.assertFalse(entered("Gone", False, on_screen))
        # another model's preset counts when Forge keeps an LTX checkpoint for it
        on_screen = (81, 3, "Euler", "Simple", 1, 30)
        self.assertFalse(entered("Wan 2.2", False, on_screen))
        self.opts.forge_preset_models = {"My Wan": {"checkpoint": "wan.safetensors"}}
        self.assertFalse(entered("Wan 2.2", False, on_screen))
        self.opts.forge_preset_models = {"My Wan": {"checkpoint": "ltx.safetensors"}}
        self.assertTrue(entered("Wan 2.2", False, on_screen))
        self.assertFalse(entered("My Wan", False, on_screen))

    def test_ltx_keeps_the_batch_size_view(self):
        from forge_ltx.ui_state import preset_frame_view

        # what leaving an LTX checkpoint restores: the same view as is_video("ltx") (1) gave before the registry
        self.assertEqual(preset_frame_view(self.presets.preset_fps("LTX Video"), 3), preset_frame_view(1, 3))
        self.assertEqual(preset_frame_view(self.presets.preset_fps("Wan 2.2"), 17)["label"], "Frames")


class TablesFpsTests(PresetCase):
    """preset_fps before the registry: the value is the architecture, and is_video answers for it."""

    def test_frame_rate_by_architecture(self):
        frames = {"wan": 16}
        opts = types.SimpleNamespace(forge_preset="wan")
        presets = self.load({"modules_forge.presets": module("modules_forge.presets",
                                                             PresetArch=enum.Enum("PresetArch", {"sd": 1, "wan": 2}),
                                                             is_video=lambda arch: frames.get(arch, 1)),
                             "modules.shared": module("modules.shared", opts=opts)})
        self.assertFalse(presets.uses_registry())
        self.assertEqual((presets.preset_fps("ltx"), presets.preset_fps("wan"), presets.preset_fps()), (1, 16, 16))
        # no telling what a preset switch put on screen
        self.assertIsNone(presets.preset_values("wan", False))
        self.assertFalse(presets.entered_from_another("wan", False, (1, 1, "Euler a", "LTX Distilled", 1, 8), bool))


if __name__ == "__main__":
    unittest.main()
