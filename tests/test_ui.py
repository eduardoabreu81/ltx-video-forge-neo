"""The LTX panel's checkpoint event on a real Gradio build: what entering and leaving an LTX checkpoint does to Forge's
own controls. No web server, no Forge."""

import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

# imported before the stand-ins go in: torch cannot be imported twice in a process
import torch  # noqa: F401

from forge_ltx.native import schedules  # noqa: F401

NOTHING = {"__type__": "update"}
WAN = (81, 1, "Euler", "Simple", 5, 20)  # what Forge's preset switch puts on screen for the wan preset below
LTX = (1, 3, "Euler a", "LTX Distilled", 1, 8)  # and for the ltx one, with the user's Batch Count


@unittest.skipUnless(importlib.util.find_spec("gradio"), "needs gradio")
class PresetSwitchTests(unittest.TestCase):
    def setUp(self):
        import gradio as gr

        from forge_ltx import ui

        def preset(name, fps, *values):
            part = types.SimpleNamespace(**dict(zip(("batch_size", "sampler", "scheduler", "cfg", "step"), values)))
            return types.SimpleNamespace(name=name, arch=name, t2i=part, hr=part, i2i=part, fps=fps)

        # Forge Neo's preset registry, as far as native/presets.py reads it
        every = {p.name: p for p in (preset("sd", 0, 1, "DPM++ 2M", "Automatic", 7, 20), preset("wan", 16, 81, "Euler", "Simple", 5, 20),
                                     preset("ltx", 0, 1, "Euler a", "LTX Distilled", 1.0, 8))}
        forge = types.ModuleType("modules_forge")
        forge.main_entry = types.ModuleType("modules_forge.main_entry")
        forge.main_entry.ALL_PRESETS = forge.main_entry.DEFAULTS = every
        forge.presets = types.ModuleType("modules_forge.presets")
        forge.presets.register_arch = lambda arch, preset: None
        sys.modules.pop("forge_ltx.native.presets", None)
        self.addCleanup(sys.modules.pop, "forge_ltx.native.presets", None)
        # Forge stores a checkpoint per preset, so another model's can hold an LTX one
        modules = types.ModuleType("modules")
        modules.shared = types.SimpleNamespace(opts=types.SimpleNamespace(forge_preset_models={
            "sd": {"checkpoint": "ltx.safetensors"}, "wan": {"checkpoint": "other.safetensors"}}))
        patches = [patch.dict(sys.modules, {"modules": modules, "modules_forge": forge, "modules_forge.presets": forge.presets,
                                            "modules_forge.main_entry": forge.main_entry}),
                   patch.object(ui, "checkpoint_info", lambda value: types.SimpleNamespace(filename=value)),
                   patch.object(ui, "inspect_model", self.inspect), patch.object(ui, "upscaler_names", list)]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        ui.reset()
        self.addCleanup(ui.reset)
        with gr.Blocks() as demo:
            for component in (gr.Slider(1, 8, value=1, step=1, label="Batch Size", elem_id="txt2img_batch_size"),
                              gr.Slider(1, 128, value=1, step=1, label="Batch Count", elem_id="txt2img_batch_count"),
                              gr.Dropdown(["Euler a", "Euler", "DPM++ 2M"], elem_id="txt2img_sampling"),
                              gr.Dropdown(["LTX Distilled", "Simple", "Automatic"], elem_id="txt2img_scheduler"),
                              gr.Slider(1, 24, value=7, elem_id="txt2img_cfg_scale"),
                              gr.Slider(1, 150, value=20, step=1, elem_id="txt2img_steps")):
                ui.capture(component)
            panel = ui.Panel(False)
            for component in (gr.Dropdown(["sd", "wan", "ltx"], value="sd", elem_id="forge_ui_preset"),
                              gr.Dropdown(["ltx.safetensors", "other.safetensors"], elem_id="setting_sd_model_checkpoint"),
                              gr.Dropdown([], multiselect=True, elem_id="setting_sd_modules")):
                ui.capture(component)
        self.assertTrue(panel.bound)
        self.update = next(fn.fn for fn in demo.fns.values() if getattr(fn.fn, "__name__", "") == "update")

    @staticmethod
    def inspect(filename):
        if not filename.startswith("ltx"):
            return None
        return types.SimpleNamespace(role="dit", is_dev=False, variant="2.5")

    def call(self, checkpoint, saved, native, preset, output="Video"):
        """(panel visible, saved, the six native updates: batch size, batch count, sampler, schedule, CFG, steps)"""
        with patch("forge_ltx.models.resolve_components", side_effect=self.no_components), \
                patch("forge_ltx.integration.module_paths", lambda values: []):
            result = self.update(checkpoint, output, 24, [], saved, *native, preset)
        return result[0]["visible"], result[6], result[9:15]

    @staticmethod
    def no_components(*_args):
        from forge_ltx.contracts import LTXError

        raise LTXError("not in this test")

    def enter(self, output="Video"):
        visible, saved, native = self.call("ltx.safetensors", {"active": False}, (2, 3, "DPM++ 2M", "Automatic", 7, 30), "sd",
                                           output)
        self.assertTrue(visible)
        self.assertEqual((native[1]["value"], native[1]["visible"]), (1, False))
        self.assertEqual([update["value"] for update in native[2:]], ["Euler a", "LTX Distilled", 1.0, 8])
        return saved

    def assert_wan(self, native):
        """The wan preset on screen, with the user's Batch Count back."""
        self.assertEqual([update["value"] for update in native], [81, 3, "Euler", "Simple", 5, 20])
        self.assertEqual((native[0]["label"], native[0]["maximum"], native[0]["step"], native[0]["visible"]),
                         ("Frames", 241, 16, True))
        self.assertTrue(native[1]["visible"])

    def test_another_preset_keeps_its_own_values(self):
        # Forge's preset switch has already applied Wan's frames, sampler, schedule, CFG and steps (#3)
        for output in ("Video", "Still image"):  # a still image hides the Frames slider, and Forge leaves it hidden
            with self.subTest(output=output):
                visible, saved, native = self.call("other.safetensors", self.enter(output), WAN, "wan", output)
                self.assertFalse(visible)
                self.assert_wan(native)
                self.assertNotIn("native", saved)
                self.assertNotIn("native_preset", saved)
                # the module change that follows the checkpoint's leaves everything alone
                self.assertEqual(self.call("other.safetensors", saved, (81, 3, *WAN[2:]), "wan", output)[2], [NOTHING] * 6)

    def test_two_quick_preset_switches(self):
        # entered with the dropdown still on LTX or already on Wan, and left with Wan's values on screen or with the
        # ones LTX sets on entering, which reached it after Wan's
        for entered in ("ltx", "wan"):
            for on_screen in (WAN, (121, 1, "Euler a", "LTX Distilled", 1, 8), (9, 1, "Euler a", "LTX Distilled", 1, 8)):
                for output in ("Video", "Still image"):
                    with self.subTest(entered=entered, on_screen=on_screen, output=output):
                        _, saved, _ = self.call("ltx.safetensors", {"active": False}, LTX, entered, output)
                        self.assert_wan(self.call("other.safetensors", saved, on_screen, "wan", output)[2])

    def test_a_quick_switch_from_another_models_preset_that_keeps_an_ltx_checkpoint(self):
        # the snapshot has sd's values and wan's name
        for on_screen in (WAN, (121, 1, "Euler a", "LTX Distilled", 1, 8)):
            with self.subTest(on_screen=on_screen):
                _, saved, _ = self.call("ltx.safetensors", {"active": False}, (1, 3, "DPM++ 2M", "Automatic", 7, 20), "wan")
                self.assert_wan(self.call("other.safetensors", saved, on_screen, "wan")[2])

    def test_a_checkpoint_change_under_wan_restores_the_users_own_values(self):
        before = (33, 2, "DPM++ 2M", "Automatic", 7, 20)
        _, saved, _ = self.call("ltx.safetensors", {"active": False}, before, "wan")
        _, _, native = self.call("other.safetensors", saved, (121, 1, "Euler a", "LTX Distilled", 1, 8), "wan")
        self.assertEqual([update["value"] for update in native], list(before))

    def test_a_preset_without_registry_or_name_only_gets_back_what_ltx_hides(self):
        _, _, native = self.call("other.safetensors", self.enter("Still image"), WAN, "gone", "Still image")
        self.assertEqual(native[0], {"visible": True, **NOTHING})
        self.assertEqual((native[1]["value"], native[1]["visible"]), (3, True))
        self.assertEqual(native[2:], [NOTHING] * 4)

    def test_a_checkpoint_change_in_the_ltx_preset_restores_what_was_there(self):
        _, saved, _ = self.call("ltx.safetensors", {"active": False}, LTX, "ltx")
        _, _, native = self.call("other.safetensors", saved, (121, 1, "Euler a", "LTX Distilled", 1, 8), "ltx")
        self.assertEqual([update["value"] for update in native], list(LTX))
        self.assertEqual((native[0]["maximum"], native[0]["label"]), (8, "Batch Size"))

    def test_a_checkpoint_change_in_the_same_preset_restores_everything(self):
        _, saved, native = self.call("other.safetensors", self.enter(), (121, 1, "Euler a", "LTX Distilled", 1, 8), "sd")
        self.assertEqual([update["value"] for update in native], [2, 3, "DPM++ 2M", "Automatic", 7, 30])
        self.assertEqual((native[0]["maximum"], native[0]["label"], native[0]["visible"]), (8, "Batch Size", True))
        self.assertNotIn("native", saved)


if __name__ == "__main__":
    unittest.main()
