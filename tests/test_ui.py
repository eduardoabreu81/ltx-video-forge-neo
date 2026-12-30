"""The LTX panel's checkpoint event on a real Gradio build: what entering and leaving an LTX checkpoint does to Forge's
own controls. No web server, no Forge."""

import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

# imported before the stand-ins go in: torch cannot be imported twice in a process
import torch  # noqa: F401

NOTHING = {"__type__": "update"}
FPS = {"wan": 16}
WAN = (81, 1, "Euler", "Simple", 5, 20)  # what Forge's preset switch puts on screen


@unittest.skipUnless(importlib.util.find_spec("gradio"), "needs gradio")
class PresetSwitchTests(unittest.TestCase):
    def setUp(self):
        import gradio as gr

        from forge_ltx import ui

        stub = types.ModuleType("forge_ltx.native.presets")
        stub.preset_fps = lambda name=None: FPS.get(name, 1)
        stub.shows_preset = lambda name, is_img2img, values: name == "wan" and tuple(values) == WAN
        patches = [patch.dict(sys.modules, {"forge_ltx.native.presets": stub}),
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

    def test_another_preset_keeps_its_own_values(self):
        # Forge's preset switch has already applied Wan's frames, sampler, schedule, CFG and steps (#3)
        visible, saved, native = self.call("other.safetensors", self.enter(), WAN, "wan")
        self.assertFalse(visible)
        self.assertEqual(native[0], {"visible": True, **NOTHING})
        self.assertEqual((native[1]["value"], native[1]["visible"]), (3, True))
        self.assertEqual(native[2:], [NOTHING] * 4)
        self.assertNotIn("native", saved)
        self.assertNotIn("native_preset", saved)
        # the module change that follows the checkpoint's leaves everything alone
        self.assertEqual(self.call("other.safetensors", saved, (81, 3, "Euler", "Simple", 5, 20), "wan")[2], [NOTHING] * 6)

    def test_two_quick_preset_switches(self):
        # the LTX event ran when the dropdown already showed the next preset, so the snapshot carries that name
        native = (1, 1, "Euler a", "LTX Distilled", 1, 8)
        _, saved, _ = self.call("ltx.safetensors", {"active": False}, native, "wan")
        _, _, native = self.call("other.safetensors", saved, WAN, "wan")
        self.assertEqual(native[0], {"visible": True, **NOTHING})
        self.assertEqual((native[1]["value"], native[1]["visible"]), (1, True))
        self.assertEqual(native[2:], [NOTHING] * 4)

    def test_leaving_a_still_image_shows_the_frames_slider_again(self):
        # a still image hides it, and Forge's preset switch does not touch its visibility
        _, _, native = self.call("other.safetensors", self.enter("Still image"), WAN, "wan",
                                 "Still image")
        self.assertEqual(native[0], {"visible": True, **NOTHING})

    def test_a_checkpoint_change_in_the_same_preset_restores_everything(self):
        _, saved, native = self.call("other.safetensors", self.enter(), (121, 1, "Euler a", "LTX Distilled", 1, 8), "sd")
        self.assertEqual([update["value"] for update in native], [2, 3, "DPM++ 2M", "Automatic", 7, 30])
        self.assertEqual((native[0]["maximum"], native[0]["label"], native[0]["visible"]), (8, "Batch Size", True))
        self.assertNotIn("native", saved)


if __name__ == "__main__":
    unittest.main()
