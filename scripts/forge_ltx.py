"""Forge Neo discovers this always-on script when the extension is installed."""

import sys
import traceback
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules import script_callbacks, scripts, shared

from forge_ltx import integration, ui
from forge_ltx.native import compat

ENABLED = False

_problems = compat.check()

if _problems:
    compat.report(_problems)
else:
    try:
        from forge_ltx.native import patches

        patches.apply()
        ENABLED = True
    except Exception:
        print("[LTX] failed to enable, Forge Neo is unchanged:")
        traceback.print_exc()

if ENABLED:
    try:
        from forge_ltx.native import presets

        presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:
        print(f"[LTX] could not add its UI preset: {e}")


class Script(scripts.Script):
    sorting_priority = 10
    create_group = False

    def title(self):
        return "LTX Video"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if ENABLED else False

    def ui(self, is_img2img):
        self.panel = ui.Panel(is_img2img)
        self.infotext_fields = [(self.panel.fps, "LTX FPS"), (self.panel.strength, "LTX Keyframe strength"),
                                (self.panel.compression, "LTX Keyframe compression"), (self.panel.two_stage, "LTX Two stages")]
        return self.panel.inputs

    def before_process(self, p, output="Video", include_audio=True, fps=None, strength=None, compression=None, two_stage=False,
                       upscaler=None, *args):
        integration.script_before_process(p, output, include_audio, fps, strength, compression, two_stage, upscaler)

    def process(self, p, *args):
        integration.process(p)

    def process_before_every_sampling(self, p, *args, **kwargs):
        integration.before_sampling(p, kwargs["noise"])

    def post_sample(self, p, ps, *args):
        ps.samples = integration.post_sample(p, ps.samples)

    def postprocess(self, p, processed, *args):
        integration.postprocess(p, processed)


def settings():
    section = ("forge_ltx", "LTX Video")
    shared.opts.add_option("ltx_ffmpeg_path", shared.OptionInfo("", "LTX FFmpeg executable (empty = automatic)", section=section))
    shared.opts.add_option(integration.JSON_SETTING, shared.OptionInfo(
        True, "Save the settings in a .json file next to each video or still image", section=section).info("they are always inside the file too"))


script_callbacks.on_ui_settings(settings)
# a rebuilt UI starts with no panels: the ones of a previous build can never bind again
script_callbacks.on_before_ui(ui.reset)
script_callbacks.on_after_component(ui.capture)
script_callbacks.on_ui_tabs(ui.bind_all)
script_callbacks.on_app_started(ui.check_bindings)
script_callbacks.on_script_unloaded(ui.reset)
