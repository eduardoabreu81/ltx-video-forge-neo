"""Where the LTX video goes and what it is called: Forge Neo's own video folder and image naming rules (#3)."""

import json
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

# imported before the stand-ins go in: torch cannot be imported twice in a process
import torch

from forge_ltx import integration
from forge_ltx.contracts import GenerationRequest


class FilenameGenerator:
    """modules.images.FilenameGenerator, for the few patterns these tests use."""

    def __init__(self, p, seed, prompt, image, zip=False, basename=""):
        self.seed, self.prompt = seed, prompt

    def apply(self, text):
        values = {"seed": self.seed, "date": "2026-12-30", "prompt_spaces": self.prompt,
                  "prompt_words": " ".join(self.prompt.split()[:3])}
        return re.sub(r"\[(\w+)\]", lambda m: str(values.get(m.group(1), m.group(0))), text)


def get_next_sequence_number(path, basename):
    # modules.images: the highest leading number among the folder's files, plus one
    result = -1
    for name in os.listdir(path):
        try:
            result = max(int(os.path.splitext(name)[0].split("-")[0]), result)
        except ValueError:
            pass
    return result + 1


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


class P:
    prompt = "a bird takes off"
    prompts = ["a bird takes off"]
    negative_prompt = ""
    steps, sampler_name, scheduler, cfg_scale = 8, "Euler a", "LTX Distilled", 1.0

    def __init__(self, outpath_samples="", **override):
        self.outpath_samples = outpath_samples
        self.override_settings = override


class VideoNameTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.opts = types.SimpleNamespace(outdir_samples="", outdir_videos=str(self.root / "videos"), save_to_dirs=False,
                                          directories_filename_pattern="[date]", samples_filename_pattern="",
                                          save_images_add_number=True)
        images = module("modules.images", FilenameGenerator=FilenameGenerator,
                        get_next_sequence_number=get_next_sequence_number)
        shared = module("modules.shared", opts=self.opts, state=types.SimpleNamespace(interrupted=False))
        patcher = patch.dict(sys.modules, {"modules": module("modules", images=images, shared=shared),
                                           "modules.images": images, "modules.shared": shared})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_videos_folder_with_a_counter_that_keeps_counting(self):
        first = integration.video_target(P(), 123)
        self.assertEqual(first, (self.root / "videos" / "00000-123-a bird takes off.mp4").resolve())
        first.write_bytes(b"")
        first.with_suffix(".json").write_text("{}")
        self.assertEqual(integration.video_target(P(), 7).name, "00001-7-a bird takes off.mp4")

    def test_image_subfolders_and_pattern(self):
        self.opts.save_to_dirs = True
        target = integration.video_target(P(), 42)
        self.assertEqual(target, (self.root / "videos" / "2026-12-30" / "00000-42.mp4").resolve())
        self.opts.samples_filename_pattern = "[seed]-[prompt_words]"
        self.assertEqual(integration.video_target(P(), 42).name, "00000-42-a bird takes.mp4")
        # a pattern given with the request wins, as for images
        self.assertEqual(integration.video_target(P(samples_filename_pattern="ltx-[seed]"), 42).name, "00000-ltx-42.mp4")

    def test_single_output_directory_wins(self):
        self.opts.outdir_samples = str(self.root / "all")
        self.assertEqual(integration.video_target(P(), 1).parent, (self.root / "all").resolve())

    def test_without_the_counter_a_repeated_name_gets_a_suffix(self):
        self.opts.save_images_add_number = False
        self.opts.samples_filename_pattern = "[seed]"
        first = integration.video_target(P(), 5)
        self.assertEqual(first.name, "5.mp4")
        first.write_bytes(b"")
        self.assertEqual(integration.video_target(P(), 5).name, "5-1.mp4")

    def write(self, output):
        processed = types.SimpleNamespace(infotexts=["info"], info="info", comments="")
        generation = types.SimpleNamespace(decoded=torch.rand(9, 3, 64, 64), waveform=None, sample_rate=0, seed=123)
        request = GenerationRequest(width=64, height=64, frames=9, include_audio=False, output=output)
        integration._write_output(P(outpath_samples=str(self.root / "images")), processed, request, generation)
        return Path(processed.video_path)

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg on PATH")
    def test_the_video_and_its_settings_are_written_there(self):
        for number in range(2):
            path = self.write("Video")
            self.assertEqual(path, (self.root / "videos" / f"0000{number}-123-a bird takes off.mp4").resolve())
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["seed"], 123)
        self.assertEqual(len(list((self.root / "videos").iterdir())), 4)  # no scratch left behind

    def test_a_still_image_stays_with_the_images(self):
        path = self.write("Still image")
        self.assertEqual((path.parent, path.suffix), ((self.root / "images").resolve(), ".png"))
        self.assertTrue(path.with_suffix(".json").is_file())

    def test_the_settings_file_can_be_turned_off(self):
        self.opts.ltx_save_json = False
        path = self.write("Still image")
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_a_result_stays_when_its_settings_cannot_be_written(self):
        with patch.object(Path, "write_text", side_effect=PermissionError("read only")):
            self.assertTrue(self.write("Still image").is_file())


if __name__ == "__main__":
    unittest.main()
