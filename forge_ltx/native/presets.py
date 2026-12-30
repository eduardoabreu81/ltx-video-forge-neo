"""An "ltx" UI preset, added at runtime, in whichever preset system the installed Forge Neo has:
  - the preset registry (Forge Neo's presets rewrite): presets are JSON files, and an extension adds an architecture
    with register_arch from on_ui_settings, since Forge clears them before every UI build. The preset then shows in the
    Preset Editor, where the user can change it (user.json keeps the changes);
  - before it: PresetArch gains a member and the preset's options are registered through Forge Neo's own
    presets.register, so they match every other preset (as in the H3 and Qwen-Image 2.1 extensions).

Frames are left out on purpose: Forge's video presets step the Frames slider by the frame rate, while LTX needs its
8n + 1 grid, which the LTX panel sets when an LTX checkpoint is selected.
"""

from enum import Enum

from modules_forge import presets

from .schedules import DISTILLED_LABEL

PRESET = "ltx"
NAME = "LTX Video"  # the preset's name in the registry: the UI Preset dropdown shows it

# the distilled template of the ComfyUI LTX-2.5 workflows
SAMPLER = "Euler a"
SCHEDULER = DISTILLED_LABEL
STEPS = 8
CFG = 1.0
SHIFT = 1.0


def _add_enum_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]

    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)

    # EnumType.__setattr__ refuses new members, so go through type
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def _is_preset_option(key: str) -> bool:
    return key.startswith(f"{PRESET}_") or key.endswith(f"_{PRESET}")


def uses_registry() -> bool:
    """Whether this Forge Neo has the preset registry (register_arch) rather than the per-architecture tables."""
    return hasattr(presets, "register_arch")


def _selected() -> str:
    """The UI preset in use, as Forge keeps it in shared.opts.forge_preset: its name with the registry ("LTX Video", or
    a user's own from the Preset Editor), its architecture before it ("ltx")."""
    from modules import shared

    return getattr(shared.opts, "forge_preset", None) or ""


def _registry_preset(name: str):
    """The registry's Preset of that name, None when Forge has none by it. main_entry rebinds ALL_PRESETS at every UI
    build, so it is read at call time."""
    from modules_forge import main_entry

    return getattr(main_entry, "ALL_PRESETS", {}).get(name)


def preset_fps(name: str | None = None) -> int:
    """The frame rate of a UI preset, which steps Forge's Frames slider; 0 or 1 is not a video preset (Batch size).
    name is the preset as the UI Preset dropdown gives it, the selected one by default.
      - registry: the preset's fps, else its architecture's default's (as Forge's on_preset_change reads it); 0 when
        Forge has no such preset. LTX Video has none on purpose (see above);
      - before it: presets.is_video of the name, which is the architecture then: Wan's 16, 1 for the rest, ltx too."""
    if name is None:
        name = _selected()
    if not uses_registry():
        return presets.is_video(name)
    found = _registry_preset(name)
    if found is None:
        return 0
    from modules_forge import main_entry

    default = getattr(main_entry, "DEFAULTS", {}).get(found.arch, found)
    return found.fps or default.fps or 0


def preset_values(name: str, is_img2img: bool):
    """(batch size, sampler, schedule, CFG, steps) of a UI preset for the tab, as Forge's preset switch puts them on
    screen; 0 is a CFG or steps the preset leaves alone. None before the registry or for a name Forge does not have."""
    found = _registry_preset(name) if uses_registry() else None
    if found is None:
        return None
    own = found.i2i if is_img2img else found.t2i
    return own.batch_size, own.sampler, own.scheduler, own.cfg, own.step


def entered_from_another(name: str, is_img2img: bool, values, is_ltx) -> bool:
    """Whether the controls on screen on entering LTX (batch size, batch count, sampler, schedule, CFG, steps) were
    another preset's while the dropdown already showed name: a second preset switch came before the first was done, so
    they are not what the user had under it. The other one brought the LTX checkpoint: an LTX preset, or one Forge
    keeps an LTX checkpoint for (is_ltx tells, from its name). False without the registry, where there is no telling."""
    found = _registry_preset(name) if uses_registry() else None
    if found is None or found.arch == PRESET:
        return False
    from modules import shared
    from modules_forge import main_entry

    models = getattr(shared.opts, "forge_preset_models", None) or {}
    batch_size, _, sampler, scheduler, cfg, steps = values
    for other, preset in main_entry.ALL_PRESETS.items():
        own = preset_values(other, is_img2img)
        if (other != name and own[:3] == (batch_size, sampler, scheduler) and own[3] in (0, cfg) and own[4] in (0, steps)
                and (preset.arch == PRESET or is_ltx((models.get(other) or {}).get("checkpoint")))):
            return True
    return False


def preset() -> dict:
    """The preset for register_arch: the same values in txt2img, Hires. fix and img2img, with the Shift slider shown; a
    size of 0 keeps the one on screen, as in Forge's own presets. No frame rate, so Batch size stays (see above)."""
    first = {"sampler": SAMPLER, "scheduler": SCHEDULER, "step": STEPS, "cfg": CFG, "width": 0, "height": 0,
             "batch_size": 1, "shift": SHIFT}
    hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": STEPS, "cfg": CFG,
             "width": 0, "height": 0, "shift": SHIFT}
    return {"name": NAME, "arch": PRESET, "shift": True, "t2i": first, "hr": hires, "i2i": dict(first)}


def _register_arch() -> None:
    try:
        if PRESET not in presets.PresetArch.choices():  # already there: Forge's own, or registered this UI build
            presets.register_arch(PRESET, preset())
    except Exception as e:
        # the model still works: Euler a, LTX Distilled, 8 steps, CFG 1 by hand
        print(f"[LTX] could not add the {NAME} UI preset: {e}")


def hook() -> None:
    """With the preset registry, register the preset at every UI build. scripts/forge_ltx.py calls this on every load
    of the extension's scripts, a UI reload included, since Forge clears the callbacks then."""
    if not uses_registry():
        return
    from modules import script_callbacks

    script_callbacks.on_ui_settings(_register_arch)


def register() -> None:
    """The per-architecture tables of a Forge Neo without the preset registry (with it, hook() does the work)."""
    if uses_registry():
        return
    arch = _add_enum_member(presets.PresetArch, PRESET)

    presets.SAMPLERS[arch] = SAMPLER
    presets.SCHEDULERS[arch] = SCHEDULER
    presets.STEPS[arch] = STEPS
    presets.CFG[arch] = CFG
    presets.SHIFT[arch] = SHIFT

    from modules import shared

    templates: dict = {}
    presets.register(templates)
    for key, info in templates.items():
        if _is_preset_option(key) and key not in shared.opts.data_labels:
            shared.opts.add_option(key, info)
