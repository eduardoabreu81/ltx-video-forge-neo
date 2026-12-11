"""An "ltx" UI preset, added at runtime, in whichever preset system the installed Forge Neo has:
  - the preset registry (Forge Neo's presets rewrite): presets are JSON files, and an extension adds an architecture
    with register_arch from on_ui_settings, since Forge clears them before every UI build. The preset then shows in the
    Presets Editor, where the user can change it (user.json keeps the changes);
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
