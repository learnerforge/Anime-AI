"""Character continuity: fixed seed plus one canonical prompt clause.

Adapters and LoRA need PyTorch (blocked by Smart App Control), so the cheapest
continuity mechanism available is textual and numeric:

    - one canonical description string per character (`description`)
    - one fixed base seed per character (`seed`)
    - every character shot embeds the same `{character}` placeholder first, and
      varies only what comes after it (setting, pose, expression)

This is not identity preservation -- it cannot stop an SD1.5 checkpoint from
drifting to a different face. It removes the avoidable drift caused by
changing seed or rewording the character between keys, and gives a contact
sheet a stable baseline to judge.
"""
from __future__ import annotations

PLACEHOLDER = "{character}"


def render_prompt(template: str, character: dict | None = None
                  ) -> tuple[str, int | None]:
    """Expand `{character}` and return (prompt, character_seed_or_none).

    The character seed is only offered when the placeholder was actually used,
    so an environment shot in the same sheet never accidentally inherits the
    character's seed.
    """
    used = PLACEHOLDER in template
    seed = None
    if used:
        if not character or not str(character.get("description", "")).strip():
            raise ValueError("prompt uses {character} but the sheet has no "
                             "character description")
        template = template.replace(PLACEHOLDER,
                                    str(character["description"]).strip())
        if character.get("seed") is not None:
            seed = int(character["seed"])
    return template, seed


def prompt_for(entry: dict, sheet: dict) -> tuple[str, int]:
    """Resolve one sheet entry into (prompt, seed)."""
    prompt, char_seed = render_prompt(str(entry["prompt"]), sheet.get("character"))
    seed = entry.get("seed", char_seed)
    if seed is None:
        seed = 0
    return prompt, int(seed)
