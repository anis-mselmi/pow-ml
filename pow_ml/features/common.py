SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "postgresql": ("sql",),
    "sql": ("postgresql",),
    "docker compose": ("docker",),
    "spring boot": (),
    "machine learning": ("pytorch",),
    "junit": ("java",),
    "react router": ("react",),
    "testing library": ("react",),
    "node.js": ("typescript",),
}

LEVEL_WEIGHT: dict[int, float] = {1: 0.3, 2: 0.5, 3: 0.75, 4: 0.9, 5: 1.0}

ALIAS_DISCOUNT = 0.6


def normalise(text: str) -> str:
    return text.strip().casefold()
