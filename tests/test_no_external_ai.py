from pathlib import Path

FORBIDDEN = ("google.generativeai", "openai", "anthropic", "gemini", "@anthropic-ai", "langchain_openai")
ROOT = Path(__file__).resolve().parents[1]


def test_no_external_ai_api_is_referenced_in_source_or_tests() -> None:
    offenders: list[str] = []
    for path in [*ROOT.joinpath("pow_ml").rglob("*.py"), *ROOT.joinpath("tests").rglob("*.py")]:
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8").casefold()
        for token in FORBIDDEN:
            if token in text:
                offenders.append(f"{path.relative_to(ROOT)}: {token}")
    assert offenders == []
