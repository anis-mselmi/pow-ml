"""Serving layer. Each model component loads independently and falls back to RulesPredictor on its own."""

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pow_ml import FEATURE_SCHEMA_VERSION, __version__
from pow_ml.artifacts import read_metadata
from pow_ml.features.match import challenge_document_text, engineer_profile_text
from pow_ml.rules import RULES_MODEL_VERSION, RulesPredictor
from pow_ml.schemas import (
    ChallengeIn,
    EngineerIn,
    QuizAnswerIn,
    RankResult,
    ScoreResult,
    SkillLevels,
    SubmissionIn,
)

if TYPE_CHECKING:
    from pow_ml.models.embed import EmbedModel
    from pow_ml.models.rank import RankModel
    from pow_ml.models.score import ScoreModel
    from pow_ml.models.skill_irt import SkillIRT

logger = logging.getLogger(__name__)

COMPONENTS: tuple[str, ...] = ("skill", "embed", "rank", "score")
SYNTHETIC_SUFFIX = "+synthetic-demo"
SYNTHETIC_REASON = "synthetic demo model (allow_synthetic); trained on generated data, not for real users"
MODEL_NAMES: dict[str, str] = {"skill": "pow-skill", "embed": "pow-embed", "rank": "pow-rank", "score": "pow-score"}
EMBED_BASE_REVISION = "pow-embed-base"
HUB_OWNER = "anis-mselmi"


@dataclass(frozen=True)
class ComponentStatus:
    name: str
    revision: str | None
    enabled: bool
    model_version: str
    reason: str
    synthetic: bool = False

    @property
    def source(self) -> str:
        return "model" if self.enabled else "rules"


def _disabled(name: str, revision: str | None, reason: str) -> ComponentStatus:
    logger.warning("component %s disabled, rules used: %s", name, reason)
    return ComponentStatus(
        name=name, revision=revision, enabled=False, model_version=RULES_MODEL_VERSION, reason=reason
    )


def _fetch_from_hub(name: str, revision: str, token: str, destination: Path) -> Path:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=f"{HUB_OWNER}/{MODEL_NAMES[name]}",
        revision=revision,
        token=token,
        local_dir=str(destination),
    )
    return Path(path)


def _resolve_directory(name: str, revision: str, cache_dir: Path, hub_token: str | None) -> tuple[Path | None, str]:
    local = cache_dir / MODEL_NAMES[name] / revision
    if local.is_dir():
        return local, ""
    if not hub_token:
        return None, "not in local cache and HF_TOKEN is not set, so the Hub was not contacted"
    try:
        return _fetch_from_hub(name, revision, hub_token, local), ""
    except Exception as exc:
        return None, f"Hub fetch failed: {exc}"


def _load_component(
    name: str, revision: str | None, cache_dir: Path, hub_token: str | None, allow_synthetic: bool = False
) -> tuple[Any, ComponentStatus]:
    if revision is None:
        return None, _disabled(name, revision, "no revision configured")
    if name == "embed" and revision == EMBED_BASE_REVISION:
        try:
            from pow_ml.models.embed import BASE_VERSION, MODEL_BASE, EmbedModel

            model = EmbedModel(MODEL_BASE, BASE_VERSION)
        except Exception as exc:
            return None, _disabled(name, revision, f"base model failed to load: {exc}")
        return model, ComponentStatus(
            name=name,
            revision=revision,
            enabled=True,
            model_version=EMBED_BASE_REVISION,
            reason="base model, not trained",
        )

    directory, reason = _resolve_directory(name, revision, cache_dir, hub_token)
    if directory is None:
        return None, _disabled(name, revision, reason)
    try:
        metadata = read_metadata(directory)
    except Exception as exc:
        return None, _disabled(name, revision, f"metadata.json missing or unreadable: {exc}")
    if metadata.name != MODEL_NAMES[name]:
        return None, _disabled(name, revision, f"artifact is {metadata.name}, expected {MODEL_NAMES[name]}")
    if metadata.feature_schema_version != FEATURE_SCHEMA_VERSION:
        return None, _disabled(
            name,
            revision,
            f"incompatible feature_schema_version {metadata.feature_schema_version}, expected {FEATURE_SCHEMA_VERSION}",
        )
    if metadata.synthetic and not allow_synthetic:
        return None, _disabled(name, revision, "synthetic artifact; only models trained on real data are served")
    try:
        model = _instantiate(name, directory, metadata.model_version)
    except Exception as exc:
        return None, _disabled(name, revision, f"failed to load: {exc}")
    version = f"{metadata.model_version}{SYNTHETIC_SUFFIX}" if metadata.synthetic else metadata.model_version
    return model, ComponentStatus(
        name=name,
        revision=revision,
        enabled=True,
        model_version=version,
        reason=SYNTHETIC_REASON if metadata.synthetic else "loaded",
        synthetic=metadata.synthetic,
    )


def _instantiate(name: str, directory: Path, model_version: str) -> Any:
    if name == "skill":
        from pow_ml.models.skill_irt import SkillIRT

        return SkillIRT.load(directory)
    if name == "embed":
        from pow_ml.models.embed import EmbedModel

        return EmbedModel.load(directory / "model", model_version)
    if name == "rank":
        from pow_ml.models.rank import RankModel

        return RankModel.load(directory)
    if name == "score":
        from pow_ml.models.score import ScoreModel

        model = ScoreModel.load(directory)
        encoder = None
        if model.code_dims:
            from pow_ml.models.code_embed import UniXcoderEncoder

            encoder = UniXcoderEncoder()
        return ScoreComponent(model=model, encoder=encoder)
    raise ValueError(f"no loader for {name}")


@dataclass(frozen=True)
class ScoreComponent:
    """A loaded pow-score model and, when it uses code features, its local code encoder."""

    model: "ScoreModel"
    encoder: Any


def load_all(
    revisions: dict[str, str | None],
    cache_dir: Path,
    hub_token: str | None = None,
    *,
    allow_synthetic: bool = False,
) -> "ModelPredictor":
    """Load each configured component independently; anything that cannot be served uses rules.

    allow_synthetic is for local demos only: synthetic artifacts then load, flagged in their status and with
    `+synthetic-demo` appended to every model_version they return. Never set it where real users are served.
    """
    unknown = set(revisions) - set(COMPONENTS)
    if unknown:
        raise ValueError(f"unknown components: {sorted(unknown)}")
    token = hub_token if hub_token is not None else os.environ.get("HF_TOKEN") or None
    models: dict[str, Any] = {}
    statuses: dict[str, ComponentStatus] = {}
    for name in COMPONENTS:
        model, status = _load_component(name, revisions.get(name), cache_dir, token, allow_synthetic)
        models[name] = model
        statuses[name] = status
    return ModelPredictor(
        rules=RulesPredictor(),
        skill=models["skill"],
        embed=models["embed"],
        statuses=statuses,
        rank=models["rank"],
        score=models["score"],
    )


def _answers_frame(answers: list[QuizAnswerIn], engineer_id: str) -> pd.DataFrame:
    rows = [
        {
            "engineer_id": a.engineer_id,
            "question_id": a.question_id,
            "skill": a.skill,
            "difficulty": a.difficulty,
            "correct": a.correct,
        }
        for a in answers
        if a.engineer_id == engineer_id
    ]
    return pd.DataFrame(rows, columns=["engineer_id", "question_id", "skill", "difficulty", "correct"])


class ModelPredictor:
    """PredictorProtocol implementation. Only skill_levels uses a model today; everything else is rules."""

    def __init__(
        self,
        rules: RulesPredictor,
        skill: "SkillIRT | None",
        embed: "EmbedModel | None",
        statuses: dict[str, ComponentStatus],
        rank: "RankModel | None" = None,
        score: "ScoreComponent | None" = None,
    ) -> None:
        self._rules = rules
        self._skill = skill
        self._embed = embed
        self._rank = rank
        self._score = score
        self._statuses = dict(statuses)
        self._lock = threading.Lock()

    @property
    def components(self) -> dict[str, ComponentStatus]:
        return dict(self._statuses)

    def rank(self, engineer: EngineerIn, challenges: list[ChallengeIn]) -> RankResult:
        """Rules decide eligibility, reasons and missing skills; pow-rank, when served, reorders eligible items."""
        result = self._rules.rank(engineer, challenges)
        if self._rank is None:
            return result
        eligible = [item for item in result.items if item.eligible and item.features is not None]
        if not eligible:
            return result
        try:
            from pow_ml.explain import explain
            from pow_ml.features.rank import vector
            from pow_ml.models.rank import to_unit_score

            rows = [item.features or {} for item in eligible]
            matrix = np.asarray([vector(row) for row in rows])
            with self._lock:
                scores = to_unit_score(self._rank.predict(matrix))
                explained = explain(self._rank, rows)
        except Exception as exc:
            logger.warning("rank model failed for engineer %s, rules used: %s", engineer.id, exc)
            return result
        update = {
            item.id: {"score": round(float(score), 4), "reasons": [*why, *item.reasons[:1]]}
            for item, score, why in zip(eligible, scores, explained, strict=True)
        }
        items = [item.model_copy(update=update[item.id]) if item.id in update else item for item in result.items]
        items.sort(key=lambda m: (not m.eligible, -m.score, m.id))
        return RankResult(items=items, source="model", model_version=self._statuses["rank"].model_version)

    def rank_candidates(self, challenge: ChallengeIn, engineers: list[EngineerIn]) -> RankResult:
        return self._rules.rank_candidates(challenge, engineers)

    def score(self, submission: SubmissionIn) -> ScoreResult:
        """An advisory rubric draft (0-100 per criterion) with a confidence, or the rules' empty draft."""
        if self._score is None:
            return self._rules.score(submission)
        try:
            from pow_ml.features.submission import submission_features
            from pow_ml.schemas import RubricScores

            frame = pd.DataFrame([submission_features(submission)])
            diffs: list[str | None] = [submission.evidence.diff_text]
            with self._lock:
                drafts, confidence = self._score.model.predict(frame, diffs, self._score.encoder)
            draft = RubricScores(**{c: round(float(drafts[c].iloc[0]), 1) for c in drafts.columns})
        except Exception as exc:
            logger.warning("score model failed for submission %s, rules used: %s", submission.id, exc)
            return self._rules.score(submission)
        return ScoreResult(
            draft=draft,
            confidence=round(float(confidence[0]), 3),
            source="model",
            model_version=self._statuses["score"].model_version,
        )

    def skill_levels(self, engineer_id: str, answers: list[QuizAnswerIn]) -> SkillLevels:
        rules_result = self._rules.skill_levels(engineer_id, answers)
        if self._skill is None:
            return rules_result
        frame = _answers_frame(answers, engineer_id)
        if frame.empty:
            return rules_result
        try:
            with self._lock:
                levels = self._skill.infer(frame).get(engineer_id, {})
        except Exception as exc:
            logger.warning("skill model failed for engineer %s, rules used: %s", engineer_id, exc)
            return rules_result
        if not levels:
            return rules_result
        return SkillLevels(
            levels=levels,
            source="model",
            model_version=self._statuses["skill"].model_version,
        )

    def similarity(self, engineer: EngineerIn, challenge: ChallengeIn) -> float | None:
        """Cosine similarity of profile and challenge text from the embedding model, or None when it is disabled."""
        if self._embed is None:
            return None
        try:
            with self._lock:
                vectors = self._embed.encode([engineer_profile_text(engineer), challenge_document_text(challenge)])
        except Exception as exc:
            logger.warning("embedding failed, similarity unavailable: %s", exc)
            return None
        return float(np.dot(vectors[0], vectors[1]))

    def info(self) -> dict[str, str]:
        base = self._rules.info()
        out = {
            "name": "pow-ml-model-predictor",
            "version": __version__,
            "model_version": RULES_MODEL_VERSION,
            "feature_schema_version": str(FEATURE_SCHEMA_VERSION),
        }
        for name in COMPONENTS:
            status = self._statuses[name]
            out[f"{name}_source"] = status.source
            out[f"{name}_model_version"] = status.model_version
            out[f"{name}_reason"] = status.reason
            out[f"{name}_synthetic"] = "yes" if status.synthetic else "no"
        out["rules_model_version"] = base["model_version"]
        return out
