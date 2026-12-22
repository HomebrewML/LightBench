"""Drop-in Optuna BaseSampler wrapper for PrismBO."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import optuna
from optuna.distributions import BaseDistribution
from optuna.samplers import BaseSampler, RandomSampler
from optuna.study import Study, StudyDirection
from optuna.trial import FrozenTrial, TrialState

from .optimizer import PrismBO, PrismBOConfig
from .space import SearchSpace
from .telemetry import TrialTelemetry

_TELEMETRY_ATTR = "telemetry"


class PrismBOSampler(BaseSampler):
    """Optuna-compatible sampler wrapping PrismBO with optional telemetry ingestion.

    Pass a TrialTelemetry object (or its .to_dict() representation) via
    ``trial.set_user_attr("telemetry", tel.to_dict())`` to unlock stability GP
    and per-group hypergradient diagnostics automatically.
    """

    def __init__(
        self,
        search_space: Mapping[str, BaseDistribution] | None = None,
        *,
        config: PrismBOConfig | None = None,
        seed: int | None = None,
        telemetry_attr: str = _TELEMETRY_ATTR,
        independent_sampler: BaseSampler | None = None,
    ) -> None:
        self._fixed_search_space: dict[str, BaseDistribution] | None = (
            dict(search_space) if search_space is not None else None
        )
        self._config = config if config is not None else PrismBOConfig()
        self._seed = 0 if seed is None else int(seed)
        self._telemetry_attr = telemetry_attr
        self._independent_sampler = independent_sampler or RandomSampler(seed=seed)

        self._space: SearchSpace | None = (
            SearchSpace.from_optuna(self._fixed_search_space) if self._fixed_search_space else None
        )
        self._opt: PrismBO | None = (
            PrismBO(self._space, config=self._config, seed=self._seed) if self._space is not None else None
        )
        self._seen_trial_ids: set[int] = set()
        self._pending_telemetry: dict[int, TrialTelemetry] = {}

    @property
    def optimizer(self) -> PrismBO | None:
        return self._opt

    def attach_telemetry(self, trial_number_or_id: int, telemetry: TrialTelemetry) -> None:
        """Optionally attach telemetry directly when running outside user_attrs JSON."""
        self._pending_telemetry[int(trial_number_or_id)] = telemetry

    def _ensure_optimizer(self, search_space: Mapping[str, BaseDistribution]) -> PrismBO:
        if self._opt is None or self._space is None or self._space.names != list(search_space.keys()):
            self._space = SearchSpace.from_optuna(search_space)
            self._opt = PrismBO(self._space, config=self._config, seed=self._seed)
            self._seen_trial_ids.clear()
        return self._opt

    def _extract_telemetry(self, trial: FrozenTrial) -> TrialTelemetry | None:
        if trial.number in self._pending_telemetry:
            return self._pending_telemetry[trial.number]
        if trial._trial_id in self._pending_telemetry:
            return self._pending_telemetry[trial._trial_id]
        raw = trial.user_attrs.get(self._telemetry_attr)
        if raw is None:
            return None
        if isinstance(raw, TrialTelemetry):
            return raw
        if isinstance(raw, Mapping):
            try:
                return TrialTelemetry.from_dict(raw)
            except (TypeError, ValueError, KeyError):
                return None
        return None

    def _observe_trial(
        self,
        study: Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        if self._opt is None or self._space is None:
            return
        if trial._trial_id in self._seen_trial_ids:
            return
        if not all(name in trial.params for name in self._space.names):
            return

        sign = 1.0 if study.direction == StudyDirection.MINIMIZE else -1.0
        if state == TrialState.COMPLETE and values is not None and len(values) > 0:
            raw_v = float(values[0])
            loss = sign * raw_v if math.isfinite(raw_v) else float("inf")
        else:
            loss = float("inf")

        tel = self._extract_telemetry(trial)
        self._opt.observe(trial.params, loss, telemetry=tel)
        self._seen_trial_ids.add(trial._trial_id)

    def _sync_study(self, study: Study) -> None:
        if self._opt is None:
            return
        trials = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL))
        for t in trials:
            if t._trial_id not in self._seen_trial_ids:
                self._observe_trial(study, t, t.state, t.values)

    def infer_relative_search_space(self, study: Study, trial: FrozenTrial) -> dict[str, BaseDistribution]:
        if self._fixed_search_space is not None:
            return dict(self._fixed_search_space)
        return optuna.search_space.intersection_search_space(study.get_trials(deepcopy=False))

    def sample_relative(
        self,
        study: Study,
        trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, Any]:
        if not search_space:
            return {}
        opt = self._ensure_optimizer(search_space)
        self._sync_study(study)
        return opt.suggest(n=1)[0]

    def sample_independent(
        self,
        study: Study,
        trial: FrozenTrial,
        param_name: str,
        param_distribution: BaseDistribution,
    ) -> Any:
        return self._independent_sampler.sample_independent(study, trial, param_name, param_distribution)

    def after_trial(
        self,
        study: Study,
        trial: FrozenTrial,
        state: TrialState,
        values: Sequence[float] | None,
    ) -> None:
        if state in (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL):
            self._observe_trial(study, trial, state, values)
        self._independent_sampler.after_trial(study, trial, state, values)

    def reseed_rng(self) -> None:
        self._independent_sampler.reseed_rng()
