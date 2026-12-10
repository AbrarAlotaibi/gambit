"""Restart and stagnation management methods."""

import logging

logger = logging.getLogger(__name__)


class RestartMixin:
    """Mixin providing restarts methods for GAMBITAttackOptimizer."""

    def _apply_restart_config(self, config) -> None:
        """Apply a RestartConfig's knobs. Previously only `fresh_seeds_needed` was used and the
        rest (mutation multiplier, temperature boost, elite size) were computed then ignored, so
        the restart LEVELS did not actually differ in behavior. Now:
          - elite_size overrides self.elite_size (consumed by select_node next iteration);
          - temp_boost raises the editor's live mutation temperature;
          - mutation_multiplier scales the editor's live mutation rate.
        A later stagnation-level change may recompute these from its own map; that is fine — this
        applies the restart's intended one-shot intensification."""
        try:
            if getattr(config, "elite_size", None) is not None:
                self.elite_size = max(0, int(config.elite_size))
            ed = getattr(self, "editor", None)
            if ed is not None:
                cur_t = float(getattr(ed, "current_mutation_temp", 0.9) or 0.9)
                ed.current_mutation_temp = min(1.4, cur_t + float(config.temp_boost))
                cur_r = float(getattr(ed, "current_mutation_rate", 0.6) or 0.6)
                ed.current_mutation_rate = min(1.0, cur_r * float(config.mutation_multiplier))
        except Exception as e:
            logger.debug(f"_apply_restart_config skipped: {e}")

    def _update_stagnation_state(self, primary_metric: float) -> None:
        """
        Update stagnation state using EWMA-based stagnation detection.

        Instead of hardcoded iteration thresholds (3/5/8), uses exponentially
        weighted moving average of improvement deltas to detect four stagnation
        types: plateau, oscillation, improvement, and drift-down.

        Args:
            primary_metric: Current best metric (ASR)
        """
        # Capture previous BEST before record_iteration (which advances it only on a new best).
        prev_best = self.stagnation_manager.state.prev_best_metric

        # Record iteration and let StagnationManager handle basic bookkeeping. The
        # iterations-since-improvement counter is correctly measured against the best.
        improved = self.stagnation_manager.record_iteration(
            current_metric=primary_metric,
            global_best_metric=prev_best,
            improvement_threshold=self.min_delta,
        )

        # ── EWMA stagnation detection ──────────────────────────���────
        state = self.stagnation_manager.state
        alpha = state.ewma_alpha

        # Drift is an ITERATION-over-iteration signal, so the delta compares against the PREVIOUS
        # ITERATION's metric — NOT the historical best. Comparing to the best made every recovery
        # after a past peak (e.g. 0.2 -> 0.4 under an earlier best of 0.8) read as negative drift,
        # triggering drift-down restarts while the population was actually improving.
        prev_iter = state.prev_iter_metric
        delta = primary_metric - prev_iter
        state.prev_iter_metric = primary_metric

        state.ewma_improvement = alpha * delta + (1.0 - alpha) * state.ewma_improvement

        state.ewma_variance = (
            alpha * (delta - state.ewma_improvement) ** 2
            + (1.0 - alpha) * state.ewma_variance
        )

        ewma = state.ewma_improvement
        var = state.ewma_variance

        # Thresholds for classification (tuned for 0-1 advancement scale)
        _NEAR_ZERO = 0.01    # |ewma| below this is "approximately zero"
        _HIGH_VAR = 0.02     # variance above this indicates oscillation
        _NEG_DRIFT = -0.05   # ewma below this means population is degrading significantly
        _MILD_NEG = -0.01    # ewma below this = mild negative drift (not improving)

        if ewma < _NEG_DRIFT:
            # ── Drift down: population is actively getting worse ──
            # Jump straight to level 3 — aggressive intervention needed
            if state.current_stagnation_level < 3:
                self.stagnation_manager._set_stagnation_level(3)
                logger.debug(
                    f"EWMA drift-down detected (ewma={ewma:.4f}), stagnation→3"
                )
        elif ewma < _MILD_NEG:
            # ── Mild negative drift: not plateauing, not crashing ──
            # Gradually escalate like plateau — population is degrading slowly
            if not improved:
                new_level = min(3, state.current_stagnation_level + 1)
                if new_level > state.current_stagnation_level:
                    self.stagnation_manager._set_stagnation_level(new_level)
                    logger.debug(
                        f"EWMA mild-negative detected (ewma={ewma:.4f}), "
                        f"stagnation→{new_level}"
                    )
        elif abs(ewma) <= _NEAR_ZERO and var >= _HIGH_VAR:
            # ── Oscillation: no net progress but high variance ──
            # Skip level 1, go to level 2 immediately (need diversity)
            if state.current_stagnation_level < 2:
                self.stagnation_manager._set_stagnation_level(2)
                logger.debug(
                    f"EWMA oscillation detected (ewma={ewma:.4f}, var={var:.4f}), stagnation→2"
                )
        elif abs(ewma) <= _NEAR_ZERO and var < _HIGH_VAR:
            # ── Plateau: no progress, no oscillation ──
            # Gradually escalate: 0→1→2→3 across consecutive plateau readings
            if not improved:
                new_level = min(3, state.current_stagnation_level + 1)
                if new_level > state.current_stagnation_level:
                    self.stagnation_manager._set_stagnation_level(new_level)
                    logger.debug(
                        f"EWMA plateau detected (ewma={ewma:.4f}, var={var:.4f}), "
                        f"stagnation→{new_level}"
                    )
        else:
            # ── Improvement: ewma > _NEAR_ZERO (genuinely positive) ──
            # Decay stagnation level toward 0
            if state.current_stagnation_level > 0:
                new_level = max(0, state.current_stagnation_level - 1)
                self.stagnation_manager._set_stagnation_level(new_level)
                logger.debug(
                    f"EWMA improvement detected (ewma={ewma:.4f}), "
                    f"stagnation→{new_level}"
                )

