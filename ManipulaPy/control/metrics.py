#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Controller plotting, response metrics, and tuning concerns."""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple, Union

from numpy.typing import NDArray

from . import manipulator_controller as _runtime

BackendArray = Any


def _cycle_trend(signal, dt):
    """Classify three complete cycles of signed error by peak-to-peak swing."""
    np = _runtime.np
    slope = np.diff(signal)
    # A turning point is a sign change between nonzero slopes, so a plateau
    # inside a monotone rise is not one and a flat-topped peak counts once.
    # It sits where the flat segment starts, the same sample as before.
    moving = np.flatnonzero(slope)
    sign = np.sign(slope[moving])
    turning = moving[:-1][sign[1:] != sign[:-1]] + 1
    if turning.size < 7:
        return None
    idx = turning[-7:]
    swings = np.abs(np.diff(signal[idx]))
    if swings.min() <= 1e-6 * max(np.max(np.abs(signal)), 1e-12):
        return None
    periods = idx[2:] - idx[:-2]
    samples = periods.mean()
    if samples < 6 or np.ptp(periods) > max(1, 0.05 * samples):
        return None
    if len(signal) - 1 - idx[-1] > samples * 0.65:
        return None
    if swings.min() >= 0.95 * swings.max():
        # Compare swings of the same phase two periods apart. A log ratio
        # measures fractional drift independently of the step amplitude.
        period = float(samples * dt)
        drift = np.mean(np.abs(np.log(swings[-2:] / swings[:2]))) / (2 * period)
        return "sustained", period, drift
    if np.all(swings[2:] < swings[:-2]):
        return "decaying", float(samples * dt), None
    if np.all(swings[2:] > swings[:-2]):
        return "growing", float(samples * dt), None
    return None


def _bracketed_trial(trends):
    """Find a single sustained region between decay and growth on one joint."""
    kinds = [trend[0] if trend else None for trend in trends]
    candidates = [i for i, kind in enumerate(kinds) if kind == "sustained"]
    if not candidates:
        return None
    first, last = candidates[0], candidates[-1]
    if (
        first == 0
        or last + 1 == len(kinds)
        or kinds[first - 1] != "decaying"
        or kinds[last + 1] != "growing"
        or last - first + 1 != len(candidates)
        or "growing" in kinds[:first]
        or "decaying" in kinds[last + 1 :]
    ):
        return None
    ranked = sorted(candidates, key=lambda i: trends[i][2])
    if len(ranked) > 1 and _runtime.np.isclose(
        trends[ranked[0]][2], trends[ranked[1]][2], atol=1e-12
    ):
        return None
    best = ranked[0]
    return best, trends[best][1]


class _MetricsConcern:
    """Controller plotting, response metrics, and tuning descriptors."""

    def plot_steady_state_response(
        self,
        time: Union[NDArray[_runtime.np.float64], List[float]],
        response: Union[NDArray[_runtime.np.float64], List[float]],
        set_point: float,
        title: str = "Steady State Response",
    ) -> None:
        """
        Plot the steady-state response of the controller.

        Parameters:
            time (_runtime.np.ndarray): Array of time steps.
            response (_runtime.np.ndarray): Array of response values.
            set_point (float): Desired set point value.
            title (str, optional): Title of the plot.

        Returns:
            None
        """
        time = _runtime._to_host_array(time)
        response = _runtime._to_host_array(response)

        with _runtime.use_backend("numpy"):
            _runtime.plt.figure(figsize=(10, 5))
            _runtime.plt.plot(time, response, label="Response")
            _runtime.plt.axhline(
                y=set_point, color="r", linestyle="--", label="Set Point"
            )

            # Calculate key metrics
            rise_time = self.calculate_rise_time(time, response, set_point)
            percent_overshoot = self.calculate_percent_overshoot(response, set_point)
            settling_time = self.calculate_settling_time(time, response, set_point)
            steady_state_error = self.calculate_steady_state_error(response, set_point)

            # Annotate metrics on the plot
            _runtime.plt.axvline(
                x=rise_time,
                color="g",
                linestyle="--",
                label=f"Rise Time: {rise_time:.2f}s",
            )
            # The overshoot is a percentage of the step, set_point - response[0].
            _runtime.plt.axhline(
                y=set_point + (set_point - response[0]) * percent_overshoot / 100,
                color="b",
                linestyle="--",
                label=f"Overshoot: {percent_overshoot:.2f}%",
            )
            _runtime.plt.axvline(
                x=settling_time,
                color="m",
                linestyle="--",
                label=f"Settling Time: {settling_time:.2f}s",
            )
            _runtime.plt.axhline(
                y=set_point + steady_state_error,
                color="c",
                linestyle="--",
                label=f"Steady State Error: {steady_state_error:.2f}",
            )

            _runtime.plt.xlabel("Time (s)")
            _runtime.plt.ylabel("Response")
            _runtime.plt.title(title)
            _runtime.plt.legend()
            _runtime.plt.grid(True)
            _runtime.plt.show()

    def calculate_rise_time(
        self,
        time: Union[NDArray[_runtime.np.float64], List[float]],
        response: Union[NDArray[_runtime.np.float64], List[float]],
        set_point: float,
    ) -> float:
        """
        Calculate the rise time.

        Parameters:
            time (_runtime.np.ndarray): Array of time steps.
            response (_runtime.np.ndarray): Array of response values.
            set_point (float): Desired set point value.

        Returns:
            float: Rise time.
        """
        backend = _runtime.get_backend()
        time = backend.asarray(time)
        response = backend.asarray(response)

        step = set_point - response[0]
        if float(_runtime._to_host_array(step)) == 0:
            return 0.0
        progress = (response - response[0]) / step
        start_mask = progress >= 0.1
        end_mask = progress >= 0.9
        if not bool(_runtime._to_host_array(backend.any(start_mask))) or not bool(
            _runtime._to_host_array(backend.any(end_mask))
        ):
            return float("inf")
        start_idx = int(_runtime._to_host_array(backend.argmax(start_mask)))
        end_idx = int(_runtime._to_host_array(backend.argmax(end_mask)))
        return float(_runtime._to_host_array(time[end_idx] - time[start_idx]))

    def calculate_percent_overshoot(
        self,
        response: Union[NDArray[_runtime.np.float64], List[float]],
        set_point: float,
    ) -> float:
        """
        Calculate the percent overshoot.

        Parameters:
            response (_runtime.np.ndarray): Array of response values.
            set_point (float): Desired set point value.

        Returns:
            float: Percent overshoot.
        """
        backend = _runtime.get_backend()
        response = backend.asarray(response)
        step = set_point - response[0]
        if float(_runtime._to_host_array(step)) == 0:
            return 0.0
        peak = backend.amax((response - set_point) / step)
        return max(0.0, float(_runtime._to_host_array(peak)) * 100)

    def calculate_settling_time(
        self,
        time: Union[NDArray[_runtime.np.float64], List[float]],
        response: Union[NDArray[_runtime.np.float64], List[float]],
        set_point: float,
        tolerance: float = 0.02,
    ) -> float:
        """
        Calculate the settling time.

        Returns the first time at which the response enters the tolerance band
        and never leaves it again.  Returns ``float('inf')`` when the response
        never enters the band, or enters but does not remain settled through
        the end of the recorded data.

        Parameters:
            time (_runtime.np.ndarray): Array of time steps.
            response (_runtime.np.ndarray): Array of response values.
            set_point (float): Desired set point value.
            tolerance (float): Fraction of the initial step magnitude (default
                2%). If the response starts at the target, use its peak excursion.

        Returns:
            float: Settling time, or inf if the response never settles.
        """
        backend = _runtime.get_backend()
        time = backend.asarray(time)
        response = backend.asarray(response)

        if len(response) == 0:
            return float("inf")
        error = backend.abs(response - set_point)
        scale = backend.where(error[0] == 0, backend.amax(error), error[0])
        in_band = error <= scale * tolerance
        excursions = _runtime.np.flatnonzero(~_runtime._to_host_array(in_band))
        first_settled_idx = int(excursions[-1]) + 1 if excursions.size else 0
        if first_settled_idx == len(response):
            return float("inf")
        return float(_runtime._to_host_array(time[first_settled_idx]))

    def calculate_steady_state_error(
        self,
        response: Union[NDArray[_runtime.np.float64], List[float]],
        set_point: float,
    ) -> float:
        """
        Calculate the steady-state error.

        Parameters:
            response (_runtime.np.ndarray): Array of response values.
            set_point (float): Desired set point value.

        Returns:
            float: Steady-state error.
        """
        response = _runtime.get_backend().asarray(response)
        return float(_runtime._to_host_array(response[-1] - set_point))

    # ------------------------------------------------------------------------
    def ziegler_nichols_tuning(
        self,
        Ku: Union[float, NDArray[_runtime.np.float64], List[float]],
        Tu: Union[float, NDArray[_runtime.np.float64], List[float]],
        kind: str = "PID",
    ) -> Tuple[
        Union[float, NDArray[_runtime.np.float64]],
        Union[float, NDArray[_runtime.np.float64]],
        Union[float, NDArray[_runtime.np.float64]],
    ]:
        """
        Compute Ziegler-Nichols controller gains.

        Args:
            Ku: Ultimate gain as a scalar or vector.
            Tu: Ultimate period as a scalar or vector.
            kind: Controller type: ``"P"``, ``"PI"``, or ``"PID"``.

        Returns:
            Tuple of ``(Kp, Ki, Kd)`` gains.
        """
        Ku = _runtime._to_host_array(Ku).astype(float)
        kind = kind.upper()

        if kind == "P":
            Kp, Ki, Kd = 0.50 * Ku, 0.0 * Ku, 0.0 * Ku
        else:
            Tu = _runtime._to_host_array(Tu).astype(float)
            if not _runtime.np.all(_runtime.np.isfinite(Tu)) or _runtime.np.any(
                Tu <= 0
            ):
                raise ValueError(
                    f"Tu (ultimate period) must be positive and finite, got Tu={Tu!r}."
                )

            if kind == "PI":
                Kp, Ki, Kd = 0.45 * Ku, 0.54 * Ku / Tu, 0.0 * Ku
            elif kind == "PID":
                Kp = 0.60 * Ku
                Ki = 2.0 * Kp / Tu
                Kd = 0.125 * Kp * Tu
            else:
                raise ValueError("kind must be 'P', 'PI' or 'PID'")

        # Return scalars as plain floats so assertEqual passes exactly
        if Ku.size == 1:
            return float(Kp), float(Ki), float(Kd)
        return Kp, Ki, Kd

    # ------------------------------------------------------------------------
    def tune_controller(
        self,
        Ku: Union[float, NDArray[_runtime.np.float64], List[float]],
        Tu: Union[float, NDArray[_runtime.np.float64], List[float]],
        kind: str = "PID",
    ) -> Tuple[
        Union[float, NDArray[_runtime.np.float64]],
        Union[float, NDArray[_runtime.np.float64]],
        Union[float, NDArray[_runtime.np.float64]],
    ]:
        """
        Convenience wrapper that logs and returns NumPy arrays (length = DOF).
        """
        Kp, Ki, Kd = self.ziegler_nichols_tuning(Ku, Tu, kind)
        _runtime.logger.info(
            f"Tuned Z-N ({kind}) gains\n  Kp={Kp}\n  Ki={Ki}\n  Kd={Kd}"
        )
        return Kp, Ki, Kd

    # ------------------------------------------------------------------------
    def find_ultimate_gain_and_period(
        self,
        thetalist: Union[NDArray[_runtime.np.float64], List[float]],
        desired_joint_angles: Union[NDArray[_runtime.np.float64], List[float]],
        dt: float,
        max_steps: Optional[int] = None,
        *,
        gain_trials: Optional[Mapping[float, BackendArray]] = None,
    ) -> Tuple[float, float, List[float], List[NDArray[_runtime.np.float64]]]:
        """Estimate a bracketed ultimate gain from recorded P-only step tests.

        An ideal rigid joint can oscillate at every positive gain. Its
        oscillation period alone cannot identify a stability boundary.

        Parameters:
            thetalist: Initial joint angles shared by the trials.
            desired_joint_angles: Common step target.
            dt: Sample period in seconds.
            max_steps: Use all samples by default. A positive integer limits
                analysis and returned errors to the first max_steps samples.
            gain_trials: Mapping from positive proportional gain to sampled
                positions shaped (samples, joints). Use the same plant and
                starting conditions for every trial.

        Returns:
            Gain, period, sorted tested gains and per-trial error norms.
            Among consecutive sustained trials, the measured gain with
            the least fractional amplitude drift per second wins.

        Raises:
            RuntimeError: No unambiguous transition from decaying to sustained
                to growing oscillation on the same excited joint.
        """
        np = _runtime.np
        initial = np.asarray(_runtime._to_host_array(thetalist), dtype=float)
        goal = np.asarray(_runtime._to_host_array(desired_joint_angles), dtype=float)
        if initial.ndim != 1 or initial.shape != goal.shape or not initial.size:
            raise ValueError("Expected matching, nonempty joint vectors")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if max_steps is not None and (
            isinstance(max_steps, bool)
            or not isinstance(max_steps, (int, np.integer))
            or max_steps < 1
        ):
            raise ValueError("max_steps must be a positive integer or None")
        if not gain_trials:
            raise RuntimeError(
                "A rigid joint has no unique ultimate gain from sustained "
                "oscillation alone. Supply measured gain_trials."
            )
        gains, errors, trends = [], [], []
        for gain, positions in sorted(gain_trials.items()):
            q = np.asarray(_runtime._to_host_array(positions), dtype=float)
            if not np.isfinite(gain) or gain <= 0:
                raise ValueError("Trial gains must be positive and finite")
            if q.ndim != 2 or q.shape[1:] != goal.shape or not len(q):
                raise ValueError(
                    "Expected finite trial positions shaped (samples, joints)"
                )
            # Samples past max_steps are never analysed, so only the used
            # slice has to be finite.
            q = q[:max_steps]
            if not np.isfinite(q).all():
                raise ValueError(
                    "Expected finite trial positions shaped (samples, joints)"
                )
            error = goal - q
            gains.append(float(gain))
            errors.append(np.linalg.norm(error, axis=1))
            trends.append([_cycle_trend(signal, dt) for signal in error.T])

        # Preserve the lowest measured stability boundary across excited joints.
        best = None
        for joint in np.flatnonzero(initial != goal):
            trial = _bracketed_trial([row[joint] for row in trends])
            if trial is not None and (best is None or trial[0] < best[0]):
                best = trial
        if best is None:
            raise RuntimeError(
                "No unambiguous sustained oscillation bracketed by decay and growth"
            )
        index, period = best
        return gains[index], period, gains, errors
