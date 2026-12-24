"""All algorithm settings are immutable. Durations are in seconds."""
from dataclasses import dataclass, replace
from math import isfinite

MOTHERS = ("haar", "db2", "db3", "db4", "db5", "db6", "db8", "sym4", "sym5",
           "sym6", "sym8", "coif1", "coif2", "coif3", "coif5", "bior2.2",
           "bior3.3", "bior3.5", "bior4.4", "bior6.8", "rbio4.4", "dmey")


@dataclass(frozen=True)
class CESSConfig:
    fs: float = 200.0
    lowpass_hz: float = 12.0
    robust_baseline: bool = True
    short_window_s: float = 3.0
    clip_sigma: float = 2.8
    energy_window_s: float = 0.08
    surrogate_calibration: bool = True
    surrogate_count: int = 16
    surrogate_clip_sigma: float = 3.0
    surrogate_quantile: float = 0.95
    surrogate_seed: int = 0
    min_peak_distance_s: float = 0.45
    boundary_kappa: float = 2.0
    boundary_fraction: float = 0.08
    quiet_s: float = 0.04
    boundary_pad_s: float = 0.0
    snap_crossings: bool = True
    max_left_s: float = 0.60
    max_right_s: float = 1.10
    min_duration_s: float = 0.18
    max_duration_s: float = 1.50
    transient_gate: bool = True
    fallback_flank_s: float = 0.5
    min_peak_z: float = 4.5
    min_envelope_z: float = 3.0
    second_pass: bool = True
    second_pass_min_seeds: int = 2
    second_pass_ncc: float = 0.80
    second_pass_amp_z: float = 3.0
    signed_rescue: bool = True
    wavelet_mode: str = "local_sym8"
    wavelet: str = "sym8"
    wavelet_target_hz: float = 12.0
    fixed_level: int | None = None
    max_level: int = 6
    minimum_similarity: float = 0.85
    cross_event: bool = True
    template_min_events: int = 3
    template_rank: int = 2
    template_half_s: float = 0.55
    width_scales: tuple = (0.85, 1.0, 1.18)
    shift_s: float = 0.05
    derivative_basis: bool = True
    include_self_reference: bool = True
    self_column_scale: float = 1.0
    wiener: bool = True
    kappa_wiener: float = 1.0
    confidence_ramp: bool = False
    full_confidence_ratio: float = 2.0
    nuisance_trend: bool = True
    fit_lowpass_hz: float | None = 12.0
    ridge: float = 1e-3
    pooled_ridge_multiplier: float = 40.0
    taper_alpha: float = 0.12
    correction_lowpass_hz: float | None = 12.0
    guard: bool = True
    # Revision options. Zero values reproduce the initial CESS-BLR (20261212) estimator.
    isolated_envelope_z: float = 0.0
    isolated_length_adjust: bool = False
    spectral_shrinkage: float = 0.0
    ridge_noise_scale: float = 0.0
    local_noise_scale: float = 0.0
    flank_prediction: float = 0.0

    def __post_init__(self):
        if (type(self.surrogate_count) is not int or self.surrogate_count < 1 or
                type(self.surrogate_seed) is not int or self.surrogate_clip_sigma <= 0 or
                not 0 <= self.surrogate_quantile <= 1):
            raise ValueError("Invalid surrogate calibration")
        if self.full_confidence_ratio <= 1:
            raise ValueError("full_confidence_ratio must exceed 1")
        for name, v in vars(self).items():
            if isinstance(v, (float, int)) and (not isfinite(v) or v < 0):
                raise ValueError(name)
        for f in (self.lowpass_hz, self.wavelet_target_hz,
                  self.fit_lowpass_hz, self.correction_lowpass_hz):
            if f is not None and not 0 < f < self.fs / 2:
                raise ValueError("Cutoff must lie below Nyquist")
        if self.wavelet_mode not in ("local_sym8", "adaptive_22"):
            raise ValueError("Unknown wavelet mode")
        if not 0 < self.min_duration_s <= self.max_duration_s:
            raise ValueError("Invalid duration")
        if max(self.minimum_similarity, self.taper_alpha, self.second_pass_ncc) > 1:
            raise ValueError("Expected a fraction in [0,1]")
        if self.template_rank < 1 or self.second_pass_min_seeds < 1 or self.template_min_events < 2:
            raise ValueError("Invalid event or component count")
        if not self.width_scales or any(not 0 < s < float("inf") for s in self.width_scales):
            raise ValueError("Invalid template width")
        if self.fixed_level is not None and not 1 <= self.fixed_level <= self.max_level:
            raise ValueError("Invalid level")

    def with_updates(self, **changes):
        return replace(self, **changes)
