"""erasure-lab: exact finite-population analogue of concept erasure as a
finite-sample problem (arXiv:2612.27328v1)."""

from .core import (  # noqa: F401
    DECODER, ENCODER, EZ_QUIET, EZ_SALIENT, Pop, bayes_accuracy,
    class_moments, delta_hat_distribution, dict_pop, distortion,
    eraser_leace_oracle_sigma, eraser_mean_diff, expected_dictionary_edit,
    expected_leace_sample_sigma, expected_over_fit, expected_over_fit_multi,
    gaussian_residual_approx, held_out_probe_leakage, hybrid_projector,
    identity, in_sample_leakage, inlp_projector, insample_pop,
    label_free_ranking, leakage, main_pop, mc_gaussian_leakage, ood_accuracy,
    optimal_linear_2d, per_token_trimming, plugin_leakage, probe_accuracy,
    projector_leace, projector_mean_diff, projector_span, radius_pop,
    rank_atoms, selection_probabilities, separation2, span_projector_for,
    spearman, task_accuracy, total_covariance, trimmed_pop,
    variance_removed_fraction, xor_pop,
)

__version__ = "0.1.0"
