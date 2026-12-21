import unittest
from fractions import Fraction as F

from erasure_lab.core import (
    DECODER, ENCODER, EZ_QUIET, EZ_SALIENT, bayes_accuracy, class_moments,
    delta_hat_distribution, dict_pop, distortion, eraser_leace_oracle_sigma,
    eraser_mean_diff, expected_dictionary_edit, expected_leace_sample_sigma,
    expected_over_fit, gaussian_residual_approx, held_out_probe_leakage,
    hybrid_projector, identity, in_sample_leakage, inlp_projector,
    insample_pop, label_free_ranking, leakage, main_pop, mat_mat, mat_vec,
    mc_gaussian_leakage, norm2, ood_accuracy, optimal_linear_2d,
    per_token_trimming, plugin_leakage, probe_accuracy, projector_leace,
    projector_mean_diff, projector_span, radius_pop, rank_atoms,
    selection_probabilities, separation2, span_projector_for, spearman,
    task_accuracy, total_covariance, transpose, trimmed_pop,
    variance_removed_fraction, vec, vadd, vscale, xor_pop,
)


class TestProjectors(unittest.TestCase):
    def setUp(self):
        self.pop = main_pop()
        _, _, self.delta, self.sigma = class_moments(self.pop)

    def test_mean_diff_kills_delta_idempotent_symmetric(self):
        P = projector_mean_diff(self.delta)
        self.assertEqual(mat_vec(P, self.delta), (F(0), F(0)))
        self.assertEqual(mat_mat(P, P), P)
        self.assertEqual(transpose(P), P)

    def test_leace_kills_delta_oblique(self):
        P = projector_leace(self.delta, total_covariance(self.pop))
        self.assertEqual(mat_vec(P, self.delta), (F(0), F(0)))
        self.assertEqual(mat_mat(P, P), P)
        self.assertNotEqual(transpose(P), P)

    def test_leace_distortion_below_mean_diff_same_delta_hat(self):
        for delta_hat, _ in delta_hat_distribution(self.pop, 2):
            if norm2(delta_hat) == 0:
                continue
            d_leace = distortion(
                self.pop,
                projector_leace(delta_hat, total_covariance(self.pop)))
            d_mean = distortion(self.pop, projector_mean_diff(delta_hat))
            self.assertLessEqual(d_leace, d_mean)

    def test_span_projector(self):
        P = span_projector_for((0, 1))
        for i in (0, 1):
            self.assertEqual(mat_vec(P, DECODER[i]), (F(0),) * 4)
        self.assertEqual(mat_mat(P, P), P)
        self.assertEqual(span_projector_for(()), identity(4))


class TestInSampleIllusion(unittest.TestCase):
    def test_identity_residual_halves_opposite(self):
        pop = insample_pop()
        delta_a, delta_b = vec(3, F(1, 2)), vec(1, F(-1, 2))
        delta_pool = vscale(F(1, 2), vadd(delta_a, delta_b))
        for P in (projector_mean_diff(delta_pool),
                  projector_leace(delta_pool, total_covariance(pop))):
            ra = mat_vec(P, delta_a)
            rb = mat_vec(P, delta_b)
            self.assertEqual(ra, tuple(-x for x in rb))
            self.assertNotEqual(ra, (F(0), F(0)))

    def test_below_chance_leakage(self):
        pop = insample_pop()
        for eraser in ("mean_diff", "leace_oracle"):
            self.assertLess(in_sample_leakage(pop, 2, eraser), F(1, 2))
        fixed = in_sample_leakage(pop, 2, fixed_P=projector_span([vec(1, 0)]))
        self.assertGreater(fixed, F(1, 2))

    def test_inlp_weaker_illusion_then_rank_exhausted(self):
        pop = insample_pop()
        mean = in_sample_leakage(pop, 2, "mean_diff")
        inlp1 = in_sample_leakage(pop, 2, "inlp1")
        inlp2 = in_sample_leakage(pop, 2, "inlp2")
        self.assertLess(mean, inlp1)
        self.assertLess(abs(inlp2 - F(1, 2)), F(1, 50))


class TestHeldOutCurve(unittest.TestCase):
    def setUp(self):
        self.pop = main_pop()

    def test_leakage_decreasing_in_n_above_chance(self):
        vals = [expected_over_fit(self.pop, n,
                                  lambda P: leakage(self.pop, P),
                                  eraser_mean_diff)
                for n in (1, 2, 4, 8)]
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))
        self.assertTrue(all(v > F(1, 2) for v in vals))

    def test_leace_mean_diff_leakage_task_identical_exact(self):
        # range(P^T) = delta_hat^perp for both erasers, so every LDA
        # probe score functional coincides; only distortion differs.
        for metric in (leakage, task_accuracy):
            a = expected_over_fit(self.pop, 2,
                                  lambda P: metric(self.pop, P),
                                  eraser_mean_diff)
            b = expected_over_fit(self.pop, 2,
                                  lambda P: metric(self.pop, P),
                                  eraser_leace_oracle_sigma(self.pop))
            self.assertEqual(a, b)

    def test_delta_hat_distribution_moments(self):
        dist = delta_hat_distribution(self.pop, 3)
        self.assertEqual(sum((p for _, p in dist), F(0)), F(1))
        _, _, delta, _ = class_moments(self.pop)
        mean = tuple(sum((p * d[i] for d, p in dist), F(0)) for i in range(2))
        self.assertEqual(mean, delta)

    def test_plugin_overestimates_exact(self):
        exact = expected_over_fit(self.pop, 2,
                                  lambda P: leakage(self.pop, P),
                                  eraser_mean_diff)
        plug = expected_over_fit(self.pop, 2,
                                 lambda P: plugin_leakage(self.pop, P),
                                 eraser_mean_diff)
        self.assertGreater(plug, float(exact))

    def test_finite_probe_below_population_probe(self):
        pop_probe = expected_over_fit(self.pop, 2,
                                      lambda P: leakage(self.pop, P),
                                      eraser_mean_diff)
        m1 = held_out_probe_leakage(self.pop, 2, 1)
        m2 = held_out_probe_leakage(self.pop, 2, 2)
        self.assertLess(m1, m2)
        self.assertLess(m2, pop_probe)

    def test_sample_sigma_and_shrinkage_leakage_invariant(self):
        base = expected_over_fit(self.pop, 2,
                                 lambda P: leakage(self.pop, P),
                                 eraser_mean_diff)
        for shrink in (F(0), F(1, 100), F(1, 2), F(1)):
            val = expected_leace_sample_sigma(
                self.pop, 2, lambda P: leakage(self.pop, P), shrink)
            self.assertEqual(val, base)
        dist_full_shrink = expected_leace_sample_sigma(
            self.pop, 2, lambda P: distortion(self.pop, P), F(1))
        dist_mean = expected_over_fit(self.pop, 2,
                                      lambda P: distortion(self.pop, P),
                                      eraser_mean_diff)
        self.assertEqual(dist_full_shrink, dist_mean)

    def test_debiasing_arrives_before_erasure(self):
        leak = expected_over_fit(self.pop, 4,
                                 lambda P: leakage(self.pop, P),
                                 eraser_mean_diff)
        ood = expected_over_fit(self.pop, 4,
                                lambda P: ood_accuracy(self.pop, P, F(1))[0],
                                eraser_mean_diff)
        unedited_ood = ood_accuracy(self.pop, identity(2), F(1))[0]
        # most of the OOD gain is in place while leakage is still > 0.55
        self.assertGreater(leak, F(11, 20))
        self.assertGreater((ood - unedited_ood) / (1 - unedited_ood),
                           F(7, 10))


class TestNonlinearProbe(unittest.TestCase):
    def test_xor_linear_chance_bayes_perfect_after_erasure(self):
        pop = xor_pop()
        _, _, delta, _ = class_moments(pop)
        P = projector_leace(delta, total_covariance(pop))
        self.assertEqual(leakage(pop, P), F(1, 2))
        self.assertEqual(bayes_accuracy(pop.edited(P)), F(1))

    def test_radius_delta_zero_eraser_is_identity(self):
        pop = radius_pop()
        _, _, delta, _ = class_moments(pop)
        self.assertEqual(delta, (F(0), F(0)))
        P = projector_leace(delta, total_covariance(pop))
        self.assertEqual(P, identity(2))
        self.assertEqual(probe_accuracy(pop), F(1, 2))
        self.assertEqual(bayes_accuracy(pop), F(1))


class TestDictionary(unittest.TestCase):
    def setUp(self):
        self.pop = dict_pop()
        _, _, self.delta, self.sigma = class_moments(self.pop)

    def test_oracle_ranking_top2_attribute_atoms(self):
        ranking, _ = rank_atoms(self.delta, EZ_SALIENT)
        self.assertEqual(tuple(sorted(ranking[:2])), (0, 1))

    def test_span_beats_encoder_and_random_controls(self):
        span = span_projector_for((0, 1))
        enc = span_projector_for((0, 1), ENCODER)
        self.assertLess(leakage(self.pop, span), leakage(self.pop, enc))
        self.assertGreater(task_accuracy(self.pop, span),
                           task_accuracy(self.pop, enc))

    def test_trimming_oracle_matches_span_here(self):
        tp = trimmed_pop(self.pop, (0, 1))
        span = span_projector_for((0, 1))
        self.assertEqual(probe_accuracy(tp, "s"), leakage(self.pop, span))
        self.assertEqual(probe_accuracy(tp, "y"),
                         task_accuracy(self.pop, span))

    def test_hybrid_best_leakage_at_small_n_but_task_cost(self):
        span_leak, span_task = expected_dictionary_edit(
            self.pop, 1, 2, EZ_SALIENT, "span")
        hyb_leak, hyb_task = expected_dictionary_edit(
            self.pop, 1, 2, EZ_SALIENT, "hybrid")
        self.assertLess(hyb_leak, span_leak)
        self.assertLess(hyb_task, span_task)

    def test_selection_probabilities_sum_and_stabilise(self):
        p1 = selection_probabilities(self.pop, 1, 2, EZ_SALIENT)
        p2 = selection_probabilities(self.pop, 2, 2, EZ_SALIENT)
        self.assertEqual(sum(p1.values(), F(0)), F(1))
        self.assertEqual(sum(p2.values(), F(0)), F(1))
        self.assertGreater(p2.get((0, 1), F(0)), p1.get((0, 1), F(0)))

    def test_label_free_salience(self):
        results = {}
        for ez, name in ((EZ_SALIENT, "salient"), (EZ_QUIET, "quiet")):
            ranking, _ = label_free_ranking(self.pop, ez)
            P = span_projector_for(tuple(sorted(ranking[:2])))
            results[name] = leakage(self.pop, P)
        self.assertLess(results["salient"], results["quiet"])
        self.assertEqual(results["quiet"], F(1))

    def test_per_token_identity_pooled_differs(self):
        tokens = [vec(2, 0), vec(-1, 1), vec(1, -1)]
        per_token, pooled, from_zbar = per_token_trimming(
            tokens, vec(1, 0), vec(1, 1))
        self.assertEqual(per_token, from_zbar)
        self.assertNotEqual(per_token, pooled)

    def test_inlp_rounds(self):
        leaks = []
        for r in range(3):
            P, _ = inlp_projector(self.delta, self.sigma, r)
            leaks.append(leakage(self.pop, P))
        self.assertTrue(leaks[0] > leaks[1] > leaks[2])
        self.assertEqual(leaks[2], F(1, 2))

    def test_variance_removed_grows_with_k(self):
        ranking, _ = rank_atoms(self.delta, EZ_SALIENT)
        vals = [variance_removed_fraction(
            self.pop, span_projector_for(tuple(sorted(ranking[:k]))))
            for k in range(5)]
        self.assertTrue(all(a <= b for a, b in zip(vals, vals[1:])))
        self.assertEqual(vals[4], F(1))

    def test_separation_fraction_tracks_leakage(self):
        ranking, _ = rank_atoms(self.delta, EZ_SALIENT)
        edits = [span_projector_for(tuple(sorted(ranking[:k])))
                 for k in range(5)]
        edits += [inlp_projector(self.delta, self.sigma, r)[0]
                  for r in range(3)]
        edits.append(span_projector_for((0, 1), ENCODER))
        sep0 = float(separation2(self.pop, identity(4)))
        xs = [float(separation2(self.pop, P)) / sep0 for P in edits]
        ys = [float(leakage(self.pop, P)) for P in edits]
        self.assertGreater(spearman(xs, ys), 0.9)
        span2 = span_projector_for((0, 1))
        self.assertEqual(separation2(self.pop, span2) /
                         separation2(self.pop, identity(4)), F(1, 8))


class TestGaussianMC(unittest.TestCase):
    def test_leakage_falls_with_n_rises_with_d(self):
        small_n, _ = mc_gaussian_leakage(50, 4.34, 50, reps=1000, seed=3)
        big_n, _ = mc_gaussian_leakage(50, 4.34, 20000, reps=1000, seed=3)
        low_d, _ = mc_gaussian_leakage(10, 4.34, 250, reps=1000, seed=3)
        high_d, _ = mc_gaussian_leakage(512, 4.34, 250, reps=1000, seed=3)
        self.assertGreater(small_n, big_n)
        self.assertGreater(high_d, low_d)

    def test_residual_approx_close(self):
        _, res = mc_gaussian_leakage(50, 4.34, 1000, reps=4000, seed=5)
        approx = gaussian_residual_approx(50, 4.34, 1000) ** 0.5
        self.assertLess(abs(res - approx) / approx, 0.15)

    def test_optimal_linear_at_least_lda(self):
        pop = main_pop()
        self.assertEqual(optimal_linear_2d(pop), F(1))
        _, _, delta, _ = class_moments(pop)
        P = projector_mean_diff(delta)
        self.assertGreaterEqual(optimal_linear_2d(pop.edited(P)),
                                leakage(pop, P))


if __name__ == "__main__":
    unittest.main()
