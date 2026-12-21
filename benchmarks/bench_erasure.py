"""Benchmark tables for erasure-lab (exact Fractions unless labelled
float/MC).  Run: python3 benchmarks/bench_erasure.py"""

import sys
from fractions import Fraction as F
from itertools import product as iproduct
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from erasure_lab.core import (
    ENCODER, EZ_QUIET, EZ_SALIENT, Pop, bayes_accuracy, class_moments,
    delta_hat_distribution, dict_pop, distortion, eraser_leace_oracle_sigma,
    eraser_mean_diff, expected_dictionary_edit, expected_leace_sample_sigma,
    expected_over_fit, expected_over_fit_multi, gaussian_residual_approx,
    held_out_probe_leakage, hybrid_projector, identity, in_sample_leakage,
    inlp_projector, insample_pop, label_free_ranking, leakage, main_pop,
    mc_gaussian_leakage, ood_accuracy, per_token_trimming, plugin_leakage,
    probe_accuracy, projector_leace, projector_mean_diff, projector_span,
    radius_pop, rank_atoms, selection_probabilities, separation2,
    span_projector_for, spearman, task_accuracy, total_covariance,
    trimmed_pop, variance_removed_fraction, vec, xor_pop,
)


def fmt(x):
    return f"{float(x):.4f}"


def table(title):
    print(f"\n== {title} ==")


def main():
    pop, ipop, dpop = main_pop(), insample_pop(), dict_pop()
    _, _, delta, sigma = class_moments(pop)
    _, _, ddelta, dsigma = class_moments(dpop)
    ranking, _ = rank_atoms(ddelta, EZ_SALIENT)

    table("1. In-sample illusion: leakage by half size m (per class)")
    print("m  mean-diff  LEACE  INLP-1  INLP-2  fixed-span(x)")
    for m in (1, 2, 3):
        row = [in_sample_leakage(ipop, m, e)
               for e in ("mean_diff", "leace_oracle", "inlp1", "inlp2")]
        fixed = in_sample_leakage(ipop, m, fixed_P=projector_span([vec(1, 0)]))
        print(m, *[fmt(x) for x in row], fmt(fixed))

    table("2. Held-out curve over fitting size n (per class), main pop")
    print("n  leakage  task  OOD-bal(rho=1)  OOD-swap  plug-in(float)")
    for n in (1, 2, 4, 8, 16):
        vals = expected_over_fit_multi(
            pop, n,
            lambda P: (leakage(pop, P), task_accuracy(pop, P),
                       ood_accuracy(pop, P, F(1))[0],
                       ood_accuracy(pop, P, F(1))[1],
                       plugin_leakage(pop, P)),
            eraser_mean_diff)
        print(n, *[fmt(v) for v in vals])

    table("3. Plug-in Eq.(3) vs exact vs finite probe (fit n=2/class)")
    exact = expected_over_fit(pop, 2, lambda P: leakage(pop, P),
                              eraser_mean_diff)
    plug = expected_over_fit(pop, 2, lambda P: plugin_leakage(pop, P),
                             eraser_mean_diff)
    print("population LDA probe (exact)", fmt(exact))
    print("plug-in prediction (float)  ", fmt(plug))
    for m in (1, 2, 4):
        print(f"finite probe m={m}/class (exact)",
              fmt(held_out_probe_leakage(pop, 2, m)))

    table("4. Dimension scaling, exact atom populations (A=e1, eps=+-1/2)")
    def dim_pop(d):
        atoms = []
        for s in (-1, 1):
            for bits in iproduct([0, 1], repeat=d):
                eps = tuple(F(1, 2) if b else F(-1, 2) for b in bits)
                x = tuple((F(s) if i == 0 else F(0)) + eps[i]
                          for i in range(d))
                atoms.append((x, s, 1, F(1, 2 ** (d + 1))))
        return Pop(atoms)
    for d in (2, 3, 4):
        pp = dim_pop(d)
        vals = [expected_over_fit(pp, n, lambda P: leakage(pp, P),
                                  eraser_mean_diff) for n in (1, 2, 4)]
        print(f"d={d} leakage n/class=1,2,4:", *[fmt(v) for v in vals])

    table("5. LEACE vs mean-difference: same leakage, less distortion")
    for n in (1, 2, 4, 8):
        lm, dm = expected_over_fit_multi(
            pop, n, lambda P: (leakage(pop, P), distortion(pop, P)),
            eraser_mean_diff)
        ll, dl = expected_over_fit_multi(
            pop, n, lambda P: (leakage(pop, P), distortion(pop, P)),
            eraser_leace_oracle_sigma(pop))
        print(f"n={n} leak mean={fmt(lm)} leace={fmt(ll)} "
              f"dist mean={fmt(dm)} leace={fmt(dl)}")

    table("6. LEACE sample covariance + shrinkage (n=2/class)")
    for shrink in (F(0), F(1, 100), F(1, 10), F(1, 2), F(1)):
        lk = expected_leace_sample_sigma(pop, 2, lambda P: leakage(pop, P),
                                         shrink)
        di = expected_leace_sample_sigma(pop, 2, lambda P: distortion(pop, P),
                                         shrink)
        print(f"shrink={float(shrink):.2f} leakage={fmt(lk)} distortion={fmt(di)}")

    table("7. INLP rounds on dictionary population (oracle fit)")
    for r in range(4):
        P, _ = inlp_projector(ddelta, dsigma, r)
        print(f"rounds={r} leakage={fmt(leakage(dpop, P))} "
              f"task={fmt(task_accuracy(dpop, P))} "
              f"distortion={fmt(distortion(dpop, P))}")

    table("8. Trimming: flat in n + per-token identity Eq.(1)")
    for n in (1, 2):
        lk, ta = expected_dictionary_edit(dpop, n, 2, EZ_SALIENT, "trim")
        print(f"trim ranked n={n}/class leakage={fmt(lk)} task={fmt(ta)}")
    tp = trimmed_pop(dpop, (0, 1))
    print("trim oracle (0,1) leakage", fmt(probe_accuracy(tp, "s")),
          "task", fmt(probe_accuracy(tp, "y")))
    tokens = [vec(2, 0), vec(-1, 1), vec(1, -1)]
    per_token, pooled, from_zbar = per_token_trimming(
        tokens, vec(1, 0), vec(1, 1))
    print("per-token == from zbar:", per_token == from_zbar,
          " pooled differs:", pooled != per_token)

    table("9. Dictionary edits vs LEACE at small n (k=2, per class)")
    for n in (1, 2):
        for edit in ("trim", "span", "hybrid", "encoder_span"):
            lk, ta = expected_dictionary_edit(dpop, n, 2, EZ_SALIENT, edit)
            print(f"n={n} {edit:12s} leakage={fmt(lk)} task={fmt(ta)}")
        lk = expected_over_fit_multi(
            dpop, n, lambda P: (leakage(dpop, P), task_accuracy(dpop, P)),
            eraser_leace_oracle_sigma(dpop), groups=((0, 1), (2, 3)))
        print(f"n={n} {'LEACE':12s} leakage={fmt(lk[0])} task={fmt(lk[1])}")
        sel = selection_probabilities(dpop, n, 2, EZ_SALIENT)
        print(f"   P(select attribute atoms (0,1)) = "
              f"{fmt(sel.get((0, 1), F(0)))}")

    table("10. Label-free ranking: salience decides")
    for ez, name in ((EZ_SALIENT, "salient"), (EZ_QUIET, "quiet")):
        r, _ = label_free_ranking(dpop, ez)
        P = span_projector_for(tuple(sorted(r[:2])))
        print(f"{name}: ranking={r} span leakage={fmt(leakage(dpop, P))} "
              f"task={fmt(task_accuracy(dpop, P))}")
        lk, ta = expected_dictionary_edit(dpop, 2, 2, ez, "span")
        print(f"   labelled span n=2/class leakage={fmt(lk)} task={fmt(ta)}")

    table("11. Equal retention cost frontier (oracle edits, dict pop)")
    edits = [(f"span k={k}",
              span_projector_for(tuple(sorted(ranking[:k]))))
             for k in range(5)]
    edits += [(f"INLP r={r}", inlp_projector(ddelta, dsigma, r)[0])
              for r in range(3)]
    edits.append(("LEACE oracle",
                  projector_leace(ddelta, total_covariance(dpop))))
    edits.append(("hybrid oracle", hybrid_projector(dpop, ddelta, (0, 1))))
    edits.append(("encoder span", span_projector_for((0, 1), ENCODER)))
    for name, P in edits:
        print(f"{name:14s} leakage={fmt(leakage(dpop, P))} "
              f"task={fmt(task_accuracy(dpop, P))} "
              f"var_removed={fmt(variance_removed_fraction(dpop, P))}")

    table("12. Debiasing vs erasure by training correlation rho")
    oracle = projector_leace(delta, total_covariance(pop))
    for rho in (F(1, 2), F(24, 25), F(49, 50), F(1)):
        un = ood_accuracy(pop, identity(2), rho)
        ed = ood_accuracy(pop, oracle, rho)
        print(f"rho={float(rho):.2f} unedited bal/swap={fmt(un[0])}/{fmt(un[1])}"
              f"  oracle-erased={fmt(ed[0])}/{fmt(ed[1])}")

    table("13. Nonlinear probe: linear guardedness is not removal")
    for name, pp in (("xor", xor_pop()), ("radius", radius_pop())):
        _, _, dlt, _ = class_moments(pp)
        P = projector_leace(dlt, total_covariance(pp))
        print(f"{name}: unedited LDA={fmt(probe_accuracy(pp))} "
              f"Bayes={fmt(bayes_accuracy(pp))}; after oracle LEACE "
              f"LDA={fmt(leakage(pp, P))} Bayes={fmt(bayes_accuracy(pp.edited(P)))}")

    table("14. Residual Mahalanobis separation fraction vs leakage")
    sep0 = float(separation2(dpop, identity(4)))
    xs, ys = [], []
    for name, P in edits:
        frac = float(separation2(dpop, P)) / sep0
        xs.append(frac)
        ys.append(float(leakage(dpop, P)))
        print(f"{name:14s} sep_frac={frac:.4f} leakage={ys[-1]:.4f}")
    print("Spearman =", round(spearman(xs, ys), 4))

    table("15. Gaussian MC (float): dimension/sample-size scaling")
    print("delta_norm=4.34 (unedited leakage ~0.985)")
    for d in (10, 50, 128, 512):
        row = []
        for n in (50, 250, 1000, 1508, 20000):
            lk, res = mc_gaussian_leakage(d, 4.34, n, reps=2000, seed=1)
            row.append(f"n={n}:{lk:.3f}")
        print(f"d={d:4d}", " ".join(row))
    for d, n in ((50, 1000), (512, 1508)):
        lk, res = mc_gaussian_leakage(d, 4.34, n, reps=4000, seed=5)
        approx = gaussian_residual_approx(d, 4.34, n) ** 0.5
        print(f"d={d} n={n} residual MC={res:.3f} angle-approx={approx:.3f}")


if __name__ == "__main__":
    main()
