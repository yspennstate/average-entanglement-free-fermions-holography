# Average entanglement of free fermions and the holographic entropy inequalities

Yitzchak Shmalo

## Abstract

The holographic entropy cone is the set of entropy vectors obeying every inequality of holographic entanglement, and it is known only up to five regions. We show that in two settings free fermions, which are far from holographic, obey all of these inequalities on average. For a uniformly random fermionic Gaussian state this holds at every system size and for every division of the system into parties: the average entropy is a mixture of random perfect tensors. For eigenstates of a translation-invariant hopping Hamiltonian it holds when the regions together fill a small enough fraction of the V sites: below an absolute constant for up to five parties of comparable sizes, and below a constant divided by N+ln V for any number N of parties. The proofs give the graphs whose minimal cuts are the entropies, and rest on a criterion for any state: it lies in the cone if the tripartite informations pay for the higher ones of the wrong sign. A single eigenstate, in contrast, can violate monogamy of mutual information on three sites, and large interlaced regions violate it on average.

Paper: [average-entanglement-free-fermions-holography.pdf](average-entanglement-free-fermions-holography.pdf)

DOI: [10.5281/zenodo.25768881](https://doi.org/10.5281/zenodo.25768881)

## Programs

Python 3 with numpy, scipy and matplotlib. Run from the `code/` folder, for example `python arb_sizes.py`. Some searches take hours.

- `code/arb_sizes.py`: -I3 for very unbalanced regions against (12abc + q)/12V^2 on a ring of V sites.
- `code/coeff_ineq.py`: Check (|K|-3)|d_K| <= sum_{i in K} |d_{K-i}| on the listed six-region facets, all seven purifiers.
- `code/coset_mmi.py`: MMI for regions made of cosets of a subgroup H in G, quotient Q = G/H.
- `code/cov24_check.py`: Cov(tr M^2, tr M^4) for a region A of Z_n1 x ... : closed formula against the average over all states.
- `code/energy_check.py`: Check of the three-term expansion on finite abelian groups, by exact enumeration of all 2^V eigenstates, and of the sign of -I3.
- `code/facet_margin.py`
- `code/families.py`: The triple property for the cyclic and toric families of holographic entropy inequalities.
- `code/fig_gauss.py`: Figure for the random Gaussian theorem.
- `code/figures2.py`: The figures of the second paper, and the numerical checks behind them.
- `code/gauss_check.py`: Two identities used in the random Gaussian theorem: the last step S(m)-S(m-1) at m = floor(V/2), and H''(u) = int_0^inf s^2 q e^{-us} / (2 (1-q)^2 (1+q)) ds, q = e^{-s/2}, H(u) = (u-1/2) psi(2u) + psi(u)/4.
- `code/gaussian_average_check.py`: The exact average entanglement of random Gaussian states (Bianchi, Hackl, Kieburg 2021), used for comparison: sampled states against the formula, and the formula against its large-V form.
- `code/gaussian_coeffs.py`: Coefficients of s(v) = sum_n b_n x_n(v), x_n(v) = (v)_n (V-v)_n / (V)_{2n}, and c_n = b_n / Catalan(n-1).
- `code/gaussian_equal.py`: The case the theorem leaves out: M = n+1 equal parties (the rest of the system included), so that none holds half. Average entropy of k parties is S(kV/M) (and S(V-v) = S(v)). Is this symmetric vector a non-negative combination of the symmetrised stars of Fadel and Hernandez-Cuenca (n unit legs and one of weight w = n, n-2, ...)? Those stars are graphs, so a yes is a proof for these M and V. Exact arithmetic.
- `code/gaussian_haar.py`: Haar-random fermionic Gaussian states: average entropy of v of V sites (Bianchi, Hackl, Kieburg 2021),
- `code/gaussian_mixture.py`: Is s(v) a non-negative mixture of random perfect tensors, at finite V and for every v?
- `code/gaussian_proof_check.py`: Every link in the proof that the fermionic Gaussian Page curve is a mixture of random perfect tensors.
- `code/gaussian_uneven.py`: Unequal parties covering the whole system, none holding more than half: the average entropy of a set of parties of total size v is S(min(v, V-v)). Evaluate every listed facet of the five-region cone (complete) on many random splits, and every listed six-region facet on a few, under all relabellings.
- `code/hei_cubic.py`: Cubic-order test of the five-region holographic inequalities.
- `code/renyi_limit.py`: V^2 (-I3) of the second Renyi entropy for the sites 0, 1, 3 of a ring of V.
- `code/rp2.py`: The projective plane inequalities, eq. (2.4) of arXiv 2401.13029, for m regions A and m regions B.
- `code/single_state.py`: One eigenstate, not the average: three single sites 0,1,3 on Z_V. Fraction of eigenstates with -I3 < 0, mean V^2(-I3), and the same for the limit law Z = (|g_ab g_ac|^2 + |g_ba g_bc|^2 + |g_ca g_cb|^2)/3 + 2 d Re(g_ab g_bc g_ca), g independent standard complex Gaussians, d a standard real one.
- `code/six_exact.py`: Exact average entropies of six single sites, evaluated on every image of the listed six-region facets.
- `code/six_sites.py`: The triple property for the listed five- and six-region facets.
- `code/slope_limit.py`: How fast does the dependence of the average entropy on additive energy approach -E(A)/12V^2?
- `code/star3.py`: Coefficients, in the perfect-tensor basis, of the star with 2k legs, one of weight 3 and the rest 1.
- `code/threshold_check.py`: When are the averages of number-conserving Gaussian fermions holographic?
- `code/toric_formula.py`: Check the closed form of d_T for the toric inequalities with purifier B_n.
- `code/triple_property.py`: Two facts used for regions of arbitrary sizes.
- `code/two_stars.py`: Weights of the two-star graph from the informations J_T (sets as bit masks), exact in Fractions.
- `code/walk_sum.py`: Exact average entropies of N single sites on Z_V, over all 2^V eigenstates.
- `code/walk_sum_graph.py`: Does the two-star construction itself give non-negative weights for exact average entropies?

Programs that need an input file or a number take it on the command line; the docstring of each says which.

The programs coeff_ineq.py, gaussian_uneven.py, six_exact.py and six_sites.py read the lists of five- and six-region holographic inequalities from files named on the command line. These lists are not mine and are not copied here; the paper cites their source.
