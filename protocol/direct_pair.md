# Direct regression on an unordered pair

This additional sensitivity analysis was specified after the earlier selector results for the three buffered assays were available and before fitting or evaluating this pair regression. It addresses whether modeling the observed absolute error jointly helps select label copies.

Use all 2,279 AqSolDB A–F training pairs, retaining each unordered pair once. The target is the absolute difference of its two reported log10 molar solubilities. With the existing chirality-aware radius-two, 2,048-bit Morgan representation and endpoint Tanimoto kernel k, use the symmetric tensor-product kernel

    K({a,b},{c,d}) = [k(a,c) k(b,d) + k(a,d) k(b,c)] / 2.

This is the symmetrized tensor-product construction for learning on unordered pairs. We adapt the general kernel to solubility and train all coefficients on the designated development pairs. [Ben-Hur & Noble](https://noble-web.gs.washington.edu/papers/ben-hur_kernel.html) [On learning with kernels for unordered pairs](https://icml.cc/Conferences/2010/papers/520.pdf)

Fit ridge regression on the mean-centered pair target with a fixed diagonal penalty of one, adding the training mean back to the score. Lower scores rank first, including negative scores should extrapolation produce them. Use the original similarity and ID tie breaks. No hyperparameter selection, normalization, model averaging or panel-specific refitting. Freeze this single form before running it.

Score only endpoint identities and structures; exclude all training connectivity identities from each evaluation panel and verify invariance to swapping pair members. Check that each exact, structurally accepted test pair matches the earlier external comparison, including its observed error. On AstraZeneca, Biogen and Sanford–Burnham retain exactly half, rounded up, of the identical pairs. Report each selected count, >1 log-unit errors, and paired differences in risk versus similarity and historical substitution. Resample whole scaffolds together, recompute the retention budget in each of 2,000 shared resamples, and give 95% marginal descriptive percentile intervals conditional on fixed training.
