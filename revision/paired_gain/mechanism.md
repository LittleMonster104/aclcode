# Follow-up to gate.md: is the cross term useful?

Explanatory validation-only analysis after the gated selection (shared01). Do not change that selection or tune anything. The permutation preserves unweighted target frequencies, but confidence weights attach to images. As an additional control, retain both **weighted** marginal covariances of the same selected images and soft captions while removing the paired cross term. With r-weighted centered U,V and D=diag(r), M=U'DU + V'DV and C=U'DV, fit the same system I + .1 d/n G using:

- paired: G=M-C-C' (must reproduce the locked full results),
- independent: G=M, equivalent to drawing independently from both weighted marginals at the level of the expected second moment,
- trace matched: G=M tr(M-C-C')/tr(M), to equalize total input variation, not final feature displacement.

This isolates the coupling used in the fit, **not** all pseudo-label information: both controls keep confidence selection and the soft caption vectors. No additional scoring, hyperparameter or data choices. Compute metrics and paired intervals under fusion and B10 and compare vs no update on the same validation halves. Report whether the effect is direction/domain dependent. Results are exploratory, conditional on the fitted models, unadjusted. Do not use these controls to pick a replacement.
