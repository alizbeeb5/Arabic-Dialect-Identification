# Mean shrinkage and training noise, 1,000 labels

On five new training draws, the deterministic mean penalty raised Casablanca macro-F1 by 3.10 points (all five positive) while source macro-F1 moved from 0.725 to 0.719. With fixed unit noise or learned shared diagonal variance the paired penalty gains were 3.51 and 4.01 points. Fixed noise alone added 0.15 points. Shared noise plus penalty exceeded full VIB by 0.64 points across the same five seeds (range 0.035 to 1.095). All 60 macro-F1 and accuracy pairs agree with the archived confusion matrices.

The deterministic arm trains directly on the latent mean. Norms of the latent and readout bound the linear term in logits. Their product cannot measure actual centered logits, class margins or confidence. The shared-variance arm learns one training variance per coordinate across clips. It has no variance KL cost. Every arm uses the posterior mean at inference.

The reported clip-bootstrap intervals condition on fitted heads. The fixed-noise interaction was positive on two of five draws, the shared-noise interaction on four. The nested 4K follow-up retains the replication baseline and all mean/noise arms. Its primary interval resamples paired seeds and episodes within reference dialect. The new 1K interval is a sensitivity analysis. See [logit controls](../../experiments/specs/E11-logit-controls.md).
