# Tissue fusion: ideas and overnight tests (2026-11-25)

Juan's ask: keep each tissue's signal separate, add a separate "mix" signal, and fuse them so a single tissue
wins when it is better than the mix. Goal: a model whose own weights show which tissue matters (check I passes)
and, if possible, a higher within-type C-index. Juan opted out of questions ("dont ask me shit"); calls below are
mine.

## Why the paper's weights cannot do this
- They start equal and move about 0.1 in 30 epochs at their learning rate (18-23% at the end). At 10x they
  separate (tumour 36%) with the same C-index (round 0: 0.625 vs 0.628).
- The five compartments are mixed by cross-compartment attention before the weights apply, so a weight on the
  "stroma" slot is not a weight on stroma.
- Each compartment can also be scaled through its own encoder, so the weight is one of several knobs.

## Ideas (ranked by what can be tested tonight)
1. **Tissue experts + mix expert, gated** (`experts`). Each compartment has its own risk head on its own
   embedding only; one mix expert sees all compartments (cross-compartment attention). Expert risks are
   standardised, so the gate (softmax over the 6 experts) is each expert's share of the risk. Every expert is
   also trained alone (deep supervision), so the gate can only favour an expert that predicts. Stated weight of
   a compartment = its gate + an equal share of the mix gate.
2. **Same, mix penalised** (`experts_pen`): a cost on the mix gate, so the mix is used only when it beats the
   single tissues ("if a single tissue is better, it gets favoured").
3. **Tissue GAM with pairwise interactions** (`gam`): risk = sum of standardised per-tissue effects (softmax
   weights) + sparse pairwise effects (tumour x stroma, ...). Its Shapley values are the main effect plus half of
   each pair effect, so it is faithful by design; it also names which pairs of tissues interact.
4. **Compartment dropout** (`--comp-drop`): drop whole compartments at random during training, so each tissue
   must be useful alone and removing one (what check I does) is something the model has seen. Applies to any
   model.
5. Later, not tonight: per-patient gates (mixture of experts conditioned on the slide), gates set by each
   expert's measured C-index, training with a Shapley-consistency loss (faithful by training; circular for the
   audit paper, possible for a methods paper).

## Overnight protocol
- 1,853 slides, stroma labels, hospital-held-out rounds 0-4 (5 of the 20), 30 epochs, same seeds as the runs
  they are compared with; read at the best mean epoch (the rule checks I and R now share).
- Compare with the paper's model on the same rounds (n1853 at 1e-3, n1853_rw1e-2 at 10x).
- For each: within-type OOB C-index, the stated weights, check I (Shapley on the 5 rounds), and whether
  faithful would pass.
- Winners get all 20 rounds and checks I and R.

## Added 2026-11-26, after the first screens
The first screens showed why the experts were not faithful: the mix expert carries stroma (its share 24%, stated
19%), and an expert's Shapley value is measured from its output on a zeroed embedding, an arbitrary point that
differs per expert. Calibrated experts (`TissueExpertsCal`) remove both causes, as a model design rather than a
change to the check: each term is exactly 0 when its tissue is absent or removed (the same zero embedding the
model already gets for a slide without that tissue), centred over the slides that have it, and scaled to mean
|z| = 1. The gate is then each term's share of the risk, and the exact Shapley value is the term itself (plus half
of each pair term). The mix is a set of calibrated pair terms (two tissues together), started small and paid for,
so a pair is used only when it beats the single tissues. Screens: experts_cal, experts_calpair (s5_rw1e-2).
