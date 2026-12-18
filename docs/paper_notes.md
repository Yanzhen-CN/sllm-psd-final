# Five-Paper Reading Notes

Read against the five PDFs supplied in the project folder on 2026-10-11;
methods, experiment protocols, relevant figures/tables, and appendices were
checked. These are mechanism notes, not a ranking of incomparable speedups.

| Paper | Local PDF SHA256 | Primary evidence |
| --- | --- | --- |
| DFlash | ffa514e6ce180eb1f7a39c49372f3b8170b99f8bc142d4a4daa0f087bf2ceb91 | Sections 4-5; Tables 6, 8 |
| DFlare | f6b301797ca5496de7bdedb15fd5ae47a04248b62074adfe283ab168a972161f | Sections 4, 5, 6.1; Appendix A |
| DSpark | 522036b0cc16ad4678bd7c278dd0a0ab4da31170af7b97c2041067cc09a8289a | Sections 3.2, 4.1-4.3, 5.2; Appendix A |
| xPress | 3062447be736f1a4d6ee94a6ddb06c1fa98a75828035642d42009a980542b1e1 | Sections 4-5; Figure 3; Tables 1-3 |
| DPara | 02dbc137042cf8cc91715dbbbf9db3770768ac11e78ac0ef1df3874c6985951a | Sections 3-4; Appendices A, C-E |

## DFlash: Parallel Proposal

[Paper](https://arxiv.org/abs/2602.06036). A single block forward proposes tokens,
conditioned by target features injected into every draft layer's KV cache. The
Qwen defaults are five draft layers and block 16. Main Transformers evaluation
uses H200, non-thinking, up to 2048 tokens, temperatures 0 and 1. Serving results
use a different backend/hardware and are separate evidence.

Table 6 compares depths 3/5/8: higher acceptance does not guarantee higher
speedup. Table 8 separates training block size from inference block size;
16-trained to 8-inference works better than the reverse. This supports studying
smaller blocks, not assuming arbitrary block sizes work in the xPress graph.
Keep trained checkpoint and runtime block size separate in every result.

## DFlare: Capacity and Feature Fusion

[Paper](https://arxiv.org/abs/2606.02091). Layer-specific softmax mixtures of
target layers, heterogeneous target/draft KV projections, and progressive
position-weighted training jointly strengthen the drafter. Main Qwen settings
are seven draft layers, nine target feature layers, block 16; Appendix A.2 uses
H20. The main corpus is 2.4M samples, versus DFlash's 800K, so published checkpoint
differences cannot isolate fusion alone.

Section 6.1 controls training data and compares depths 5/6/7; Appendix Table 4
instead varies target feature layers 5/7/9. Do not confuse these axes. D requires
separately trained checkpoints, not runtime removal of arbitrary layers. Start
with a fixed DFlare reference; matched-data depth/fusion ablations are a later
training project.

## DSpark: Dependency and Verification Value

[Paper](https://arxiv.org/abs/2607.05147). A parallel backbone plus low-rank
sequential Markov head restores local dependencies. Confidence c_j predicts
conditional acceptance; prefix survival is product(c_1...c_j). STS calibrates
these cumulative probabilities on held-out data. Main offline results use
temperature 1, seven proposals, matched retraining, and disable scheduling;
they principally establish acceptance, not our batch=1 net latency.

Figure 4 varies total block lengths 4/8/12/16. Its tiny head-overhead percentages
were measured at batch 128, not batch 1. Static threshold pruning is diagnostic;
the full scheduler additionally uses a profiled hardware step-cost curve.
Section 3.2 and Appendix A require non-anticipating admission under sampling:
retrospective selection using future candidate tokens can bias the distribution.
Our single-request extension must include drafting and decision costs and retain
this causal constraint. Pruning may legitimately lose at batch 1.

Section 5.2 handles jagged hardware curves and graph scheduling using capacity
predictions from two steps earlier as a causal barrier. That production design
is separate from a same-round, single-request utility controller.

## xPress: Refinement Budget

[Paper](https://arxiv.org/abs/2608.02438). A rank-256, strictly causal refiner reads
draft hidden features and token prefixes; Jacobi passes update the block in
parallel. Fixed features imply convergence to the refiner's sequential greedy
output, not necessarily the target's output. Joint co-training, anchor loss,
and self-conditioning matter: a published head is not a drop-in universal module.

Single-request Table 1 uses HF, H200, non-thinking, 2048 tokens, temperatures 0/1;
sampling acceptance is averaged over five seeds and throughput over five rounds.
The vLLM table is a distinct serving experiment. Figure 3 plateaus near seven
passes with small non-monotonic changes; Table 3 shows increasing pass cost.
Sweep 0/1/2/4/6/7/8/12/16. R=0 is a same-checkpoint bypass ablation, not the
separately trained DFlash checkpoint. The current serving graphs bind R at
initialization: per-round switching is not implemented yet.

## DPara: Conditional Execution Overlap

[Paper](https://arxiv.org/abs/2609.27396). M-DFlash precomputes branches for all
acceptance boundaries from multiple feature-less anchors while target verification
runs. After verification, the frozen lightweight head conditions the selected
branch on the bonus. The backbone needs adaptation; this is not a stream switch
on an ordinary DFlash checkpoint. The fixed confidence head is not used for
dynamic truncation.

Main evaluation uses H800, batch 1, greedy, 512 new tokens, seven drafts and an
extra drafting GPU; Appendix C covers sampling. A10 drafting and GB200 single-GPU
colocation have different resource budgets. Single-GPU streams can contend.
Measure overlap on/off with the same adapted checkpoint and device budget,
including transfers and barriers. The unsuccessful OpenBMB URL lookup does not
prove that no public implementation exists; authoritative code/checkpoint
availability remains unresolved.

## Integration Implication

Current October 30 plan: reproduce native DeepSpec DFlash/DSpark and profile
acceptance/cost first. Reproduce xPress refinement separately, then choose
compatible integration candidates from evidence. Port calibrated V or profile K
only after correctness gates. D is a checkpoint axis; O is conditional.
Compare each paper in its original harness separately before claiming reproduction
of its tables. No five-way Cartesian sweep or dynamic scheduler is justified yet.
