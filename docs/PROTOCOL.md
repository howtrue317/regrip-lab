# Experimental protocol

## One observation, several futures

The base is Farama's [FetchPickAndPlace-v4](https://robotics.farama.org/envs/fetch/pick_and_place/). Each action gives a Cartesian displacement and a gripper command. A control step integrates 20 physics substeps at 2 ms each. ReGrip Lab removes the standard time-limit wrapper, constrains the goal to the opposite half of the table, changes the task score, and adds a single policy decision after a scripted probe. All task and renderer changes happen in memory.

1. Draw a reproducible scene. Perturb the **initial pick pose** relative to the simulated cube. Real-world perception before the first reach is outside the study.
2. Align, lower, attempt closure and lift for 31 steps. Capture one 64 × 64 RGB image and the last 20 observations of the hand. Each row contains two jaw readings in mm, XY tracking errors in mm, height relative to the resting cube center in mm, and the gripper command.
3. Save `mjSTATE_INTEGRATION`, the current controller observation and the trace length. The model, goal, and case stay fixed. Restore the checkpoint, recompute derived quantities and truncate the trace before **each** alternative. The controller and physics have no further random draws. [MuJoCo state documentation](https://mujoco.readthedocs.io/en/stable/programming/simulation.html).
4. Continue the transfer or open the hand and perform one regrasp. Every branch then transfers, lowers, releases and retracts. A carry takes 70 steps total and a retry takes 106. A branch cannot ask for a second retry.
5. Require a lift over 50 mm at some point in the episode. Over the last five control steps require a summed jaw opening above 74 mm, center error at most 24 mm in 3D, and displacement below 2 mm for each adjacent pair. The first unmet check in the order lift, release, stability, distance determines the diagnostic label. A lifting event on the probe can satisfy the lift check. These are operational criteria, not force-closure proof.

The policy uses no case label, episode ID, current ground-truth cube position, or future outcome as input. Simulation state supplies the initial proposal, camera extrinsics for the calibrated comparison, scoring, and privileged regression targets during training. These inputs limit external validity.

## Scenes

All scene sets are stratified by index modulo six. Indices start at zero. Initial XY is sampled by the underlying environment. The table goal is independently jittered. Here and below all offsets are in the robot's world XY frame.

| Stratum | Regular distribution | Shift distribution |
|---|---|---|
| nominal | XY error within ±7 mm, small height jitter | Same proposal noise |
| open | First close command suppressed through the probe lift | Same transient actuator fault |
| offset-x | Signed X magnitude 34–63 mm | 59–74 mm |
| offset-y | Signed Y magnitude 55–88 mm | 82–104 mm |
| shallow | Initial grasp 29–60 mm above nominal | 47–68 mm |
| diagonal | X as above and signed Y magnitude 16–30 mm | X as above and Y magnitude 16–38 mm |

Regular scenes use a sliding friction coefficient between 0.72 and 1.22, camera yaw jitter up to 5° and pitch jitter up to 3°. Shift changes them jointly to 0.38–0.65, signed 9–16° and signed 6–10°. The cube also changes from red-orange to orange-yellow. The stress split combines factors, so its gap cannot be attributed to a single nuisance. The camera-only diagnostic holds the rendered observation and initial state fixed.

| Split | First seed | Count | Use |
|---|---:|---:|---|
| train | 10000 | 2,400 | Fit and develop |
| val | 110000 | 360 | Select fixed-policy checkpoints |
| test | 210000 | 600 | First regular evaluation |
| shift | 310000 | 600 | First stress evaluation |
| audit | 410000 | 600 | New regular scenes for the continuous extension |
| audit_shift | 510000 | 600 | New stress scenes for the continuous extension |
| jig | 610000 | 600 | Independent camera-estimation experiment |

The first six sets comprise **5,160 physical decision states** and **30,960 fixed-action branches**. These branches share prefixes. The 600 plate cases are separate. The materialized NPZs include only the first six sets. Regular and shift are new draws within designed simulation families. The original test and shift scores motivated the continuous extension, so it is assessed on audit splits with fresh seeds. The later calibration experiment is reported separately.

## Fixed actions and training

| Action | Regrasp offset in mm |
|---|---|
| carry | None, go directly to transport |
| retry | (0, 0) |
| x+, x− | (+51, 0), (−51, 0) |
| y+, y− | (0, +80), (0, −80) |

Aperture control carries when the sum of the two finger readings is in [26, 74) mm and retries centrally otherwise. The color rule augments it with a red-dominant centroid. The training camera usually hides a cube behind the hand in the +Y direction when less than seven pixels match, so that case falls back to +80 mm. This deliberately simple prior can fail on other views and colors.

The PyTorch selector maps a three-layer image CNN and two temporal convolutions over the 20 × 6 trace to six independent Bernoulli scores. Several branches may succeed. We minimize mean binary cross-entropy with AdamW, batch 96, learning rate 0.003, weight decay 0.0005, gradient norm clipped at 2. A retry incurs a 0.035 utility penalty before argmax. We keep the best validation mean success minus retry penalty across 15 epochs, using lower Brier score to break ties. Reported placement success itself is unpenalized.

- **proprio** and **rgb** withhold one input stream.
- **single** samples one fixed random branch per training scene, giving 2,400 labels. Its other outcomes remain masked in every epoch.
- **budget** uses all six branches of the first 400 scenes, also 2,400 labels. The 400 scenes cycle six times per epoch. This matches training updates and label count while sacrificing scene diversity. The full compute cost of data collection is not matched.
- **fusion** uses the 14,400 labels from all 2,400 scenes. The main run uses seed 1701. Two more initializations quantify optimization variability.
- **fixed_oracle** reads all six realized outcomes after execution. It is an upper bound for those six actions only, never an executable policy. The initial score file calls it `oracle`.

## Training coverage and ranking

The training-only [quality audit](../results/quality.json) counts distinct byte-exact RGB and hand trace pairs. This detects exact duplicates only. The primary key of the attempt table is (seed, skill). A preference requires the same seed, a success and a failure. A scene with p successes yields p × (6 − p) pairs. Ties and all-failure scenes receive no ranking target. Binary supervision still includes these scenes.

The exploratory ranker adds 0.5 times the mean softplus of losing logit minus winning logit to the original BCE. Average over pairs per informative scene, then over informative scenes in the batch. The control uses the same initialization, data order, number of training steps and validation rule. The control hashes are checked against the original three seeds. The test and shift partitions were already inspected, so this follow-up is exploratory.

## Forecasting short-term state

Replay the 2,400 training, 360 validation and two 600-scene initial evaluation partitions without rendering. Match each prefix trace and all six outcomes against the recorded experiment. This provides 23,760 trajectories from the existing 3,960 states. No audit or plate scenes are used. The target at 5, 15, 30 and 36 control steps is the cube's XYZ displacement from the decision instant and the **absolute summed finger opening**, in mm. Timing is relative to the decision. At step 36 a retry has finished its lift while a direct carry is retreating. These are different motion phases.

Freeze the original seed-1701 fusion encoder trained on outcome supervision. Normalize its 88 features and the commanded XY destination relative to the proposed pickup using training means and standard deviations. The goal can correlate with the initial cube side by design. The predictor has no access to post-decision observations or simulator object coordinates. A shared 96 / 64 SiLU MLP predicts all four horizons directly. The three neural controls differ only in a six-element input. Use zeros for **blind**, a two-way one-hot code for **phase** (carry vs. any regrasp), and the full one-hot code for **conditioned**. Only the last can distinguish among the five retry variants.

Use AdamW at 0.003, weight decay 0.0005, batches of 96 states, gradient norm bound 2, and 40 epochs. Smooth L1 uses units of 80 mm with beta 0.05. Minimize validation mean Euclidean displacement error plus mean absolute opening error to select checkpoints. The three seeds 2901–2903 change initialization and minibatch order of the head only. Also score zero motion with current opening, mean training target per horizon, and mean training target per skill and horizon.

Average Euclidean displacement error over all six alternatives and four horizons within a scene for the paired bootstrap. The moving subset is selected **after prediction** at each horizon by actual displacement of at least 25 mm. Report it separately to expose easy static cases. The gap metric is absolute error on the summed finger opening. The continuous audit uses no forecasts. Forecast errors alone say nothing about placement, performance on unseen skills, or video generation.

### One-step action choice from predicted lift

A separate follow-up uses the current aperture gate to carry a held cube. Otherwise it chooses the retry with the greatest average predicted vertical displacement 36 steps after the decision. Average the three conditioned heads before the argmax. Break ties by the original skill order. The direct carry is excluded from this ranking because it would already be retreating. Read the realized outcome of the selected skill **after** the decision. The high-level policy picks once from a finite set. Its target is a surrogate for final placement and there is no multi-step search.

On the original shift split this recovers 34 cases and loses five relative to the fusion selector. Compared with the fixed color rule the planner recovers two cases and loses eight. It sees the commanded destination as an additional input and uses three heads. These comparisons reuse the initial splits and are exploratory. The three heads share one representation trained on fixed-action outcomes.

## Continuous extension

The two continuous policies share the same aperture gate, nominal 45° field of view, camera extrinsics, grip-centered reference, calibrated horizontal plane and color mask. The viewing ray through the centroid is intersected with the nominal plane of the cube center. The camera orbits its anchor at 344 mm and the anchor is 32 mm above that plane. The formula is in [geometry.py](../src/regrip/geometry.py). Projection returns the proposed XY change to the original pickup. A missing color mask triggers the shared fixed fallback.

The residual regressor uses 14 camera, mask and aperture features, 32 and 24 hidden units with SiLU, and a two-component prediction. On **1,706** visible, aperture-gated training examples the target is the true post-probe XY displacement minus the geometric estimate, scaled by 10 mm. No test positions are used for fitting. Training uses smooth L1 loss, seed 5432, 80 epochs and AdamW. Inference clips each residual to ±18 mm and bounds the command by ±90 / ±135 mm. These are simulation limits. The continuous and fixed action spaces are different.

## Calibration diagnostics

`sensitivity` reuses all 600 shift-audit observations and changes only the angles assumed by the controller. The nominal mount sets both angular offsets to zero. Perturbations add independent signed errors of 5° or 15° to each angle. These correlated re-evaluations are not additional independent test scenes.

`calibrate` renders a separate uncluttered view of four bright spots at known jig coordinates in a 160 × 160 exposure before each new scene. The fitted camera has **two** degrees of freedom. The projection model assumes known stand-off, anchor, roll, field of view and plane. A coarse-to-fine search minimizes pixel reprojection error. Missing dots, implausible sizes, invalid poses and poor fits cause rejection. Batch calibration falls back to nominal on rejection and counts it. Single-episode board mode raises an error. The ideal synthetic board omits optical distortion, clutter and physical mounting error.

## Uncertainty and units

For each comparison the paired difference for scene i is the difference between two binary placements on the same state. Use 4,000 bootstrap draws with replacement **within stratum**, resampling complete pairs, then take the 2.5th and 97.5th percentiles. This interval measures scene sampling variation for fixed weights. It does not correct for multiple comparisons, estimator selection, or domain transfer. Recovery is success conditional on the direct carry having failed. A harmed case is a direct carry success reversed by the selected policy.

All CSV errors are final center distances in mm. Passing the distance test alone does not ensure a successful placement. The rendered marker is a visual guide, not the acceptance radius. Motion is simulated; this package does not connect to hardware.
