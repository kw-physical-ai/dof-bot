# DOFBOT Test1 visual feedback

[상부 영상과 집게 좌표 비교](evidence/geometry/README.md) · [팀 보고서 작성 가이드](REPORT_GUIDE_KO.md) · [실험 로그·카메라 비교·프레임별 분석](evidence/wrist75/README.md)

[최종 발표 수치와 재현 방법](evidence/r17/README.md) · [수집·학습·실물 검증 기록](EXPERIMENTS_KO.md) · [3종 실행과 정지](SORT3_KO.md)

[DOFBOT-73 오프라인 학습 및 검증](evidence/model73/README.md) · `./Sort3.command replay` · `./Sort3.command check` · `./Sort3.command run`

[Mac에서 인식·학습하고 Pi에서 두 카메라와 로봇팔을 제어하는 실행 절차](HOST_PI_KO.md)

This experiment adds supervised camera checks to the Test1 Raspberry Pi sorting runner. It uses the Test1 field bundle for camera calibration, board geometry, servo access and the motion launcher.

- The overhead and wrist cameras each record every decoded frame. Review gates log the exact saved frame number from each camera.
- The reviewer checks the object and fingers before closing, confirms the object follows the lift, and reviews alignment again before opening. Corrections use checked moves and a fresh frame before the next decision.
- The paper trial uses a straight Cartesian descent and checks clearance through full jaw closure. The bottle trial turns the wrist to try grasping the outside of the neck.
- An object counts as placed when its first contact with the board is inside the designated color pad. A frame showing the final position is supporting evidence.

## Run with a field bundle

Copy `rule_sort.py` into the Test1 trial folder containing that trial's input image and plan. Generate a fresh plan with the field bundle's calibration and surveyed scene. Use the field bundle's `test1.py run --rule-plan` launcher and its locally verified runtime release. The runner expects the existing Test1 Python modules beside the verified Pi runtime. The `plan` command calculates a route and hover targets without sending motor commands.

The runner pauses at review gates. The review event gives the expected response filename. The reviewer writes a JSON decision containing `action` and `reason`. Valid actions are `proceed`, `adjust`, and `stop`. A preclose correction also requires `fingers` and `pickup` image coordinates. A correction before release requires `contact_pixel`, the estimated first contact location in the overhead image. Save the decision through a temporary file and rename it into place.

A preclose `proceed` decision for the bottle also requires `"exterior_sides_confirmed": true`. Set it after seeing a fingertip on each side of the neck. The camera views must show enough of both fingertips to make that judgment.

`review_frames.py` extracts the indexed overhead frames around release from a local copy of a trial. The paired wrist stream is recorded in the trial's `wrist` subfolder.

## Bottle exterior field observations

Two field attempts targeted the outside of the bottle neck. The first ended while waiting for a preclose decision. In the second, two lateral corrections brought the upper finger across the shoulder. The other finger remained obscured in the overhead view, and the wrist view clipped the neck at its lower edge. The run stopped before closing and the arm returned home. These attempts provide alignment evidence. A previous lip-targeted trial recorded the bottle shifting on the board while the jaws closed with no clear resistance or lift.

Later supervised neck and body attempts paused after an initial jaw stroke. One trial showed 3° of resistance during the initial stroke and only 1° after tightening. The bottle remained on the board. The runner now records the initial and final readings, and presents the final reading at the visual lift gate.

`estimate_bottle_height.py` uses a paired overhead and wrist frame with four visible blue-pad corners. It estimates the wrist view against the calibrated board and reports the range of rim heights consistent with the annotated pixels. One field pair yielded a median of about 62 mm above the board, with an approximate 10th–90th percentile range of 56–66 mm across the sampled assumptions. A subsequent higher exterior approach still did not lift the bottle. The height estimate remains experimental.

The parked wrist view gives another perspective without changing the arm pose. The estimator checks blue dominance to separate the reference pad from the tinted board, and can check a visible upright base and export sampled height and radius percentiles. In a parked field pair the rim height samples had a median of 76.4 mm and 10th and 90th percentiles of 73.1 and 79.5 mm. The previous approach correction put those height estimates on both sides of the 230 mm workspace limit. A subsequent open-jaw hover reached its pose, but the wrist view lost the bottle. The trial stopped above the work surface.

`check_wrist_view.py` fits the wrist projection from the parked blue-pad pair and propagates it using the vendor camera link on arm joint 4. It compares the sampled projections with recorded joint poses and scores the bottle position along each candidate route. In the parked trial, an early frame with the pad visible had a median projection error of about 6 pixels. Across the 62 fitted routes and 65 sampled camera models, no waypoint put the rim within the frame or its 40-pixel margin. The wrist recording at the tested hover also missed the bottle.

A later run stopped before descent after the overhead image showed that the bottle had shifted onto the blue-pad approach. An offline check for that location found no hover meeting the required board clearance. Three interior candidate locations produced modeled approach paths with minimum clearance of approximately 85–88 mm. Those candidate paths still need a field trial with the bottle repositioned.

After repositioning, a higher approach followed by a Cartesian descent kept the bottle in place through the approach. Two brief jaw-motion comparisons showed the fingertip sweep near the neck and guided lateral corrections. The final pinch still did not lift the bottle.

`fit_bottle_fingertips.py` fits the midpoint of the fingertip meshes to the estimated 3D neck position, seeks similar fingertip heights and checks that the open links clear a modeled bottle envelope. With `--neck-radius`, it also checks modeled contact on opposing sides below the rim and ranks candidates by the difference in their expected first-contact jaw angles. It requires SciPy in addition to the field bundle's offline dependencies.

Use `--pitch` to target a gripper pitch at the final waypoint while fitting the approach freely. For a trial with one upright bottle, a 145° fit produced a route with about 12 mm of modeled open clearance around the bottle. At the final waypoint, the wrist image clipped the rim and the overhead image obscured one fingertip. The trial ended with an open-jaw retreat, and the paired frames document the limited view before closure.

In a raised observation trial, the measured pose `[98, 132, 0, 2, 89, 30]` showed the upright bottle rim, base and all four blue reference corners. Using the visible base to constrain the rim fit gave height sample percentiles of 72.7, 79.9 and 89.5 mm. The supervised grasp trial repeated the raised observation before following a path fitted with `--open-jaw 30`. At preclose, the wrist camera again clipped the rim and one fingertip remained obscured overhead. Keep the raised frame as position evidence and review fingertip visibility separately before closure.

Two field trials used this contact check. The first reached the low observation pose with the jaws visibly displaced from their projections. The second used a locally reviewed image correction and reached the bottle with open jaws on either side. The initial wide stroke displaced the bottle and the trial stopped before the pinch. Both recordings remain available for approach evaluation. The fixed wrist camera clipped the pinch area in both cases.

The exterior bottle rule now pauses between short increments of the wide stroke. It compares three new overhead frames to the rim before the stroke and stops further closing when both patch sizes agree on a persistent displacement. Low confidence goes to the visual review gate. Replay of the recorded displacement flagged it by frame 1090, before the wide-stage review at frame 1093. The displacement check still needs a live trial on the arm.

`check_fingertip_motion.py` compares image-patch motion at reviewed left and right fingertip features with the projected motion of the modeled link centers. It also locates the first sustained rim movement in the indexed recording. In the replayed wide stroke, one image patch moved 4 pixels vertically where the corresponding model center moved about 16 pixels, and the rim shifted about 7 pixels left by the review frame. The measured rim-height fit also ruled out the tested depths of 23 and 30 mm below the lip at the configured bottle clearance. At 16 mm the best modeled open clearance was under 5 mm. These checks do not establish a verified grasp route.

## Vinyl knot field observations

The first raised-knot attempt aligned laterally but did not lift the film. The retry reused the supervised board-plane adjustment in a fresh scene, descended farther, and passed the two-camera lift check. The modeled clearance at full closure was 8.9 mm in that retry. The reviewer corrected the red-pad approach twice. After a review timeout, the vinyl was still held above the pad. The release resumed from a freshly checked pose. The operator confirmed first contact inside red. The camera sequence showed the film springing toward the right edge after separation and did not resolve the contact point.

Use `reviewed_pickup_xy` only for a point reviewed against the current scene. Automatic plan generation includes that point when calculating the hover and route. The `resume_vinyl_release` plan is for an interrupted carry with the film still visibly held. It also requires the measured starting position, a fresh reference image, and an unobstructed red-pad corner for preflight.

Set `workspace_polygon_px` to the surveyed pickup area in the current reference image. Set `workspace_radius_mm` to also limit pickups relative to the calibration's `radial_origin_xy_mm`. The plan records excluded materials and their reasons in `skipped`, then ranks routes for the remaining materials by XY travel. A plan with an empty `routes` list cannot start a hardware trial.

For an elevated pickup target, add the matching surveyed board-contact point to `workspace_footprint_pixels`. The planner uses this point for the image polygon check and checks calibrated reach and hover using the pickup target.

To test a random physical relocation, add a `relocation_seed` and the image rectangle `empty_relocation_bounds` to the annotations. The planner samples reachable positions inside that rectangle. Use `avoid_relocation_pixels` to keep the new placement at least 35 pixels from recent ones. The field runner checks the reviewed scene, requires a confirmed lift, preserves wrist rotation while raising, and confirms the object is still held before turning. It records release and a separate relocation decision. A relocation supplies a new pickup for the next sorting trial. It contributes zero scored transfers to the color pads.

In a successful relocation review, include `next_pickup_px` at the observed grasp point in the returned-home frame. For a bottle also include `next_footprint_px` at its board contact. The watcher can use this frame and its recorded digest as the new material template, then require agreement in two fresh frames. Enable new-trial discovery with `--relocation-root`, or supply a completed results folder using `--relocation`. The planned landing coordinates are kept for comparison.

For a confirmed vinyl relocation without a reviewed pickup point, the watcher searches near the planned landing using the original pickup template at two scales. It accepts a new template only when both matches agree in the recorded return frame, then checks it in the two fresh observations. In the archived relocation the fallback found the material about 7 pixels from the manually reviewed pickup. It withheld a route when the recorded landing was empty or the original reference was unavailable.

Use `--plan-relocation` with an empty rectangle reviewed in the reference image, a workspace polygon and a seed. The watcher checks both current images against the empty reference, keeps the sampled point clear of visible changes and the workspace boundary, and avoids detected pickups and recent landing points. It reports a separate relocation plan when there is a reachable pickup and a clear modeled landing. A blocked landing leaves the sort plan intact.

The vinyl completed one physical relocation and subsequent red-pad sort, with first contact confirmed on video. Later attempts from red looked promising at the initial lift gate and failed the carry check. Preserving wrist rotation still led to a failed carry. A base-only turn exposed another case where the vinyl stayed on the board.

At the placement gate, review the descent and release sequence in the reported `contact_window`. Send `action: proceed` only when the first surface contact is visible inside the correct sheet, with `first_contact_frame` as the overhead frame number and `contact_pixel` as its board-surface coordinates. The runner checks the recording and the visible sheet, then saves the exact JPEG and its digest in the verification record. Subsequent movement and final occupancy are diagnostics. Use `action: stop` when first contact is outside the sheet or cannot be determined.

For the next cycle, include `resting_pickup_px` when the stopped object is visible in the returned-home frame. Include `resting_footprint_px` for a bottle. The watcher uses this separate image to register the pickup for another random relocation. A successful placement stays credited if the object rolls away, goes out of view or cannot be picked again. A relocation uses its own modeled landing and can be planned while the destination color sheet is covered.

Run `review_frames.py RESULTS --wrist --output OUTPUT` to extract overhead frames and nearby wrist frames using the cameras' recorded monotonic timestamps. An overhead frame has no wrist entry when no recorded wrist timestamp is within 150 ms. On the archived red-pad sort, overhead frame 3996 paired with wrist frame 3772. A paper release with visible separation but an occluded contact stayed unconfirmed.

Use `review_frames.py RESULTS --gate-frame FRAME.jpg --output OUTPUT` to replay any recorded visual gate. Use `--watch-runtime RUNTIME --output OUTPUT --seconds SECONDS` to stage the active gate while a trial is awaiting review. The packet contains the two exact gate photos and their hashes, measured joints, and the surrounding indexed frames. Placement packets include the full reported contact window. The watcher publishes the pending review in `latest.json` and issues no approvals.

`--rank-release` adds review candidates from consecutive frames with new visible coverage inside the color sheet. The archived vinyl placement highlighted overhead frames 3994–3995. Two paper releases with occluded contact had no consistent pad-motion candidate, and a clipped reference pad was marked unavailable. The output identifies image changes for review. It supplies neither a first-contact coordinate nor a placement decision.

When stopping at the descent or preclose review, the reviewer can set `clear_for_open_return: true` after checking the work area. The runner checks that the jaw is still open and the measured arm follows its recorded approach, then returns along the same waypoints in reverse order. A changed arm position, insufficient modeled clearance or an operator stop prevents the return. This restores the observation pose for the next trial after an approved open-grip abort.

In a live high observation trial, the arm replayed 34 open-jaw waypoints and finished within one degree of its observation pose without starting descent. Replay also validated the return from a recorded low open approach and rejected a repeat after the wide closing stroke.

Normal lift, carry and release returns check the modeled clearance of both homing segments before motion. The arm folds with the base angle fixed and rotates the base only after folding. A live return from an elevated empty-jaw pose exercised both segments. The stricter closure test at that pose was declined before jaw motion, leaving the jaw open for the return.

## Evaluate offline

Keep field recordings under `learning/raw` and review labels in `learning/reviewed.json`. Each label contains the relative result folder, lift JPEG filename, whether the object lifted, and whether the first contact was inside the destination. Use JSON `null` for an unconfirmed placement. Run `prepare_grasp_data.py` before `train_visual_lift.py`. The latter evaluates paper lifts with entire trial groups held out. Use `--bundle` and `--dataset` when running it from a separate checkout. Supply `--fallback-camera` if older runs lack calibration and the bundle holds it at a different path.

The latest offline paper evaluation covered 16 examples across 14 trial groups. The image model got 12 right and the jaw-resistance rule got 16 right on this dataset. The field runner still requires a visual lift decision. Raw recordings and field configuration stay in the field bundle.

`learn_worker.py` runs beside the archived labels and training scripts inside a separate directory under the Pi Test1 runtime root. Give it a run duration and a verified bundle path. It imports explicit lift decisions from completed trials while the robot is stopped, preserving prior review labels. When new labels are available it rebuilds the index and runs the offline evaluation. The resulting model stays in the worker directory.

When a visual check stops the trial before a completed grip, the worker archives the overhead and wrist pair at that check and indexes the approach outcome. These frames feed approach evaluation separately from the lift labels.

The same archive records a stop from the wide-stroke displacement check with `decision_source: automatic_guard`, so a later review can distinguish the stop from a manually reviewed outcome.

An initially positive lift can be marked `grasp_evidence_uncertain` at a later review in the same attempt. The learner excludes that lift and withdraws its provisional label if it was already collected. This matters when a thin piece of vinyl appears to rise against the jaws but a small base-only movement reveals that the piece stayed on the board.

`material_worker.py` can read that worker's updated index and evaluate each material once both lift outcomes have sufficient independent trials. After the real vinyl relocation and subsequent red-pad transfer, the vinyl image model and jaw rule each scored 6/8. The image sequences also documented two actual lifts without jaw resistance strong enough for the existing rule.

The worker now also evaluates paired grip-to-lift image features on independent held-out trials. The report counts false lift confirmations, missed lifts and the cases where image and jaw evidence agree. In the current field data, the paired candidate scored 9/17 for paper compared with 12/17 for lift-only, and both scored 7/10 for vinyl. Plastic has one positive trial group and remains below the threshold for validation. These are offline evaluations only.

`replay_motion.py` scans the indexed overhead and wrist recordings in a Test1 runtime directory. For each review window it reports the frame numbers with the largest image changes. These are the first frames to inspect for displacement or separation. Arm movement and occlusion can also change the image, so the scores are review cues.

Review of paired overhead and wrist frames after movement confirmed retention in two vinyl trials and failure to retain in three. On the same five trials, a 29-pixel pickup template with a 14-pixel search margin had peak normalized correlations of -0.106 and 0.381 for retained vinyl and 0.505 to 0.966 for failed retention. Wider templates overlapped. All three failures started near the red pad, so these observations support further review of the pickup point during carry and leave the automatic gate unvalidated.

Before a distant vinyl release, the runner compares three new overhead frames to the original source at two image scales. It withholds release when the same visible source patch persists, and still requires visual review of retention when evidence is inconclusive. On five archived sequences, this stricter check flagged one of three failed carries and neither successful carry. The learner keeps the paired guard images separately from the initial lift labels.

Sorting and random relocation both require a paired retention review after the raise and before turning toward the destination. Review records can confirm retention, identify a visible loss, or leave it unknown. The learner archives the two images with their hashes and keeps the retention outcome separate from the original lift. A persistent match at the vinyl pickup invalidates the provisional lift label.

For paper, the lift review now includes both the elevated jaw error and the original source patch. The runner stops before carrying only when the paper still matches the pickup in two image crops and neither jaw reading indicates resistance. Archived elevated jaw feedback matched 15 of 17 paper outcomes, with two actual lifts below the resistance threshold. On the eight trials that retained a source frame, the combined stopping check caught one failure and did not flag a reviewed lift. An uncertain source view still goes to visual review.

## Compare candidates without moving the arm

`check_paths.py` compares wrist angles, pitch, grasp height and approach height for the bottle using the calibrated arm model. It checks the approach, vertical descent and full jaw closure. It also calculates clearance for a range of release heights at previously recorded paper poses. Supply a field bundle and its camera fit and board map. Run the checker with one or more annotated `--pickup` pixels and optional measured `--paper-pose` joint vectors. The report checks modeled clearance. Grasp and placement still require physical observation.

`learning/evaluate_crop_sizes.py` compares five image window sizes. It chooses a size inside each training split and scores the choice against a separate held-out trial. On the first 16 paper samples, the nested selection and fixed 144-pixel window both scored 12/16. The jaw rule scored 16/16. The dataset had one independent positive lift for the bottle and one for vinyl, so those materials were omitted from the nested evaluation.

`track_scene.py` searches near a previously reviewed position for each material. It tracks the local image patch and flags weak or ambiguous matches. A new observation still needs its own work-area and motion checks. On the recent field frames, the patch tracker retained the known bottle and vinyl positions and flagged the paper after it moved. The global detector had mislabeled the vinyl as paper in one of those frames.

`evaluate_reacquisition.py TRIALS --empty EMPTY.jpg` replays a whole-frame search after large position changes. It requires agreement between two rotated exemplars and excludes exemplars within 45 pixels of the reviewed test pickup. Within 16 pixels of the reviewed pickup, it found paper in 0 of 7 scenes, vinyl in 1 of 7, and the bottle in 4 of 10. The empty-board check also produced high-scoring peaks. This experiment runs offline and has no connection to the pickup queue.

`watch_scene.py` turns two agreeing observations into an updated plan. It checks the scene against two stable pad references, defers ambiguous matches, and keeps joint reads and camera capture under the arm lock. Use a reviewed reference image and annotations containing the material positions, fixed pad positions, workspace, and observation pose. Use `--seconds` and `--interval` for live observation, or `--frames FIRST SECOND` for replay. The latest status and route are in `latest.json`. The matching `latest.jpg` is identified by its SHA-256 hash. The watcher issues no motor commands.

With `--learn-pickups --relocation-root .`, the watcher can reuse a visually corrected grasp after a confirmed lift and retention check referencing that same lift. Each acquisition is evaluated independently, including those in stopped runs. The placement outcome does not affect pickup eligibility. Matching calibration, nearby pixels and patch agreement in both current frames are required. In full-frame mode only paper and vinyl reuse corrections. The upright bottle uses fresh rim geometry. Proposals still require review.

Fixed drop poses are in `rule_sort.FIXED_DROPS`. Set `blue_right` to true in a reviewed execution spec for the alternate 83° paper approach used in paper420c. The default remains 86°. Check the path against the current bottle position. The alternate reached the edge of the blue pad in one trial.

Run `python probe_feedback.py TRIAL/results --footprint X Y` with the projected upright bottle base in overhead pixels. This offline diagnostic reports recording gaps and the first sampled jaw command with at least 3 px of median displacement. Missing evidence yields null. Displacement alone cannot confirm a grasp.

`trial_queue.py` reads the watcher output and completed trials under the Test1 runtime. It prepares one test for the existing single-transfer launcher. A verified relocation at the observed pickup takes priority for sorting. Two stopped trials at the same pickup defer that site while other candidates remain eligible. The queue binds the plan, reference image and runner hashes in `ready.json` and expires the observation after 50 seconds by default. It does not issue motor commands. A queued launch keeps the stop marker set through a two-camera `prestart` review. The review must confirm the work area is clear, and the runner then rechecks the scene and marker before enabling motion.

The relocation planner ranks each reachable material with its own checked landing point. The queue tries untested pickups before retrying a stopped pickup at the same stage, and uses distance to rank pickups with the same attempt count. It stages the landing point for the selected material. Two expired start reviews at the same site also defer it, with a separate reason from failed grasps.

After a review authorizes motion, the runner compares a new overhead and wrist pair with the exact reviewed images. It compensates for exposure changes and logs the frame indices and coherent color changes in each view. A changed scene invalidates the response and opens a new review, up to two times in the same phase. After a stop response authorizes an open-grip return, any renewed review can authorize only that return. The accepted lift image is the one used when recording the grasp outcome and eventual placement.

Descent, closure, and carry reviews use images captured one second after the arm reaches its pose. The comparison immediately before motion still uses a fresh overhead and wrist pair. The scene watcher also accepts a separate `--pad-reference` from the same camera setup, so it can verify an exposed color sheet when a relocated object had covered it in the tracking reference.

`trial_dispatch.py` copies a valid current queue bundle into a new trial directory and opens that preflight on the Pi. It checks the release manifest and rejects stale, altered or previously dispatched bundles. A start review that expires without a decision can reopen once at the same site after two minutes and a fresh observation. A changed stop marker or another preflight failure defers the site until the scene changes. The dispatcher supplies no visual approvals and uses the same runner and camera checks as a manual launch.

An end-to-end replay on the Pi used the archived vinyl recordings to produce a relocation bundle, reacquire the relocated item and produce its sort bundle, then wait when the resting item fell outside the pickup area. The replay verified both bundle hashes through the dispatcher without sending motor commands.

## Randomized simulation campaign

`sim/campaign.py` continues training on newly randomized three-material scenes until its time limit. It checks separate held-out scenes at three error levels after each batch and writes a candidate model. Simulated items beyond the reachable workspace are skipped, and credit is based on first contact inside the correct pad. The campaign drives the synthetic camera and geometry only. Its candidate stays separate from the field controller.

## Three-material timing

For a reviewed plan, the field runner accepts `--limit 3` to follow the shortest eligible route in a single recording. The default is one transfer. Queued jobs, custom drops, recoveries and random relocations remain single-transfer operations. The operator reviews the initial scene with the stop marker set. Each subsequent pickup requires a return to home and a fresh object and pad check. An unverified placement stops the batch. A recovery is a separate trial and cannot complete the original timer.

The overhead stream clock includes review and retry time. Each accepted release records its first-contact timestamp. Only a run with three distinct verified placements reports `within_180_seconds`. A contact at exactly 180 seconds qualifies. The field-rules simulation reports `all_three_by_180` at the third distinct correct contact, before the final verification delay. Simulated timing does not predict live review or servo latency.

## Full-frame pickup proposals and fixed transfers

Train the template bank with reviewed upright-bottle, paper and knotted-film scenes. Each trial directory needs a 640×480 overhead `before.jpg` and a `plan.json` with the corresponding `objects` pickup pixels. Use the neck rim and knot as labels. Keep validation layouts separate.

```sh
python scene_pickups.py bank.npz --train trial1 trial2 trial3
python scene_pickups.py bank.npz --review first.jpg second.jpg
```

For the upright bottle measured on this board, add `--pickup-bank bank.npz --rim-height-mm 80` to the field watcher. This mode searches two fresh frames across the image. It reports a `proposal` for review only. It derives the bottle footprint using the plane and height estimate and omits old XY corrections. Check the actual height for a different bottle. Ambiguous, overlapping and unstable candidates are withheld. Vinyl folds can shift the apparent knot. Confirm the knot visually. The route score compares planar travel and does not certify obstacle clearance.

After confirmed lift and retention, the standard transfer uses joint targets in `rule_sort.FIXED_DROPS`. Blue uses the verified paper pose. Red uses the corrected film release from the recording with first contact at (584, 296). Green uses the mirrored approach and lower pose. In H1F50w the overhead review estimated first contact near the image edge at frame 2304 (145.6 s). The automatic placement check was inconclusive. A later wrist image showed the upright bottle on green. The gripper holds its commanded angle through transit. The simulator rewards a correctly identified successful grasp. First contact remains a separate sorting metric. No trained policy writes servo targets directly.


## Limits of the latest field trials

The external neck route for rim (335, 276) requires the reviewed fit and camera setup. The two body patches track motion during approach. Do not translate these joint targets to a new layout. A separate paper retry reached blue at 174.4 s on its own clock. Neither recording qualifies as a three-item timed run.

At the reviewed vinyl knot (116, 390), the wrist rotates only for observation and returns before descent. The two observations yielded 828 and 563 changed pixels. These measure motion, not independent visibility of both fingertips. The bottle obscured the wrist view and the operator stopped before descent. Exclude this trial from lift labels.

### Left PET observation at raised wrist height (82RYoI)

A supervised diagnostic uses a staged plastic-only plan with
`review_wrist_center`, `wrist_only` and `trace_left_view` set to true.
The extra trace is disabled by default. It is limited to the measured rim
at (69, 368.5) px and the surveyed XY (140.56, 156.19) mm. Do not reuse
these coordinates for a new placement. The wrist-only branch never closes.

One paired correction moved the wrist rim from (281, 198.5) to (322, 242.5)
against (319.5, 239.5). Wrist and overhead yaw differed by 0.075 degrees.
During the 15 open approach stops the two overhead body patches shifted
by at most 2.24 px. The wrist rim was clipped by stop 8 and absent by
stop 11. These are sampled waypoints, not continuous frame indices.
The reverse path ended at [89,150,0,0,90,30]. This is an observation
trial only. The high view establishes bearing but cannot verify both
fingertips at contact. Keep the grasp calibration and closure checks.
