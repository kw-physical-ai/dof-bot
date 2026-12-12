# DOFBOT Test1 visual feedback

This experiment adds supervised camera checks to the Test1 Raspberry Pi sorting runner. It uses the Test1 field bundle for camera calibration, board geometry, servo access and the motion launcher.

- The overhead and wrist cameras each record every decoded frame. Review gates log the exact saved frame number from each camera.
- The reviewer checks the object and fingers before closing, confirms the object follows the lift, and reviews alignment again before opening. Corrections use checked moves and a fresh frame before the next decision.
- The paper trial uses a straight Cartesian descent and checks clearance through full jaw closure. The bottle trial turns the wrist to try grasping the outside of the neck.
- An object counts as placed when its first contact with the board is inside the designated color pad. A frame showing the final position is supporting evidence.

## Run with a field bundle

Copy `rule_sort.py` into the Test1 trial folder containing that trial's input image and plan. Generate a fresh plan with the field bundle's calibration and surveyed scene. Use the field bundle's `test1.py run --rule-plan` launcher and its locally verified runtime release. The runner expects the existing Test1 Python modules beside the verified Pi runtime. The `plan` command calculates a route and hover targets without sending motor commands.

The runner pauses at review gates. The review event gives the expected response filename. The reviewer writes a JSON decision containing `action` and `reason`. Valid actions are `proceed`, `adjust`, and `stop`. A preclose correction also requires `fingers` and `pickup` image coordinates. A correction before release requires `contact_pixel`, the estimated first contact location in the overhead image. Save the decision through a temporary file and rename it into place.

`review_frames.py` extracts the indexed overhead frames around release from a local copy of a trial. The paired wrist stream is recorded in the trial's `wrist` subfolder.

## Evaluate offline

Keep field recordings under `learning/raw` and review labels in `learning/reviewed.json`. Each label contains the relative result folder, lift JPEG filename, whether the object lifted, and whether the first contact was inside the destination. Use JSON `null` for an unconfirmed placement. Run `prepare_grasp_data.py` before `train_visual_lift.py`. The latter evaluates paper lifts with entire trial groups held out.

The latest offline paper evaluation covered 14 examples across 12 trial groups. The image model got 8 right and the jaw-resistance rule got 14 right on this dataset. The field runner still requires a visual lift decision. Raw recordings and field configuration stay in the field bundle.
