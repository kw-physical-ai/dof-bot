# DOFBOT Test1 visual feedback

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

## Evaluate offline

Keep field recordings under `learning/raw` and review labels in `learning/reviewed.json`. Each label contains the relative result folder, lift JPEG filename, whether the object lifted, and whether the first contact was inside the destination. Use JSON `null` for an unconfirmed placement. Run `prepare_grasp_data.py` before `train_visual_lift.py`. The latter evaluates paper lifts with entire trial groups held out.

The latest offline paper evaluation covered 14 examples across 12 trial groups. The image model got 8 right and the jaw-resistance rule got 14 right on this dataset. The field runner still requires a visual lift decision. Raw recordings and field configuration stay in the field bundle.
