import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from sort3 import contact_frames, decision


class ConsoleTests(TestCase):
    def test_no_implicit_approval(self):
        for e in [{"phase":"unknown"}, {"phase":"descent","return_only":True}]:
            self.assertIsNone(decision(e,ord("y"),[],None))
            self.assertEqual(decision(e,27,[],None)["action"],"stop")
        self.assertIsNone(decision({"phase":"prestart"},-1,[],None))
        self.assertIsNone(decision({"phase":"carry"},ord("r"),[],None))

    def test_placement_requires_click_in_window(self):
        e = {"phase":"placement","contact_window":[3,5]}
        for index, clicks in [(None,[[1,2]]),(2,[[1,2]]),(3,[]),(6,[[1,2]])]:
            self.assertIsNone(decision(e,ord("y"),clicks,index))
        reply = decision(e,ord("y"),[[50,70]],4)
        self.assertEqual(reply["first_contact_frame"],4)
        self.assertEqual(reply["contact_pixel"],[50,70])

    def test_wrist_and_preclose(self):
        e = {"phase":"wrist_center","frame":"one.jpg"}
        self.assertIsNone(decision(e,ord("y"),[],None))
        self.assertEqual(decision(e,ord("y"),[[420,240]],None)["action"],"adjust")
        e = {"phase":"preclose","material":"plastic"}
        self.assertIsNone(decision(e,ord("a"),[[20,40]],None))
        self.assertTrue(decision(e,ord("y"),[],None)["exterior_sides_confirmed"])
        self.assertTrue(decision(e,ord("r"),[],None)["clear_for_open_return"])

    def test_indexed_clip(self):
        with TemporaryDirectory() as tmp:
            index,video = Path(tmp)/"index",Path(tmp)/"video"
            video.write_bytes(b"abcdef")
            index.write_text("".join(json.dumps(dict(frame=i+1,offset=i*2,bytes=2))+"\n"
                                    for i in range(3)))
            self.assertEqual(list(contact_frames(index,video,[2,3])),[(2,b"cd"),(3,b"ef")])


class WristBoundaryTests(TestCase):
    def test_extended_band_is_observation_only(self):
        from unittest.mock import Mock
        from rule_sort import RuleRunner, Stop, HOME
        runner = Mock()
        runner.rig.read.return_value = HOME
        runner.goto.side_effect = RuntimeError("observation began")
        with self.assertRaises(Stop):
            RuleRunner.wrist_observation(runner, [69,368], [140.56,156.19], None)
        with self.assertRaises(Stop):
            RuleRunner.wrist_observation(runner, [69,368], [142,157], None, observation_only=True)
        runner.goto.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "observation began"):
            RuleRunner.wrist_observation(runner, [69,368], [140.56,156.19], None, observation_only=True)

    def test_wrist_only_returns_before_grasp(self):
        from unittest.mock import Mock, patch
        import rule_sort
        runner = Mock()
        runner.frame.return_value = (None,"before.jpg")
        spec = dict(wrist_only=True, review_wrist_center=True, objects={"plastic":[69,368]},
                    reviewed_pickup_xy={"plastic":[140.56,156.19]}, pads={"green":[22,390]})
        with patch("rule_sort.verify_pad"), patch("rule_sort.same_patch",return_value=True):
            rule_sort.execute(Mock(deadline=float("inf")), runner, None, ["plastic"], spec)
        runner.wrist_observation.assert_called_once_with([69,368],[140.56,156.19],None,observation_only=True,trace_left=False)
        runner.grasp.assert_not_called()

    def test_left_trace_rejects_unregistered_scene_or_closed_jaw(self):
        from unittest.mock import Mock
        from rule_sort import RuleRunner, Stop
        runner = Mock(jaw_authorized=False)
        for x, jaw in ((75,30),(69,45)):
            with self.assertRaises(Stop):
                RuleRunner.trace_left_hover(runner, [x,368], [140.56,156.19],
                                            [126,138,0,0,90,jaw], None)
        runner.goto.assert_not_called()


class BoardRegistrationTests(TestCase):
    def test_motion_and_missing_landmarks_stop(self):
        import cv2
        import numpy as np
        from rule_sort import board_offsets, check_board_offsets, Stop
        board = np.full((480,640,3),220,np.uint8)
        cv2.rectangle(board,(45,220),(90,280),(0,128,0),-1)
        cv2.rectangle(board,(510,225),(565,286),(0,0,180),-1)
        check_board_offsets(board_offsets(board,board))
        check_board_offsets(board_offsets(board,np.roll(board,2,axis=0)))
        for changed in (np.roll(board,-6,axis=0),np.zeros_like(board)):
            with self.assertRaises(Stop):
                check_board_offsets(board_offsets(board,changed))

    def test_moving_green_circuit_board_is_not_a_pad(self):
        import cv2
        import numpy as np
        from rule_sort import board_offsets, check_board_offsets, Stop
        board = np.full((480,640,3),220,np.uint8)
        cv2.rectangle(board,(4,355),(48,415),(0,128,0),-1)
        cv2.rectangle(board,(510,225),(565,286),(0,0,180),-1)
        def arm(image, x):
            view = image.copy()
            cv2.rectangle(view,(x,300),(x+100,450),(0,128,0),10)
            return view
        reference = arm(board,96)
        offsets = board_offsets(reference,arm(board,108))
        check_board_offsets(offsets)
        self.assertEqual(offsets["green"], [0,0])
        with self.assertRaises(Stop):
            check_board_offsets(board_offsets(reference,arm(np.roll(board,6,axis=0),96)))

    def test_midstroke_clearance_veto(self):
        from unittest.mock import Mock
        from rule_sort import RuleRunner, Stop
        runner = Mock(active_grasp="vinyl")
        runner.rig.read.return_value = [49,74,8,31,124,39]
        runner.frame.return_value = (None,"review.jpg")
        runner.visual_gate.return_value = {"action":"proceed"}
        runner.finger_gap.side_effect = lambda q: 4 if q[5] == 160 else 8
        with self.assertRaisesRegex(Stop,"jaw stroke"):
            RuleRunner.confirm_close(runner,[49,74,8,31,124,160])
        runner.write.assert_not_called()


class PairedFrameTests(TestCase):
    def test_verify_both_frames_before_saving(self):
        import cv2
        import numpy as np
        from unittest.mock import patch
        from sort3 import download_pair
        a,b = [cv2.imencode('.jpg',np.full((480,640,3),i,np.uint8))[1].tobytes()
               for i in (30,200)]
        wire = f"{len(a)}\n{len(b)}\n".encode()+a+b
        with TemporaryDirectory() as tmp, patch("sort3.remote") as remote:
            root=Path(tmp)
            (root/"wrist").mkdir()
            for bad in (wire[:-1], wire+b'X', b'1\n1\nab'):
                remote.return_value=bad
                with self.assertRaises(ValueError):
                    download_pair('run',root,'pair.jpg')
                self.assertFalse((root/'pair.jpg').exists())
            remote.return_value=wire
            download_pair('run',root,'pair.jpg')
            self.assertEqual((root/'pair.jpg').read_bytes(),a)
            self.assertEqual((root/'wrist/pair.jpg').read_bytes(),b)

    def test_refresh_reuses_only_the_current_grip_score(self):
        from unittest.mock import patch
        from sort3 import supervise
        events=[]
        for i in range(2):
            for kind in ['grip','visual_review','visual_review']:
                name=f'{len(events)}.jpg'
                events.append(json.dumps(dict(event=kind,frame=name,phase='lift',
                                              response='review-'+name+'.json')))
        with TemporaryDirectory() as tmp, patch('sort3.download_pair') as pairs, \
             patch('sort3.score_lift',return_value=dict(score=.4,verdict='lift')) as score, \
             patch('sort3.motion_score',return_value='motion'), patch('sort3.remote'), \
             patch('sort3.review',return_value={'action':'stop'}) as review:
            root=Path(tmp)
            (root/'plan.json').write_text('{}')
            with patch.dict('os.environ', FIELD=tmp):
                supervise(['Pi trial: /home/pi/test1-work-runtime/rule-sort.test',*events], root,None)
            self.assertEqual(pairs.call_count,6)
            self.assertEqual(score.call_count,2)
            self.assertEqual(review.call_count,4)


class TrialConnectionTests(TestCase):
    def test_ssh_reuse_is_scoped_to_trial_and_cleans_up_after_failure(self):
        import sort3
        from unittest.mock import patch
        with patch.dict(sort3.os.environ, PI="unit", KEY_ALIAS="test"), patch.object(sort3.sp,"check_output") as call:
            with self.assertRaisesRegex(ValueError, "failed"):
                with sort3.review_connection():
                    sort3.remote("true")
                    self.assertIn("-oControlMaster=auto", call.call_args.args[0])
                    raise ValueError("failed")
            self.assertIsNone(sort3._review_socket)
            sort3.remote("true")
            self.assertNotIn("-oControlMaster=auto", call.call_args.args[0])


class OrderTests(TestCase):
    def test_sequence_even_if_plastic_is_nearest(self):
        from rule_sort import route, fixed_order, Stop
        points = dict(plastic=(1,0), vinyl=(2,0), paper=(5,0))
        pads = dict(plastic=(0,0), vinyl=(3,0), paper=(6,0))
        self.assertEqual(route((0,0), points, pads), [
            dict(order=["paper","vinyl","plastic"], distance_mm=14.0)])
        self.assertEqual(fixed_order(["plastic","vinyl"]), ["vinyl","plastic"])
        self.assertEqual(fixed_order(["paper"]), ["paper"])
        for bad in (["paper","paper"], ["unknown"]):
            with self.assertRaises(Stop):
                fixed_order(bad)

    def test_reject_old_shortest_plan_before_rig(self):
        from unittest.mock import patch, Mock
        from rule_sort import run, Stop
        with patch("rule_sort.load", return_value={"routes":[{"order":["plastic","vinyl","paper"]}]}):
            with self.assertRaisesRegex(Stop,"Stale plan"):
                run(Mock())

    def test_blue_descent_checks_bottle_before_motion(self):
        import numpy as np
        from unittest.mock import patch
        from sim.blue_clearance import blue_interference
        plan = dict(routes=[dict(order=["paper","vinyl","plastic"])],
                    objects=dict(plastic=[226,226]), camera_override={})
        for yaw_right in (False, True):
            plan["blue_right"] = yaw_right
            for y, expected in ((0, "arm5_Link"), (160, None), (-160, None)):
                with patch("sim.blue_clearance.camera_point",
                           side_effect=lambda pixel,z,cam: np.array([223,y,z])):
                    self.assertEqual(blue_interference(plan), expected)


class OfflineUpgradeTests(TestCase):
    def test_dual_camera_disagreement(self):
        from grasp73 import combine
        for m in ('plastic','vinyl'):
            self.assertEqual(combine(m,.8,.5,15),'lift')
            self.assertEqual(combine(m,-.5,-.3,20),'miss')
            for x,y,n in ((.8,-.4,30),(.2,.1,30),(.6,.7,7),(.01,.4,20),(float('nan'),.8,20)):
                self.assertEqual(combine(m,x,y,n),'review')

    def test_bias_requires_similar_independent_trials(self):
        from grasp73 import residual
        pose=[92,55,58,12,103,30]
        sample=pose[:5]+[-1,1,0,0,-1]
        trials={'one':[sample]*10,'two':[sample]}
        self.assertIsNone(residual(trials,pose))
        trials['three']=[sample]
        self.assertEqual(residual(trials,pose).tolist(),sample[5:])
        self.assertIsNone(residual(trials,[105,*pose[1:]]))
        self.assertIsNone(residual(trials,pose[:5]+[147]))

    def test_prediction_is_never_approval(self):
        from sort3 import display_lift
        with TemporaryDirectory() as tmp:
            e = dict(phase='lift',material='plastic',frame='x.jpg')
            r = dict(material='plastic',material_check=.4,score=-.3,verdict='review',
                     motion_enabled=False,requires_review=True)
            display_lift(Path(tmp),r,e,(.8,18))
            row = json.loads((Path(tmp)/'predictions.jsonl').read_text())
            self.assertEqual(row['advisory'],'lift')
            self.assertFalse(row['motion_enabled'])
            self.assertTrue(row['requires_review'])
            self.assertIsNone(decision(e,-1,[],None))

    def test_startup_reports_all_faults_without_motion(self):
        from sort3 import startup_issues
        faults = startup_issues("",1,"RuntimeError: Servo 3 angle unavailable",False)
        self.assertEqual(len(faults),3)
        self.assertIn("3번",faults[1])
        self.assertFalse(startup_issues("0 : ov5647",1,"[90,150,0,0,90,30]",True))
        for q in ("[]","[1,2,3,4,5,null]","", "null","true"):
            self.assertTrue(startup_issues("0 : ov5647",1,q,True))
        self.assertTrue(startup_issues("0 : ov5647",2,"[90,150,0,0,90,30]",True))

    def test_missing_pi_never_launches_motion(self):
        from unittest.mock import patch
        import os, subprocess, sys, types
        import sort3
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = dict(PI='pi@example.invalid', KEY_ALIAS='test', RELEASE='1'*16)
            (root/'sort3-local.json').write_text(json.dumps(settings))
            client = types.SimpleNamespace(
                CONFIG=root/'config.json', SSH_OPTS=[],
                DEFAULTS=dict(pi_host=settings['PI'],pi_runtime_root='/home/pi/test1-work-runtime'))
            with patch.dict(os.environ, FIELD=tmp,DATA=tmp,BUNDLE=tmp), \
                 patch.dict(sys.modules, test1=client), patch.object(sys, 'path', sys.path.copy()), \
                 patch.object(sys,'argv',['sort3.py','run']), patch('sort3.launch') as launch, \
                 patch('sort3.remote', side_effect=subprocess.TimeoutExpired('ssh',1)):
                with self.assertRaisesRegex(SystemExit,'Pi 연결'):
                    sort3.main()
                launch.assert_not_called()


class PreviewTests(TestCase):
    def test_blue_alternative(self):
        from unittest.mock import patch
        from sim.blue_clearance import choose_blue
        original={"objects":{"plastic":[200,200]}}
        for outcomes,expected in [([None],original),(["link",None],dict(original,blue_right=True)),(["link","link"],None)]:
            with patch("sim.blue_clearance.blue_interference",side_effect=outcomes) as check:
                selected,blocked=choose_blue(original)
                self.assertEqual(selected,expected)
                self.assertEqual(check.call_count,len(outcomes))
                self.assertNotIn("blue_right",original)
                if len(outcomes)>1:
                    self.assertTrue(check.call_args.args[0]['blue_right'])

    def test_off_board_texture_and_partial_scene(self):
        from scene_pickups import board_support
        import numpy as np
        scene=np.zeros((240,320),np.float32)
        scene[:,0:220]=185
        scene[100:135,230:285]=210
        mask=board_support(scene)
        self.assertFalse(mask[112,252])
        self.assertTrue(mask[112,152])
        self.assertFalse(board_support(np.zeros_like(scene)).any())
