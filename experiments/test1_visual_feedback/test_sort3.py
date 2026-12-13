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
