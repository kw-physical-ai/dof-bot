from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
import time
import cv2
import numpy as np

from web_review import Control,Pending


class WebTests(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        (self.path/'wrist').mkdir()
        _,raw=cv2.imencode('.jpg',np.zeros((480,640,3),dtype=np.uint8))
        for path in [self.path,self.path/'wrist']:
            (path/'view.jpg').write_bytes(raw.tobytes())
        (self.path/'frames.mjpeg').write_bytes(raw.tobytes()*2)
        (self.path/'frames.jsonl').write_text(''.join(
            json.dumps(dict(frame=i+1,bytes=len(raw),offset=i*len(raw)))+'\n' for i in range(2)))
        self.control=Control()
        self.control.running=True

    def test_cancel_during_automatic_preflight(self):
        import socket,threading
        self.control.single=True
        self.control.last_view=time.monotonic()
        a,b=socket.socketpair()
        with a,b:
            thread=threading.Thread(target=self.control.exchange,args=(a,),daemon=True)
            thread.start()
            for cancelled,expected in [(False,b'active\n'),(True,b'stop\n')]:
                self.control.cancelled=cancelled
                b.sendall(b'{"cycle_check":true}\n')
                self.assertEqual(b.recv(32),expected)
            b.shutdown(socket.SHUT_WR)
            thread.join(1)
            self.assertFalse(thread.is_alive())

    def prompt(self,phase='prestart',**fields):
        event=dict(frame='view.jpg',material='plastic',phase=phase,**fields)
        p=Pending(dict(event=event,folder=self.path,release=1,expires=time.monotonic()+50,
                       clicks=[],targets={},score='',wrist_only=False))
        self.control.pending=p
        return p

    def test_only_once_and_stale(self):
        p=self.prompt()
        cmd=dict(id=p.id,action='approve')
        self.control.action(cmd)
        self.assertIsNone(self.control.state()['review'])
        with self.assertRaises(ValueError):self.control.action(cmd)
        q=self.prompt()
        with self.assertRaises(ValueError):self.control.action(cmd)
        self.assertIsNone(q.answer)
        q.expires=0
        with self.assertRaises(ValueError):self.control.action(dict(cmd,id=q.id))
        self.assertIsNone(self.control.photo(q.id,'left'))

    def test_frame_specific(self):
        p=self.prompt('placement',contact_window=[1,2])
        for frame,points in [(0,[[12,20]]),(1,[]),(2,[[640,0]]),(2,[[10,-2]]),(True,[[1,1]])]:
            with self.assertRaises(ValueError):
                self.control.action(dict(action='approve',id=p.id,index=frame,points=points))
        self.control.action(dict(action='approve',id=p.id,index=2,points=[[11,23]]))
        self.assertEqual(p.answer['index'],2)

    def test_no_accidental_move(self):
        for phase in ['preclose','wrist_center']:
            p=self.prompt(phase)
            with self.assertRaises(ValueError):
                self.control.action(dict(action='approve',id=p.id,points=[[150,10]] if phase=='preclose' else []))
        p=self.prompt('preclose',return_only=True)
        with self.assertRaises(ValueError):self.control.action(dict(action='approve',id=p.id))
        self.control.action(dict(action='return',id=p.id))
        self.assertEqual(p.answer['key'],ord('r'))

    def test_stop_cancels_pending(self):
        p=self.prompt()
        with patch('web_review.threading.Thread') as thread:
            self.control.action(dict(action='stop'))
            thread.return_value.start.assert_called_once()
        self.assertTrue(p.ready.is_set())
        self.assertIsNone(p.answer)
        with self.assertRaises(ValueError):self.control.action(dict(action='approve',id=p.id))
