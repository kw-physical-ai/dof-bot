from unittest import TestCase
from unittest.mock import patch, call
import socket
import threading
import time

from web_review import Control


class WebTests(TestCase):
    def setUp(self):
        self.control=Control()
        self.control.last_view=self.control.last_pair=time.monotonic()
        self.start=dict(action='run',generation=self.control.generation)

    def test_cancel_during_automatic_preflight(self):
        self.control.running=True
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

    def test_start_once(self):
        with patch('web_review.threading.Thread') as t:
            self.control.action(self.start)
            with self.assertRaises(ValueError):
                self.control.action(self.start)
            t.return_value.start.assert_called_once()
        with patch.object(self.control,'stage',return_value=(True,'')) as stage:
            self.control.run()
            self.assertEqual(stage.call_args_list,[call('home'),call('run')])
        self.assertFalse(self.control.running)
        self.assertNotIn('review',self.control.state())
        with self.assertRaises(ValueError):
            self.control.action(self.start)

    def test_no_legacy_actions(self):
        for a in ['approve','adjust','return','pair','plastic','home','wrist','check']:
            with self.assertRaises(ValueError):
                self.control.action(dict(self.start,action=a))
        with self.assertRaises(ValueError):
            self.control.action(dict(self.start,single=False))

    def test_stale_pair_or_view(self):
        for field in ['last_view','last_pair']:
            with patch.object(self.control,field,0):
                with self.assertRaises(ValueError):
                    self.control.action(self.start)

    def test_stop_prevents_second_stage(self):
        self.control.running=True
        def halt(mode):
            self.control.action(dict(action='stop'))
            return True,''
        with patch('web_review.threading.Thread') as t, patch.object(self.control,'stage',side_effect=halt) as stage:
            self.control.run()
            stage.assert_called_once_with('home')
            t.return_value.start.assert_called_once()
        self.assertFalse(self.control.running)
        self.assertTrue(self.control.cancelled)

    def test_failed_home_never_starts_run(self):
        self.control.running=True
        with patch.object(self.control,'stage',return_value=(False,'blocked')) as stage:
            self.control.run()
            stage.assert_called_once_with('home')
            self.assertEqual(self.control.message,'blocked')
