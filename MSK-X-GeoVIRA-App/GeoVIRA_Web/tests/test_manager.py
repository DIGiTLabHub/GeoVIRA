"""Isolated lifecycle tests. Never start a real server."""
import unittest
from unittest.mock import patch

from flask import Flask

import model_manager as mm


class ManagerTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        mm.register_models(app)
        self.manager = app.extensions["local_models"]
        self.client = app.test_client()
        self.headers = {"Origin": "http://localhost", "X-GeoVIRA":"workbench"}
        self.probe = self.enterContext(patch.object(mm,"probe",return_value="off"))
        self.enterContext(patch.object(mm,"command",return_value=["test"]))
        self.spawn = self.enterContext(patch.object(mm.subprocess,"Popen"))
        self.spawn.return_value.poll.return_value = None
        self.conn = self.enterContext(patch.object(mm.http.client,"HTTPConnection"))
        self.response = self.conn.return_value.getresponse.return_value
        self.response.status = 200
        self.response.__iter__.return_value = [b"data: {}\n", b"\n", b"data: [DONE]\n"]

    def post(self,action,key="med",**data):
        return self.client.post("/api/models",headers=self.headers,json=dict(action=action,key=key,**data))

    def test_origin_and_allowlist(self):
        self.assertEqual(self.client.post("/api/models",json={"action":"start","key":"med"}).status_code,403)
        self.assertEqual(self.post("start","unknown").status_code,400)
        self.headers["Origin"]="http://elsewhere"
        self.assertEqual(self.post("start").status_code,403)
        self.spawn.assert_not_called()

    def test_manual_switch_and_stop(self):
        self.post("mode",automatic=False)
        self.assertIn(b"Manual mode", self.post("chat", messages=[]).data)
        self.spawn.assert_not_called()
        self.post("start")
        self.post("start")
        self.assertEqual(self.spawn.call_count,1)
        self.post("start","qwen")
        self.assertEqual(self.spawn.call_count,2)
        self.assertEqual(self.spawn.return_value.terminate.call_count,1)
        self.assertEqual(self.post("stop","med").status_code,400)
        self.post("stop","qwen")
        self.assertIsNone(self.manager.child)

    def test_external_and_conflicting(self):
        self.probe.return_value = "ready"
        self.assertIn(b"[DONE]",self.post("chat",messages=[]).data)
        self.assertEqual(self.post("stop").status_code,400)
        self.probe.return_value = "conflict"
        self.assertEqual(self.post("start").status_code,409)
        self.assertIn(b"occupied",self.post("chat",messages=[]).data)
        self.spawn.assert_not_called()
        self.conn.assert_called_once()

    @patch.object(mm.time,"sleep")
    def test_auto_stream_exclusive_and_release(self, sleep):
        self.probe.side_effect = ["off","off","ready"]
        result = self.post("chat",messages=[])
        self.assertEqual(self.post("start","qwen").status_code,409)
        self.assertIn(b"[DONE]",result.data)
        self.spawn.return_value.terminate.assert_called_once()
        self.assertIsNone(self.manager.child)
        self.assertFalse(self.manager.lock.locked())

    def test_cancel_start_and_shutdown(self):
        result = self.post("chat",messages=[])
        result.close()
        self.spawn.return_value.terminate.assert_called_once()
        self.assertFalse(self.manager.lock.locked())
        self.post("start","openmed")
        self.manager.close()
        self.assertIsNone(self.manager.child)

    def test_truncated_stream(self):
        self.probe.return_value = "ready"
        self.response.__iter__.return_value = [b"data: {}\n\n"]
        result = self.post("chat",messages=[]).data
        self.assertIn(b"ended before completion",result)
        self.assertNotIn(b"[DONE]",result)
