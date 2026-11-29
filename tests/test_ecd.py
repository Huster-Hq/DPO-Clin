import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import numpy as np

from dpo_clin.cli import main
from dpo_clin.matching import Entity, match_entities


class EntityMatchingTests(unittest.TestCase):
    def test_threshold_applies_before_global_assignment(self):
        predicted = [Entity("opacity", "ABNORMALITY", "Present"),
                     Entity("effusion", "DISEASE", "Present"),
                     Entity("pneumothorax", "DISEASE", "Present")]
        gt = [Entity("pleural effusion", "DISEASE", "Present"),
              Entity("lung opacity", "NON-ABNORMALITY", "Absent"),
              Entity("edema", "DISEASE", "Present")]
        similarities = np.array([[0.9, 0.61, 0.0], [0.62, 0.39, 0.0], [0.4, 0.0, 0.0]])
        sets = match_entities(predicted, gt, similarities, 0.4)
        self.assertEqual([match["prediction"]["text"] for match in sets["CM"]], ["effusion"])
        self.assertEqual([match["prediction"]["text"] for match in sets["FA"]], ["opacity"])
        self.assertEqual([entity["text"] for entity in sets["ME"]], ["edema"])
        self.assertEqual([entity["text"] for entity in sets["EE"]], ["pneumothorax"])

    def test_empty_prediction_leaves_reference_unmatched(self):
        gt = [Entity("effusion", "NON-DISEASE", "Absent")]
        sets = match_entities([], gt, np.empty((0, 1)), 0.4)
        self.assertEqual(sets["ME"][0]["assertion"], "Absent")
        self.assertFalse(sets["CM"] or sets["FA"] or sets["EE"])


class RewriteTests(unittest.TestCase):
    def test_chat_completions_contract_and_resume(self):
        requests = []
        failures = {2}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers["Authorization"], payload))
                if len(requests) in failures:
                    self.send_error(400)
                    return
                body = json.dumps({
                    "id": "synthetic-completion",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "synthetic-model",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {
                        "role": "assistant", "content": "No pleural effusion.",
                    }}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                root = Path(tmp)
                diagnosis, config, output = (root / name for name in ("ecd.json", "api.json", "out.jsonl"))
                cases = [{"case_id": f"synthetic-{i}", "prediction": "There is pleural effusion.",
                          "gt": "No pleural effusion.", "ecd": {key: [] for key in ("CM", "FA", "ME", "EE")}}
                         for i in range(2)]
                diagnosis.write_text(json.dumps({"cases": cases}), encoding="utf-8")
                config.write_text(json.dumps({"base_url": f"http://127.0.0.1:{server.server_port}/v1",
                                              "model": "synthetic-model", "api_key": "synthetic-key"}),
                                  encoding="utf-8")
                argv = ["rewrite", "--diagnosis", str(diagnosis), "--config", str(config), "--output", str(output)]
                with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"}):
                    self.assertEqual(main(argv), 1)
                    self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 1)
                    self.assertEqual(main([*argv, "--resume"]), 0)
            finally:
                server.shutdown()
                thread.join()

            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["case_id"] for row in rows], ["synthetic-0", "synthetic-1"])
            self.assertEqual([row["rewritten_gt"] for row in rows], ["No pleural effusion."] * 2)
            self.assertEqual(len(requests), 3)
            path, authorization, request = requests[0]
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(authorization, "Bearer synthetic-key")
            self.assertEqual(request["model"], "synthetic-model")
            prompt_data = json.loads(request["messages"][1]["content"])
            self.assertEqual(prompt_data, {field: cases[0][field] for field in ("prediction", "gt", "ecd")})
