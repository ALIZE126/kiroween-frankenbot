import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from frankenbot.agent.config import ConfigError, load_config_file, resolve
from frankenbot.agent.llm_client import ChatClient


def test_selected_service_uses_its_own_credential_and_model(tmp_path, monkeypatch):
    config = tmp_path / "services.ini"
    config.write_text('''[services]
active = siliconflow
[service.siliconflow]
provider = openai-compatible
base_url = https://api.siliconflow.cn/v1
model = Qwen/Qwen3-VL-32B-Instruct
api_key_env = SILICONFLOW_API_KEY
[service.openai]
provider = openai-compatible
base_url = https://api.openai.com/v1
model = vision-model
api_key_env = OPENAI_API_KEY
''')
    monkeypatch.setenv("SILICONFLOW_API_KEY", "silicon-test")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    s = resolve(file_values=load_config_file(config))
    assert s["llm_api_key"] == "silicon-test"
    assert s["llm_model"] == "Qwen/Qwen3-VL-32B-Instruct"
    o = resolve(file_values=load_config_file(config, service="openai"))
    assert o["llm_api_key"] == "openai-test"
    monkeypatch.delenv("SILICONFLOW_API_KEY")
    with pytest.raises(ConfigError, match="SILICONFLOW_API_KEY"):
        resolve(file_values=load_config_file(config))


def test_invalid_service_is_not_silently_replaced(tmp_path):
    path = tmp_path / "services.ini"
    path.write_text("[services]\nactive=missing\n")
    with pytest.raises(ConfigError, match="missing"):
        load_config_file(path)


def test_real_http_adapter_sends_the_image_and_returns_response_text():
    recorded = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_POST(self):
            recorded.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": '{"decision":"finish"}'}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    image = "data:image/png;base64," + base64.b64encode(b"actual-test-image").decode()
    try:
        client = ChatClient(f"http://127.0.0.1:{server.server_port}/v1", "vision-model",
                            provider="openai-compatible", max_tokens=2048)
        result = client.chat([{"role": "user", "content": [{"type": "text", "text": "inspect"},
                              {"type": "image_url", "image_url": {"url": image}}]}])
        assert result.text == '{"decision":"finish"}'
        assert recorded[0]["messages"][0]["content"][1]["image_url"]["url"] == image
        assert recorded[0]["max_tokens"] == 2048
    finally:
        server.shutdown()
        server.server_close()


def test_bedrock_translation_preserves_system_text_image_and_response(monkeypatch):
    import boto3
    from botocore.stub import Stubber
    sdk = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="testing",
                       aws_secret_access_key="testing")
    monkeypatch.setattr(boto3.session.Session, "client", lambda *a, **kw: sdk)
    request = {"modelId": "test-model", "system": [{"text": "system prompt"}],
               "messages": [{"role": "user", "content": [{"text": "inspect"},
                              {"image": {"format": "png", "source": {"bytes": b"image"}}}]}],
               "inferenceConfig": {"maxTokens": 2048, "temperature": 0.0}}
    response = {"output": {"message": {"role": "assistant", "content": [{"text": '{"ok":true}'}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
                "metrics": {"latencyMs": 10}}
    with Stubber(sdk) as stub:
        stub.add_response("converse", response, request)
        client = ChatClient("", "test-model", provider="bedrock", region="us-east-1", max_tokens=2048)
        answer = client.chat([{"role": "system", "content": "system prompt"},
                              {"role": "user", "content": [{"type": "text", "text": "inspect"},
                               {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}}]}])
        assert answer.text == '{"ok":true}'
        stub.assert_no_pending_responses()
