"""Tests for the names of an LLM. A small server on this computer takes the place of the real service."""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import requests

from clusttext import LLM
from clusttext.llm import _complete_endpoint, _is_local, _parse_name
from clusttext.tests.conftest import TOPIC_WORDS


@pytest.fixture
def server():
    """Return a server that names the topic of the documents, and stores the requests that it receives."""
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            httpd.received.append((self.path, dict(self.headers), None))
            self._send(200 if self.path in httpd.models else 404, httpd.models.get(self.path, {'error': 'not found'}))

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            httpd.received.append((self.path, dict(self.headers), data))
            prompt = data['messages'][-1]['content']
            topic = max(TOPIC_WORDS, key=lambda topic: sum(prompt.count(word) for word in TOPIC_WORDS[topic]))
            answer = httpd.answer or '<think>Is it {"category": "music"}?</think>\n' + json.dumps({'category': topic})
            self._send(httpd.status, {'choices': [{'message': {'content': answer}}]})

        def log_message(self, *args):
            pass

    httpd = HTTPServer(('127.0.0.1', 0), Handler)
    httpd.received, httpd.answer, httpd.status = [], None, 200
    httpd.models = {'/v1/models': {'data': [{'id': 'text-embedding-small'}, {'id': 'big:cloud'}, {'id': 'llama'}]}}
    httpd.url = f'http://127.0.0.1:{httpd.server_port}'
    thread = threading.Thread(target=httpd.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def test_clusters_are_named(server, model, data):
    before = model.results['categories'].tolist()
    names = model.set_categories('llm', endpoint=server.url, n_docs=2, n_chars=100)
    assert model.results['categories_llm'].tolist() == data[1]
    assert model.results['categories'].tolist() == before
    assert sorted(names.values()) == sorted(TOPIC_WORDS)

    chats = [body for path, _, body in server.received if path == '/v1/chat/completions']
    assert len(chats) == 3
    assert {body['model'] for body in chats} == {'llama'}
    prompt = chats[-1]['messages'][-1]['content']
    documents = [part.split('\n</document>')[0] for part in prompt.split('<document>\n')[1:]]
    assert [len(document) for document in documents] == [100, 100]
    assert names[0] in prompt and names[1] in prompt.split('Names of other groups')[1]


def test_unusable_and_equal_names(server, model):
    keywords = model.set_categories('keywords')
    server.answer = 'I am sorry, but I can not find a name for this group of documents at this moment.'
    assert model.set_categories('llm', endpoint=server.url) == keywords
    server.answer = '{"category": "same"}'
    assert list(model.set_categories('llm', endpoint=server.url).values()) == ['same', 'same (2)', 'same (3)']


def test_use_names_of_llm(server, model, data):
    names = model.set_categories('llm', endpoint=server.url)
    model.set_categories(names)
    assert model.results['categories'].tolist() == data[1]
    # Other names do not change those of the LLM, but new clusters do not have a name yet
    model.set_categories('keywords')
    assert model.results['categories_llm'].tolist() == data[1]
    model.cluster(cluster='kmeans')
    assert 'categories_llm' not in model.results


def test_noise_is_not_named(server, model):
    model.results['labels'][:10] = -1
    assert model.set_categories('llm', endpoint=server.url)[-1] == 'noise'
    assert len([path for path, _, _ in server.received if path.endswith('completions')]) == 2


def test_errors_keep_the_categories(server, model):
    before = model.results['categories'].tolist()
    server.status = 401
    with pytest.raises(RuntimeError, match='401.*password'):
        model.set_categories('llm', endpoint=server.url, password='wrong')
    with pytest.raises(requests.ConnectionError, match='Is the server running'):
        model.set_categories('llm', endpoint='http://127.0.0.1:9')
    with pytest.raises(TypeError):
        model.set_categories('keywords', password='secret')
    assert model.results['categories'].tolist() == before
    assert 'categories_llm' not in model.results


def test_login(server, tmp_path, monkeypatch):
    # A login in the .netrc file should not replace the login that is given
    (tmp_path / 'netrc').write_text('machine 127.0.0.1 login other password other')
    monkeypatch.setenv('NETRC', str(tmp_path / 'netrc'))

    def get_headers(**kwargs):
        LLM(server.url, model='llama', **kwargs).prompt('Hello')
        return server.received[-1][1]

    assert 'Authorization' not in get_headers()
    assert get_headers(password='key')['Authorization'] == 'Bearer key'
    assert get_headers(username='me', password='pw')['Authorization'] == 'Basic ' + base64.b64encode(b'me:pw').decode()
    assert get_headers(headers={'api-key': 'abc'})['api-key'] == 'abc'
    with pytest.raises(ValueError):
        LLM(username='me')


def test_params(server):
    LLM(server.url, model='llama', params={'temperature': 0}).prompt('Hello')
    assert server.received[-1][2] == {'model': 'llama', 'messages': [{'role': 'user', 'content': 'Hello'}], 'temperature': 0}


def test_available_models(server, monkeypatch):
    assert LLM(server.url).get_available_models() == ['big:cloud', 'llama']
    server.models['/api/v1/models'] = {'models': [
        {'type': 'llm', 'key': 'large', 'loaded_instances': []},
        {'type': 'embedding', 'key': 'nomic', 'loaded_instances': [{}]},
        {'type': 'llm', 'key': 'loaded', 'loaded_instances': [{}]}]}
    assert LLM(server.url).get_available_models() == ['loaded', 'large']

    monkeypatch.setattr('clusttext.llm._is_local', lambda endpoint: False)
    with pytest.raises(ValueError, match="Specify the parameter .model.*'large'"):
        LLM(server.url).prompt('Hello')


def test_endpoint():
    expected = 'http://localhost:1234/v1/chat/completions'
    for endpoint in ('http://localhost:1234', 'http://localhost:1234/v1/', expected):
        assert _complete_endpoint(endpoint) == expected
    with pytest.raises(ValueError):
        LLM('localhost:1234')
    assert _is_local(expected) and _is_local('http://192.168.1.5:1234') and _is_local('http://[::1]:1234')
    assert not _is_local('https://api.openai.com/v1') and not _is_local('http://8.8.8.8')


@pytest.mark.parametrize('answer, name', [
    ('```json\n{"category": "Space travel"}\n```', 'Space travel'),
    ('{"category": "Caf\\u00e9 \\"X\\""}', 'Café "X"'),
    ('**Category: Space travel**\n\nThe documents are about...', 'Space travel'),
    ('"Space travel".', 'Space travel'),
    ('{"category": ""}', ''),
    ('', ''),
])
def test_parse_name(answer, name):
    assert _parse_name(answer) == name
