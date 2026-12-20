"""Start the local browser workstation; never exposes a public listener."""
import argparse
import hmac
import json
import math
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
from urllib.parse import unquote, urlsplit
from .browser_launch import open_default_browser
from .runtime import Workstation

ROOT = Path(__file__).resolve().parent
EDITOR = ROOT.parent / 'single_molecule_prediction' / 'web' / 'vendor' / 'ketcher' / 'standalone'
PROJECT = ROOT.parents[1]


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


class Server(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, port, runtime):
        self.runtime = runtime
        self.token = secrets.token_urlsafe(32)
        super().__init__(('127.0.0.1', port), Handler)


class Handler(BaseHTTPRequestHandler):
    def _origin(self):
        return f'http://127.0.0.1:{self.server.server_port}'

    def _authorize(self, api=False, post=False):
        if self.headers.get('Host') != self._origin()[7:]:
            raise PermissionError('Unrecognized Host')
        origin = self.headers.get('Origin')
        if (origin and origin != self._origin()) or (post and origin != self._origin()):
            raise PermissionError('Same-origin requests only')
        if self.headers.get('Sec-Fetch-Site') == 'cross-site':
            raise PermissionError('Cross-site requests denied')
        if api and not hmac.compare_digest(self.headers.get('X-Workstation-Token', ''), self.server.token):
            raise PermissionError('Invalid local launch authorization')

    def _send(self, code, data, content_type='application/json; charset=utf-8'):
        if not isinstance(data, bytes):
            data = json.dumps(json_safe(data), ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; worker-src 'self' blob:; frame-src 'self'; frame-ancestors 'self'; base-uri 'self'; object-src 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
            raise ValueError('JSON request required')
        if self.headers.get('Transfer-Encoding'):
            raise ValueError('Chunked requests are not accepted')
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= 1024 * 1024:
            raise ValueError('Request body outside allowed size')
        value = json.loads(self.rfile.read(length))
        if not isinstance(value, dict):
            raise ValueError('JSON object required')
        return value

    def do_GET(self):
        try:
            path = urlsplit(self.path).path
            self._authorize(api=path.startswith('/api/'))
            if path == '/api/state':
                self._send(200, self.server.runtime.state())
                return
            if path == '/':
                page = (ROOT / 'index.html').read_text(encoding='utf-8')
                self._send(200, page.replace('__TOKEN__', self.server.token).encode('utf-8'), 'text/html; charset=utf-8')
                return
            roots = {'/editor/': EDITOR, '/assets/': ROOT / 'assets'}
            fixed = {'/app.js': ROOT / 'app.js', '/style.css': ROOT / 'style.css',
                     '/vendor/3Dmol-min.js': PROJECT / 'vendor' / '3Dmol-min.js'}
            file = fixed.get(path)
            if file is None:
                for prefix, root in roots.items():
                    if path.startswith(prefix):
                        candidate = (root / unquote(path[len(prefix):])).resolve()
                        if not candidate.is_relative_to(root.resolve()):
                            raise PermissionError('Path outside static assets')
                        file = candidate
                        break
            if file is None or not file.is_file():
                self._send(404, {'error': 'Not found'})
                return
            self._send(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or 'application/octet-stream')
        except PermissionError as exc:
            self._send(403, {'error': str(exc)})
        except Exception:
            self._send(500, {'error': 'Local resource could not be loaded'})

    def do_POST(self):
        try:
            self._authorize(api=True, post=True)
            if not self.path.startswith('/api/') or '?' in self.path:
                raise ValueError('Unknown endpoint')
            payload = self._body()
            operation = self.path[5:]
            if operation == 'preview':
                result = self.server.runtime.preview(payload.get('kind'))
            elif operation == 'structure':
                from rdkit import Chem
                from rdkit.Chem.Draw import rdMolDraw2D
                smiles = payload.get('smiles', '')
                if not isinstance(smiles, str) or len(smiles) > 10000:
                    raise ValueError('Invalid SMILES')
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None:
                    raise ValueError('Invalid molecule')
                draw = rdMolDraw2D.MolDraw2DSVG(600, 300)
                draw.drawOptions().padding = 0.12
                rdMolDraw2D.PrepareAndDrawMolecule(draw, molecule)
                draw.FinishDrawing()
                result = {'svg': draw.GetDrawingText()}
            else:
                result = self.server.runtime.start(operation, payload)
            self._send(200, result)
        except PermissionError as exc:
            self._send(403, {'error': str(exc)})
        except (ValueError, RuntimeError) as exc:
            self._send(400, {'error': str(exc)})
        except Exception:
            self._send(500, {'error': 'Local request failed; no automatic retry'})

    def log_message(self, *args):
        pass


def main():
    from .workspace_scope import workspace_scope
    test_workspace = workspace_scope() == 'test'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767 if test_workspace else 8766, help='Loopback port (default: 8766; test workspace: 8767)')
    parser.add_argument('--no-open', action='store_true', help='Do not open a browser automatically')
    parser.add_argument('--check', action='store_true', help='Check browser assets without loading models or state')
    args = parser.parse_args()
    if args.check:
        for file in (ROOT / 'index.html', ROOT / 'app.js', ROOT / 'style.css', EDITOR / 'index.html', PROJECT / 'vendor' / '3Dmol-min.js'):
            if not file.is_file():
                raise FileNotFoundError(file)
        print('[PASS] Browser assets available')
        return
    runtime = Workstation()
    try:
        with Server(args.port, runtime) as server:
            url = f'http://127.0.0.1:{server.server_port}/'
            print(f'Browser workstation: {url}', flush=True)
            if test_workspace:
                print('TEST WORKSPACE: promotion and model outputs belong to this copy only.', flush=True)
            if not args.no_open:
                if not open_default_browser(url):
                    print('Automatic browser opening unavailable; open the URL above manually.', flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        runtime.close()


if __name__ == '__main__':
    main()
