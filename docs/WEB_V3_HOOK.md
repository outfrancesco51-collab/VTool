# Hook API v3 into `web.py`

In the `BaseHTTPRequestHandler` subclass, at the start of `do_GET` / `do_POST`:

```python
from vtool.api_v3 import handle_v3

def do_GET(self):
    parsed = urlparse(self.path)
    if handle_v3(self, "GET", parsed.path):
        return
    # ... existing routes

def do_POST(self):
    parsed = urlparse(self.path)
    if handle_v3(self, "POST", parsed.path):
        return
    # ... existing routes

def do_OPTIONS(self):
    if handle_v3(self, "OPTIONS", urlparse(self.path).path):
        return
```

Health for Electron prefers `/api/v3/health` with fallback to `/api/health`.
