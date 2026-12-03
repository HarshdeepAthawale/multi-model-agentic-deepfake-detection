"""Keeps the SQLite database alive across Streamlit restarts by snapshotting it to Cloudflare R2.

Streamlit Community Cloud wipes local files whenever the app restarts or sleeps. This class
  * restores the latest snapshot from the sentinel-db-backup Worker at startup, and
  * uploads a fresh snapshot a few seconds after every database write (debounced).

If the Worker cannot be reached at startup, uploads stay disabled so an empty database can never
overwrite a good snapshot.
"""
import gzip
import sqlite3
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


class Persister:
    def __init__(self, db_path: Path, url: str = None, token: str = None, delay: float = 15.0):
        self.db_path = Path(db_path)
        self.url = (url or "").rstrip("/")
        self.token = token or ""
        self.delay = delay
        self.configured = bool(self.url and self.token)
        self.uploads_enabled = False
        self.status = "not configured: data is lost when the app restarts" if not self.configured else "starting"
        self.last_snapshot = None
        self._dirty = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------- restore
    def _request(self, method: str, data: bytes = None, timeout: int = 60):
        req = urllib.request.Request(f"{self.url}/snapshot", data=data, method=method,
                                     headers={"Authorization": f"Bearer {self.token}"})
        return urllib.request.urlopen(req, timeout=timeout)

    def restore(self):
        if not self.configured:
            return
        for attempt in range(3):
            try:
                with self._request("GET") as resp:
                    blob = gzip.decompress(resp.read())
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                self.db_path.write_bytes(blob)
                self.uploads_enabled = True
                self.status = "restored the latest snapshot from Cloudflare R2"
                return
            except urllib.error.HTTPError as e:
                if e.code == 404:  # first run: nothing stored yet
                    self.uploads_enabled = True
                    self.status = "no snapshot yet (first run), backups enabled"
                    return
                self.status = f"backup service answered HTTP {e.code}"
            except Exception as e:  # network, bad gzip, ...
                self.status = f"could not restore: {e}"
            time.sleep(2)
        self.status += " (uploads disabled to protect the stored snapshot)"

    # ------------------------------------------------------------- upload
    def request_backup(self):
        """Debounced: many quick writes lead to a single upload."""
        if not (self.configured and self.uploads_enabled):
            return
        with self._lock:
            if self._dirty:
                return
            self._dirty = True
        threading.Timer(self.delay, self._upload).start()

    def _upload(self):
        with self._lock:
            self._dirty = False
        try:
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / "snapshot.db"
                src, dst = sqlite3.connect(self.db_path), sqlite3.connect(copy)
                src.backup(dst)  # consistent copy even while other sessions write
                src.close()
                dst.close()
                payload = gzip.compress(copy.read_bytes(), compresslevel=6)
            with self._request("PUT", payload, timeout=120) as resp:
                ok = resp.status == 200
            self.last_snapshot = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
            self.status = f"snapshot saved to Cloudflare R2 ({len(payload) / 1024:.0f} KB)" if ok else "upload failed"
        except Exception as e:
            self.status = f"snapshot upload failed: {e}"
