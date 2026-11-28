"""Uji asap: tiap halaman dijalankan tanpa browser dan tidak boleh memunculkan galat."""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
gagal = 0
for f in [APP / "Home.py", *sorted((APP / "pages").glob("*.py"))]:
    at = AppTest.from_file(str(f), default_timeout=60).run()
    salah = [e.value for e in at.exception] + [e.value for e in at.error]
    gagal += bool(salah)
    print("GAGAL" if salah else "OK", f.name, *salah)
sys.exit(1 if gagal else 0)
