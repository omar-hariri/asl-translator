"""Launch from a stable working directory even on Windows Unicode paths."""
import os
import site
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def prepare():
    if sys.prefix == sys.base_prefix:
        packages = ROOT / ".venv" / "Lib" / "site-packages"
        if packages.exists():
            sys.path.insert(0, str(packages))
            site.addsitedir(str(packages))
    if os.name == "nt":
        # MediaPipe's Windows runfiles resolver can abort on a Unicode cwd.
        os.chdir(tempfile.gettempdir())


if __name__ == "__main__":
    prepare()
    from app.main import main

    main()
