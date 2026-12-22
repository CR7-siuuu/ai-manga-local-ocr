"""Keep the LGPL library importable and replaceable as ordinary source files."""

import sys

module_collection_mode = "py"
backends = ["_appindicator", "_gtk", "_xorg", "_dummy"]
backends.append("_win32" if sys.platform == "darwin" else "_darwin")
excludedimports = [f"pystray.{backend}" for backend in backends]
