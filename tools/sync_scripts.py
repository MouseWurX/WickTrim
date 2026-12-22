#!/usr/bin/env python3
"""Bring the method's scripts over from a checkout of MouseWurX/Bob, while they are still being worked on there.

    python tools/sync_scripts.py BOB_CHECKOUT

Once the Forge uses this repository instead, the scripts change here and this file goes."""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))
from wicktrim import core  # noqa: E402

if len(sys.argv) != 2:
    sys.exit(__doc__)
for s in core.SCRIPTS:
    shutil.copyfile(os.path.join(sys.argv[1], "app", "model-lab", "forge", "pod", *s.split("/")), os.path.join(core.FOLDER, *s.split("/")))
print(f"{len(core.SCRIPTS)} scripts copied; look at the difference before you commit it")
