"""Drag this file into Maya. It opens a window without installing a shelf."""
import sys
from pathlib import Path

def onMayaDroppedPythonFile(*args):
    root=Path(__file__).resolve().parent
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    from BankaiMH24 import panel
    panel.show()

