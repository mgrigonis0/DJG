# PyInstaller recipe for the SHP-Harmo background process. Build from the repo root:
#   pyinstaller --noconfirm --distpath app/backend/dist --workpath build/pyi app/backend/djg-backend.spec
# Output: app/backend/dist/djg-backend/ (a folder, so the app starts fast), bundled into the .app by Tauri.
import os
from PyInstaller.utils.hooks import collect_all, collect_submodules

here = os.path.abspath(SPECPATH)
repo = os.path.abspath(os.path.join(here, '..', '..'))
datas, binaries, hidden = [], [], []
for pkg in ('librosa', 'soundfile', 'soxr', 'numba', 'llvmlite', 'tinytag', 'lazy_loader'):
    d, b, h = collect_all(pkg)
    datas += d; binaries += b; hidden += h
hidden += collect_submodules('scipy.signal') + collect_submodules('sklearn.utils')
hidden += ['djg_fast', 'energy_core', 'fastmed', 'fastmed2', 'fastpyin', 'fastviterbi', 'fastcqt', 'beatthis']
datas += [(os.path.join(repo, 'pipeline', 'models'), 'models')]

a = Analysis(
    [os.path.join(here, 'djg_main.py')],
    pathex=[here, os.path.join(repo, 'pipeline')],
    binaries=binaries, datas=datas, hiddenimports=hidden,
    excludes=['tkinter', 'matplotlib', 'IPython', 'pandas', 'PyQt5', 'PySide6'],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='djg-backend', console=True,
          target_arch=os.environ.get('DJG_TARGET_ARCH') or None)
coll = COLLECT(exe, a.binaries, a.datas, name='djg-backend')
