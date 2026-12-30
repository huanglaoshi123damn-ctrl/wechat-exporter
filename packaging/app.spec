# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置：pyinstaller packaging/app.spec"""
import os
from PyInstaller.utils.hooks import collect_all

ROOT = os.path.abspath(os.path.join(SPECPATH, '..'))

datas = []
binaries = []
hiddenimports = []

for pkg in ('webview',):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

hiddenimports += ['asr_correct', 'pypinyin', 'clr', 'pilk', 'zstandard', 'Crypto', 'PIL', 'av',
                  'sqlcipher3', 'sqlcipher3.dbapi2',
                  'multiprocessing', 'multiprocessing.spawn']

datas += [(os.path.join(ROOT, 'webui', 'dist'), os.path.join('webui', 'dist')),
          (os.path.join(ROOT, 'agent'), 'agent'),
          (os.path.join(ROOT, 'packaging', 'everything'), 'everything'),
          (os.path.join(ROOT, 'packaging', 'licenses'), 'licenses')]

# 仅 INTERNAL_TEST=1 的内测包内置默认配置；普通发布包不得携带任何密钥。
default_cfg = os.path.join(ROOT, 'packaging', 'config.default.json')
if os.environ.get('INTERNAL_TEST') == '1' and os.path.isfile(default_cfg):
    datas += [(default_cfg, '.')]

# 内置 FFmpeg（构建脚本会把 ffmpeg.exe / ffprobe.exe 放入 packaging/ffmpeg）
ffmpeg_dir = os.path.join(ROOT, 'packaging', 'ffmpeg')
if os.path.isdir(ffmpeg_dir):
    datas += [(ffmpeg_dir, 'ffmpeg')]

a = Analysis(
    [os.path.join(ROOT, 'run.py')],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='WeChatExporter',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=os.path.join(ROOT, 'packaging', 'icon.ico'),
    version=os.path.join(ROOT, 'packaging', 'version_info.txt'),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name='WeChatExporter',
)
