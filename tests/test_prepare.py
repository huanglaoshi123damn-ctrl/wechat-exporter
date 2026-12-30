# -*- coding: utf-8 -*-
"""按会话准备数据的离线测试（临时文件 + 合成消息）。"""
import os
import sqlite3
import sys
import tempfile
import types
import wave
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.core import media  # noqa: E402
from app.core.export import collect_media_ids  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def _touch(path, data=b'x'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def test_plan_images_filter():
    with tempfile.TemporaryDirectory() as td:
        attach = os.path.join(td, 'attach')
        img = os.path.join(attach, 'abc', '2026-01', 'Img')
        for name in ('111.dat', '111_h.dat', '222.dat'):
            _touch(os.path.join(img, name))
        pending, skipped = media._plan_images(
            attach, os.path.join(td, 'out'), only_md5s={'111'})
        names = sorted(os.path.basename(p[0]) for p in pending)
        assert names == ['111.dat', '111_h.dat'], names
        assert skipped == 0
    print('OK: 图片只匹配所选 md5（含缩略图）')


def test_plan_wxam_filter():
    with tempfile.TemporaryDirectory() as td:
        for name in ('111.hevc', '222.hevc'):
            _touch(os.path.join(td, name))
        pending, _ = media._plan_wxam(td, only_md5s={'111'})
        assert [os.path.basename(p[0]) for p in pending] == ['111.hevc']
    print('OK: WxAM 只匹配所选 md5')


def _voice_db(path, users, rows):
    c = sqlite3.connect(path)
    c.execute('create table Name2Id (user_name text)')
    c.execute('create table VoiceInfo (chat_name_id int, create_time int, '
              'local_id int, voice_data blob)')
    c.executemany('insert into Name2Id (rowid, user_name) values (?, ?)',
                  list(enumerate(users, 1)))
    c.executemany('insert into VoiceInfo values (?, ?, ?, ?)', rows)
    c.commit()
    c.close()


def test_plan_voices_filter():
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, 'media_0.db')
        _voice_db(db, ['chatA', 'chatB'], [
            (1, 1700000000, 1, b'voice1'),
            (1, 1700000001, 2, b'voice2'),
            (2, 1700000002, 3, b'voice3'),
        ])
        pending, _ = media._plan_voices(
            db, os.path.join(td, 'voices'), only_messages={('chatA', 1)})
        assert len(pending) == 1 and pending[0][0].endswith('_1.wav'), pending
    print('OK: 语音只匹配所选 (会话, local_id)')


def test_plan_voices_across_shards():
    with tempfile.TemporaryDirectory() as td:
        db0 = os.path.join(td, 'media_0.db')
        db1 = os.path.join(td, 'media_1.db')
        _voice_db(db0, ['chatA'], [
            (1, 1700000000, 1, b'voice1'),
            (1, 1700000001, 2, b'voice2'),
        ])
        _voice_db(db1, ['chatA', 'chatB'], [
            (1, 1700000002, 3, b'voice3'),
            (2, 1700000003, 4, b'voice4'),
        ])
        out = os.path.join(td, 'voices')
        pending, _ = media._plan_voices([db1, db0], out)
        assert len(pending) == 4, pending
        pending, _ = media._plan_voices(
            [db1, db0], out, only_messages={('chatA', 3), ('chatB', 4)})
        names = sorted(os.path.basename(item[0]) for item in pending)
        assert len(names) == 2, names
        assert names[0].endswith('_3.wav'), names
        assert names[1].endswith('_4.wav'), names
    print('OK: 语音扫描全部分库并保持所选会话过滤')


def test_voice_worker_writes_wav():
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, 'chat', 'voice.wav')
        fake = types.ModuleType('pilk')

        def decode(_silk_path, pcm_path, _rate):
            with open(_silk_path, 'rb') as f:
                assert f.read().startswith(b'#!SILK_V3')
            with open(pcm_path, 'wb') as f:
                f.write(b'\x00\x00' * 2400)

        fake.decode = decode
        old = sys.modules.get('pilk')
        sys.modules['pilk'] = fake
        try:
            ok, fail = media._voice_batch_worker(
                [(out, b'\x02#!SILK_V3synthetic')])
        finally:
            if old is None:
                sys.modules.pop('pilk', None)
            else:
                sys.modules['pilk'] = old
        assert (ok, fail) == (1, 0), (ok, fail)
        with wave.open(out, 'rb') as w:
            assert w.getnchannels() == 1, w.getparams()
            assert w.getsampwidth() == 2, w.getparams()
            assert w.getframerate() == 24000, w.getparams()
            assert w.getnframes() == 2400, w.getparams()
    print('OK: 语音输出为 24kHz 单声道 PCM WAV')


class FakeStore:
    def __init__(self, msgs):
        self._msgs = msgs

    def messages(self, username):
        return self._msgs


def test_collect_media_ids():
    md5_img = 'a' * 32
    md5_thumb = 'c' * 32
    md5_vid = 'b' * 32
    msgs = [
        {'local_id': 1, 'type': 'image', 'kind': 'image', 'image_md5': md5_img},
        {'local_id': 2, 'type': 'voice', 'kind': 'voice'},
        {'local_id': 3, 'type': 'video', 'kind': 'video', 'video_md5': md5_vid},
        {'local_id': 4, 'type': 'app', 'kind': 'chat_history', 'content': {
            'records': [
                {'kind': 'image', 'md5': md5_img, 'thumb_md5': md5_thumb},
                {'kind': 'video', 'video_md5': md5_vid},
            ]}},
    ]
    ids = collect_media_ids(FakeStore(msgs), ['chatA'])
    assert ids['images'] == {md5_img, md5_thumb}, ids['images']
    assert ids['videos'] == {md5_vid}, ids['videos']
    assert ids['voices'] == {('chatA', 2)}, ids['voices']
    print('OK: 所选会话媒体标识收集正确')


def main():
    test_plan_images_filter()
    test_plan_wxam_filter()
    test_plan_voices_filter()
    test_plan_voices_across_shards()
    test_voice_worker_writes_wav()
    test_collect_media_ids()
    print('PREPARE TESTS OK')


if __name__ == '__main__':
    main()
