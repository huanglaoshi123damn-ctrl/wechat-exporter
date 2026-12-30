# -*- coding: utf-8 -*-
"""实时同步测试：15 秒扫描、WAL 行级增量、失败重试。"""
import json
import os
import sqlite3

import pytest

from app.core import live_sync


def test_sync_database_delta_reads_uncheckpointed_wal_rows(tmp_path):
    sqlcipher3 = pytest.importorskip('sqlcipher3')
    key = '11' * 32
    source = tmp_path / 'source.db'
    destination = tmp_path / 'destination.db'

    writer = sqlcipher3.connect(str(source))
    writer.execute(f'PRAGMA key = "x\'{key}\'"')
    writer.execute('PRAGMA journal_mode = WAL')
    writer.execute('CREATE TABLE Msg_demo('
                   'local_id INTEGER PRIMARY KEY, create_time INTEGER, '
                   'message_content TEXT)')
    writer.execute('CREATE TABLE VoiceInfo('
                   'chat_name_id INTEGER, create_time INTEGER, local_id INTEGER, '
                   'svr_id INTEGER, voice_data BLOB, data_index TEXT)')
    writer.execute("INSERT INTO Msg_demo VALUES (1, 100, 'old')")
    writer.execute("INSERT INTO VoiceInfo VALUES (1, 100, 1, 1, x'00', '0')")
    writer.commit()
    # 保持 writer 打开，让第二条消息留在未 checkpoint 的 WAL 中。
    writer.execute("INSERT INTO Msg_demo VALUES (2, 200, 'new')")
    writer.execute("INSERT INTO VoiceInfo VALUES (2, 200, 2, 2, x'01', '0')")
    writer.commit()

    plain = sqlite3.connect(destination)
    plain.execute('CREATE TABLE Msg_demo('
                  'local_id INTEGER PRIMARY KEY, create_time INTEGER, '
                  'message_content TEXT)')
    plain.execute('CREATE TABLE VoiceInfo('
                  'chat_name_id INTEGER, create_time INTEGER, local_id INTEGER, '
                  'svr_id INTEGER, voice_data BLOB, data_index TEXT)')
    plain.execute("INSERT INTO Msg_demo VALUES (1, 100, 'old')")
    plain.execute("INSERT INTO VoiceInfo VALUES (1, 100, 1, 1, x'00', '0')")
    plain.commit()
    plain.close()

    changed = live_sync.sync_database_delta(
        str(source), str(destination), key, 'message/message_0.db')
    writer.close()

    assert changed == 2
    plain = sqlite3.connect(destination)
    assert plain.execute('SELECT * FROM Msg_demo ORDER BY local_id').fetchall() == [
        (1, 100, 'old'), (2, 200, 'new')]
    assert plain.execute('SELECT count(*) FROM VoiceInfo').fetchone()[0] == 2
    plain.close()


def test_live_sync_failure_is_retried_on_next_scan(tmp_path, monkeypatch):
    folder = 'wxid_demo_1234'
    db_dir = tmp_path / 'wechat' / folder / 'db_storage'
    (db_dir / 'message').mkdir(parents=True)
    source = db_dir / 'message' / 'message_0.db'
    source.write_bytes(b'encrypted-main')
    (db_dir / 'message' / 'message_0.db-wal').write_bytes(b'wal-v1')

    data_root = tmp_path / 'data' / folder
    (data_root / 'message').mkdir(parents=True)
    destination = data_root / 'message' / 'message_0.db'
    destination.write_bytes(b'SQLite format 3\x00' + b'\x00' * 128)
    keys = {'message/message_0.db': {'enc_key': '00' * 32}}
    (data_root / 'keys.json').write_text(
        json.dumps({'meta': {}, 'keys': keys}), encoding='utf-8')
    os.utime(destination, (os.path.getmtime(source) + 10,) * 2)

    cfg = {'data_dir': str(tmp_path / 'data'), 'media_dir': str(tmp_path / 'media')}
    account = {'folder': folder, 'username': folder, 'db_dir': str(db_dir)}
    calls = []

    def flaky(src, dst, key, rel):
        calls.append(rel)
        if len(calls) == 1:
            raise RuntimeError('temporary lock')
        return 1

    monkeypatch.setattr(live_sync.decrypt, 'chat_db_rels',
                        lambda _path: ['message/message_0.db'])
    monkeypatch.setattr(live_sync, 'sync_database_delta', flaky)
    monkeypatch.setattr(
        live_sync, 'export_database',
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('temporary lock')))
    manager = live_sync.LiveSyncManager()

    first = manager.sync_once(cfg, account)
    assert first['changed'] == []
    assert 'temporary lock' in first['error']
    (db_dir / 'message' / 'message_0.db-wal').write_bytes(b'wal-v2')
    second = manager.sync_once(cfg, account)
    assert second['changed'] == ['message/message_0.db']
    assert second['error'] == ''
    assert calls == ['message/message_0.db', 'message/message_0.db']


def test_live_sync_default_interval_is_15_seconds():
    assert live_sync.LiveSyncManager().interval == 15.0
