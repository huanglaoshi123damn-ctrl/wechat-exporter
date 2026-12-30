# -*- coding: utf-8 -*-
"""微信数据库后台增量同步。

每 15 秒检查聊天相关数据库及 ``-wal`` 文件。只有发生变化的分片才同步：

* 主库发生变化：使用 SQLCipher 只读连接导出该分片，导出结果原子替换本地明文库；
* 仅 WAL 发生变化：用 SQLCipher 只读连接读取源库快照，把新增消息行和小表增量
  写入现有明文库，避免每次重新解密整个分片。

源微信数据库始终以只读方式打开，不会修改源文件、WAL 或 SHM。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from app.config import account_paths
from app.core import decrypt

try:  # Windows 发布包内随依赖一起打包
    import sqlcipher3  # type: ignore
except Exception:  # pragma: no cover - 依赖缺失时退回整库解密
    sqlcipher3 = None


class LiveSyncError(RuntimeError):
    """实时同步失败，调用方可以保留旧状态并等待下一轮重试。"""


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _key_hex(value: Any) -> str:
    key = str(value or '').strip().lower()
    if key.startswith("x'") and key.endswith("'"):
        key = key[2:-1]
    try:
        raw = bytes.fromhex(key)
    except ValueError as exc:
        raise LiveSyncError('数据库密钥格式无效') from exc
    if len(raw) != 32:
        raise LiveSyncError('数据库密钥长度无效')
    return raw.hex()


def _source_connect(path: str, enc_key: str, query_only: bool = True,
                    readonly: bool = True):
    """只读打开源加密库；SQLite 会自动读取同目录的 WAL 快照。"""
    if sqlcipher3 is None:
        raise LiveSyncError('缺少 sqlcipher3 依赖，无法读取实时 WAL')
    uri = Path(path).resolve().as_uri() + ('?mode=ro&cache=private' if readonly else '?cache=private')
    conn = sqlcipher3.connect(uri, uri=True, timeout=5)

    def text_factory(raw: bytes):
        try:
            return raw.decode('utf-8')
        except UnicodeDecodeError:
            # 少数二进制式 TEXT 字段不能强行解码，保留原始字节。
            return raw

    conn.text_factory = text_factory
    try:
        conn.execute(f'PRAGMA key = "x\'{_key_hex(enc_key)}\'"')
        if query_only:
            conn.execute('PRAGMA query_only = ON')
        conn.execute('PRAGMA busy_timeout = 5000')
        # 触发一次读取，确保密钥错误在同步调用处直接暴露。
        conn.execute('SELECT count(*) FROM sqlite_master').fetchone()
    except Exception:
        conn.close()
        raise
    return conn


def _table_rows(conn, table: str, columns: list[str] | None = None,
                where: str = '', params: tuple = ()) -> list[tuple]:
    cols = ','.join(_ident(c) for c in columns) if columns else '*'
    sql = f'SELECT {cols} FROM {_ident(table)}'
    if where:
        sql += ' WHERE ' + where
    return conn.execute(sql, params).fetchall()


def _table_info(conn, table: str) -> list[tuple]:
    return conn.execute(f'PRAGMA table_info({_ident(table)})').fetchall()


def _table_names(conn) -> list[tuple[str, str]]:
    return conn.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()


def _primary_key(info: list[tuple]) -> list[str]:
    return [str(row[1]) for row in info if int(row[5] or 0) > 0]


def _wanted_table(rel: str, table: str) -> bool:
    """只同步 ChatStore / 媒体读取路径真正使用的表。"""
    name = rel.rsplit('/', 1)[-1]
    if name == 'session.db':
        return table == 'SessionTable'
    if name == 'contact.db':
        return table in ('contact', 'my_user_info')
    if name.startswith(('message_', 'media_', 'biz_message_')):
        return table.startswith('Msg_') or table in ('Name2Id', 'VoiceInfo')
    return False


def _sync_message_table(src, dst, table: str, columns: list[str]) -> int:
    """消息表按 local_id 追加/覆盖，不扫描历史消息。"""
    if 'local_id' not in columns:
        return _sync_small_table(src, dst, table, columns)
    max_id = dst.execute(
        f'SELECT COALESCE(MAX({_ident("local_id")}), 0) FROM {_ident(table)}'
    ).fetchone()[0]
    rows = _table_rows(
        src, table, columns,
        f'{_ident("local_id")} > ?', (int(max_id or 0),))
    if not rows:
        return 0
    placeholders = ','.join('?' for _ in columns)
    sql = (f'INSERT OR REPLACE INTO {_ident(table)} '
           f'({",".join(_ident(c) for c in columns)}) VALUES ({placeholders})')
    dst.executemany(sql, rows)
    return len(rows)


def _sync_voice_table(src, dst, table: str, columns: list[str]) -> int:
    """VoiceInfo 没有主键，按 rowid 追加；老记录不从源库重复搬运。"""
    max_rowid = dst.execute(
        f'SELECT COALESCE(MAX(rowid), 0) FROM {_ident(table)}'
    ).fetchone()[0]
    rows = src.execute(
        f'SELECT rowid, {",".join(_ident(c) for c in columns)} '
        f'FROM {_ident(table)} WHERE rowid > ? ORDER BY rowid',
        (int(max_rowid or 0),)).fetchall()
    if not rows:
        return 0
    placeholders = ','.join('?' for _ in range(len(columns) + 1))
    sql = (f'INSERT OR REPLACE INTO {_ident(table)} '
           f'(rowid, {",".join(_ident(c) for c in columns)}) '
           f'VALUES ({placeholders})')
    dst.executemany(sql, rows)
    return len(rows)


def _sync_small_table(src, dst, table: str, columns: list[str]) -> int:
    """会话、联系人等小表做全量 upsert，并清理源库中已删除的行。"""
    info = _table_info(src, table)
    pk = _primary_key(info)
    rows = _table_rows(src, table, columns)
    if not rows:
        if pk:
            dst.execute(f'DELETE FROM {_ident(table)}')
        return 0
    if not pk:
        # 没有主键的小表直接替换，避免每次同步重复追加 TimeStamp 等记录。
        dst.execute(f'DELETE FROM {_ident(table)}')
    placeholders = ','.join('?' for _ in columns)
    sql = (f'INSERT OR REPLACE INTO {_ident(table)} '
           f'({",".join(_ident(c) for c in columns)}) VALUES ({placeholders})')
    dst.executemany(sql, rows)

    if pk:
        idx = {c: i for i, c in enumerate(columns)}
        if all(c in idx for c in pk):
            source_keys = {tuple(row[idx[c]] for c in pk) for row in rows}
            dst_keys = dst.execute(
                f'SELECT {",".join(_ident(c) for c in pk)} FROM {_ident(table)}'
            ).fetchall()
            for key in dst_keys:
                key = tuple(key)
                if key not in source_keys:
                    where = ' AND '.join(f'{_ident(c)} = ?' for c in pk)
                    dst.execute(f'DELETE FROM {_ident(table)} WHERE {where}', key)
    return len(rows)


def sync_database_delta(src_db: str, dst_db: str, enc_key: str,
                        rel: str = '') -> int:
    """把源加密库中的新增行增量写入已有明文库。

    返回写入/覆盖的行数。目标库不存在或结构无法匹配时返回错误，由上层改用
    整库导出；不会触碰源库。
    """
    if not os.path.isfile(dst_db):
        raise LiveSyncError('目标明文数据库不存在')
    src = _source_connect(src_db, enc_key)
    dst = sqlite3.connect(dst_db, timeout=10)
    changed = 0
    try:
        dst.execute('PRAGMA busy_timeout = 5000')
        # 第一条 SELECT 建立源库的一致性读快照。
        tables = _table_names(src)
        with dst:
            for table, create_sql in tables:
                if not _wanted_table(rel, table):
                    continue
                src_info = _table_info(src, table)
                src_cols = [str(row[1]) for row in src_info]
                dst_exists = dst.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,)).fetchone()
                if not dst_exists:
                    if not create_sql:
                        continue
                    dst.execute(create_sql)
                dst_info = _table_info(dst, table)
                dst_cols = {str(row[1]) for row in dst_info}
                columns = [c for c in src_cols if c in dst_cols]
                if not columns:
                    raise LiveSyncError(f'{rel}:{table} 没有可同步的列')
                if table.startswith('Msg_'):
                    changed += _sync_message_table(src, dst, table, columns)
                elif table == 'VoiceInfo':
                    changed += _sync_voice_table(src, dst, table, columns)
                else:
                    changed += _sync_small_table(src, dst, table, columns)
        return changed
    finally:
        try:
            dst.close()
        finally:
            src.close()


def export_database(src_db: str, dst_db: str, enc_key: str) -> None:
    """用 SQLCipher 将源库（含 WAL 快照）导出为明文库并原子替换。

    SQLCipher 的导出连接不能是 mode=ro，否则 attached 明文库也会被标记为只读。
    因此先复制主库和 WAL/SHM 到工作目录，再打开副本；源库始终不被修改。
    """
    tmp = dst_db + f'.live-{os.getpid()}-{threading.get_ident()}.tmp'
    tmp_src = tmp + '.encrypted'
    for base in (tmp, tmp_src):
        for suffix in ('', '-wal', '-shm'):
            try:
                os.remove(base + suffix)
            except OSError:
                pass
    src = None
    try:
        os.makedirs(os.path.dirname(dst_db), exist_ok=True)
        shutil.copyfile(src_db, tmp_src)
        for suffix in ('-wal', '-shm'):
            source_side = src_db + suffix
            if os.path.exists(source_side):
                shutil.copyfile(source_side, tmp_src + suffix)
        src = _source_connect(tmp_src, enc_key, query_only=False, readonly=False)
        src.execute('ATTACH DATABASE ? AS plaintext KEY \'\'', (tmp,))
        src.execute("SELECT sqlcipher_export('plaintext')")
        src.execute('DETACH DATABASE plaintext')
        src.close()
        src = None
        check = sqlite3.connect(tmp, timeout=10)
        try:
            result = check.execute('PRAGMA quick_check').fetchone()
        finally:
            check.close()
        if not result or result[0] != 'ok':
            raise LiveSyncError(f'导出数据库校验失败: {result[0] if result else "empty"}')
        os.replace(tmp, dst_db)
    finally:
        if src is not None:
            try:
                src.close()
            except Exception:
                pass
        for base in (tmp, tmp_src):
            for suffix in ('', '-wal', '-shm'):
                try:
                    os.remove(base + suffix)
                except OSError:
                    pass


class LiveSyncManager:
    """每 15 秒扫描一次，并将变化分片增量同步到明文库。"""

    def __init__(self, interval: float = 15.0, debounce: float = 1.0):
        self.interval = max(1.0, float(interval))
        self.debounce = max(0.2, float(debounce))
        self._sync_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._account: dict[str, Any] | None = None
        self._signature: dict[str, tuple] | None = None
        self._state_file = ''
        self._revision = 0
        self._last_sync = ''
        self._last_error = ''
        self._last_changed: list[str] = []

    @staticmethod
    def _stamp(path: str) -> tuple | None:
        try:
            st = os.stat(path)
            with open(path, 'rb') as fh:
                header = fh.read(32)
            return (st.st_mtime_ns, st.st_size, hashlib.sha1(header).hexdigest())
        except OSError:
            return None

    def _signature_for(self, account: dict[str, Any]) -> dict[str, tuple]:
        db_dir = str(account.get('db_dir') or '')
        out = {}
        for rel in decrypt.chat_db_rels(db_dir):
            # FTS/资源索引不是聊天读取路径，增量同步它们收益低且可能包含虚拟表。
            if rel.endswith('message_fts.db') or rel.endswith('message_resource.db'):
                continue
            src = os.path.join(db_dir, rel.replace('/', os.sep))
            main_stamp = self._stamp(src)
            if main_stamp is None:
                continue
            out[rel] = (main_stamp, self._stamp(src + '-wal'))
        return out

    @staticmethod
    def _signature_json(sig: dict[str, tuple]) -> dict[str, list]:
        return {rel: [value[0], value[1]] for rel, value in sig.items()}

    @staticmethod
    def _signature_from_json(value: Any) -> dict[str, tuple]:
        out = {}
        if not isinstance(value, dict):
            return out
        for rel, pair in value.items():
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            try:
                out[str(rel)] = (tuple(pair[0]), tuple(pair[1]) if pair[1] else None)
            except TypeError:
                continue
        return out

    def _load_state(self, data_dir: str) -> None:
        self._state_file = os.path.join(data_dir, 'live_sync_state.json')
        try:
            data = json.loads(Path(self._state_file).read_text(encoding='utf-8'))
            self._signature = self._signature_from_json(data.get('signature'))
        except (OSError, ValueError, AttributeError):
            self._signature = None

    def _save_state(self) -> None:
        if not self._state_file:
            return
        try:
            os.makedirs(os.path.dirname(self._state_file), exist_ok=True)
            tmp = self._state_file + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as fh:
                json.dump({'version': 1,
                           'signature': self._signature_json(self._signature or {})},
                          fh, ensure_ascii=False)
            os.replace(tmp, self._state_file)
        except OSError:
            pass

    def _keys_for(self, account: dict[str, Any]) -> dict[str, Any]:
        paths = account_paths(self._current_cfg, account['folder'])
        key_file = os.path.join(paths['data'], 'keys.json')
        data = json.loads(Path(key_file).read_text(encoding='utf-8'))
        keys = data.get('keys') if isinstance(data, dict) else None
        if not isinstance(keys, dict):
            raise LiveSyncError('keys.json 中没有可用密钥')
        return keys

    def _mode_for(self, account: dict[str, Any], rel: str,
                  signature: dict[str, tuple]) -> str | None:
        paths = account_paths(self._current_cfg, account['folder'])
        dst = os.path.join(paths['data'], rel.replace('/', os.sep))
        if not os.path.isfile(dst):
            return 'full'
        previous = self._signature.get(rel) if self._signature else None
        if previous is None:
            # 没有持久状态时，以明文库时间判断能否安全做行级增量。
            try:
                src = os.path.join(account['db_dir'], rel.replace('/', os.sep))
                if os.path.getmtime(dst) < os.path.getmtime(src):
                    return 'full'
            except OSError:
                return 'full'
            return 'delta'
        if previous[0] != signature.get(rel, (None, None))[0]:
            return 'full'
        if previous[1] != signature.get(rel, (None, None))[1]:
            return 'delta'
        return None

    def sync_once(self, cfg: dict, account: dict[str, Any]) -> dict[str, Any]:
        """同步一次；后台线程和查询请求共用同一把锁。"""
        with self._sync_lock:
            self._current_cfg = cfg
            paths = account_paths(cfg, account['folder'])
            if not self._state_file or os.path.dirname(self._state_file) != os.path.normpath(paths['data']):
                self._load_state(paths['data'])
            signature = self._signature_for(account)
            keys = self._keys_for(account)
            changed: list[str] = []
            errors: list[str] = []
            for rel, sig in signature.items():
                if rel not in keys:
                    continue
                mode = self._mode_for(account, rel, signature)
                if not mode:
                    continue
                try:
                    info = keys[rel]
                    enc_key = _key_hex(info.get('enc_key') if isinstance(info, dict) else info)
                    src = os.path.join(account['db_dir'], rel.replace('/', os.sep))
                    dst = os.path.join(paths['data'], rel.replace('/', os.sep))
                    if mode == 'full':
                        export_database(src, dst, enc_key)
                    else:
                        try:
                            sync_database_delta(src, dst, enc_key, rel)
                        except Exception:
                            # 明文库损坏、表结构升级或增量快照不一致时，
                            # 自动退回整库导出；失败仍会由外层记录并重试。
                            export_database(src, dst, enc_key)
                    changed.append(rel)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f'{rel}: {type(exc).__name__}: {exc}')
            after = self._signature_for(account)
            # 同步过程中源库又变化时不推进该分片签名，下一轮继续补。
            next_sig = dict(self._signature or {})
            for rel in changed:
                if signature.get(rel) == after.get(rel):
                    next_sig[rel] = signature[rel]
                # 源库在同步期间继续写入时保留旧签名，下一轮自动补同步；
                # 这不是失败，不把高频 WAL 写入误报成错误。
            self._signature = next_sig
            self._save_state()
            now = datetime.now().isoformat(timespec='seconds')
            with self._state_lock:
                self._last_sync = now
                self._last_changed = changed
                self._last_error = '; '.join(errors[:6])
                if changed:
                    self._revision += 1
                self._account = {
                    'folder': account.get('folder'),
                    'username': account.get('username'),
                }
            return self.status()

    def prime(self, cfg: dict, account: dict[str, Any]) -> dict[str, Any]:
        """记录当前签名（仅在调用方确认明文库已经完整时使用）。"""
        with self._sync_lock:
            paths = account_paths(cfg, account['folder'])
            self._state_file = os.path.join(paths['data'], 'live_sync_state.json')
            self._signature = self._signature_for(account)
            self._save_state()
            return self.status()

    def start(self, cfg: dict, account: dict[str, Any]) -> dict[str, Any]:
        folder = account.get('folder')
        with self._state_lock:
            active = self._thread is not None and self._thread.is_alive()
            same = self._account and self._account.get('folder') == folder
        if active and same:
            return self.status()
        self.stop()
        self._current_cfg = cfg
        self._stop = threading.Event()
        paths = account_paths(cfg, account['folder'])
        self._load_state(paths['data'])
        with self._state_lock:
            self._account = {
                'folder': account.get('folder'),
                'username': account.get('username'),
            }
            self._last_error = ''
        self._thread = threading.Thread(
            target=self._run, args=(cfg, dict(account)), name='wechat-live-sync',
            daemon=True)
        self._thread.start()
        return self.status()

    def _run(self, cfg: dict, account: dict[str, Any]) -> None:
        self._current_cfg = cfg
        try:
            self.sync_once(cfg, account)
        except Exception as exc:  # noqa: BLE001
            with self._state_lock:
                self._last_error = str(exc)
        while not self._stop.wait(self.interval):
            try:
                self.sync_once(cfg, account)
            except Exception as exc:  # noqa: BLE001
                with self._state_lock:
                    self._last_error = str(exc)

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3)
        with self._state_lock:
            self._thread = None

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            active = bool(self._thread and self._thread.is_alive())
            return {
                'running': active,
                'account': dict(self._account) if self._account else None,
                'revision': self._revision,
                'last_sync': self._last_sync,
                'changed': list(self._last_changed),
                'error': self._last_error,
                'interval_seconds': self.interval,
            }

    @contextmanager
    def read_guard(self) -> Iterator[None]:
        """在整库原子替换期间阻止后台同步，供短查询使用。"""
        self._sync_lock.acquire()
        try:
            yield
        finally:
            self._sync_lock.release()
