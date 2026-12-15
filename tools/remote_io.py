"""HTTP Range 随机访问文件对象（基于 requests.Session 长连接，避免重复 TLS 握手）。"""
import io
import time

import requests


class RemoteFile(io.RawIOBase):
    def __init__(self, url, block=4 << 20, max_cache_blocks=16):
        self.sess = requests.Session()
        self.sess.headers.update({"User-Agent": "mmd/0.2"})
        for attempt in range(6):
            try:
                r = self.sess.head(url, allow_redirects=True, timeout=60)
                r.raise_for_status()
                break
            except Exception as e:
                time.sleep(1 + attempt * 2)
                last = e
        else:
            raise last
        self.url = r.url
        self.block = block
        self.cache = {}
        self.max_cache = max_cache_blocks
        self.pos = 0
        self.size = int(r.headers.get("Content-Length") or self._size())
        self.bytes_fetched = 0

    def _size(self):
        r = self.sess.get(self.url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        return int(r.headers["Content-Range"].split("/")[-1])

    def _fetch(self, start, end):
        for attempt in range(6):
            try:
                r = self.sess.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                r.raise_for_status()
                data = r.content
                self.bytes_fetched += len(data)
                return data
            except Exception as e:
                time.sleep(1 + attempt * 2)
                last = e
        raise last

    def _get_block(self, idx):
        if idx not in self.cache:
            if len(self.cache) >= self.max_cache:
                self.cache.pop(next(iter(self.cache)))
            s = idx * self.block
            e = min(self.size, s + self.block) - 1
            self.cache[idx] = self._fetch(s, e)
        return self.cache[idx]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n > 4 * self.block:
            data = self._fetch(self.pos, self.pos + n - 1)
            self.pos += n
            return data
        out = bytearray()
        while n > 0:
            idx, off = divmod(self.pos, self.block)
            blk = self._get_block(idx)
            chunk = blk[off:off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)
