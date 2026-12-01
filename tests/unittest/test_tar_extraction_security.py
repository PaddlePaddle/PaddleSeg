# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for safe tar extraction (CVE-2007-4559 class).

These tests only use the standard library; PaddlePaddle is not required.
"""

import importlib.util
import io
import os
import shutil
import tarfile
import tempfile
import unittest

# Load the module by path so the test stays pure-stdlib and does not trigger
# paddleseg/__init__.py (which requires PaddlePaddle to be installed).
_MODULE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "paddleseg", "utils", "download.py")
_spec = importlib.util.spec_from_file_location("_paddleseg_download", _MODULE_PATH)
_download = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_download)
_uncompress_file_tar = _download._uncompress_file_tar


def _make_tar(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, payload, linkname in entries:
            info = tarfile.TarInfo(name)
            if linkname is not None:
                info.type = tarfile.SYMTYPE
                info.linkname = linkname
                tf.addfile(info)
            else:
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
    buf.seek(0)
    return buf.getvalue()


class TestTarExtractionSecurity(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.out = os.path.join(self.work, "out")
        os.makedirs(self.out)

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def _write(self, data):
        path = os.path.join(self.work, "archive.tar.gz")
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_dotdot_traversal_rejected(self):
        path = self._write(_make_tar([("../escaped.txt", b"ESCAPED\n", None)]))
        with self.assertRaises(RuntimeError):
            list(_uncompress_file_tar(path, self.out))
        self.assertFalse(
            [f for f in os.listdir(self.work) if f.endswith(".txt")])

    def test_symlink_escape_rejected(self):
        path = self._write(_make_tar([
            ("link", b"", ".."),
            ("link/pwned.txt", b"ESCAPED\n", None),
        ]))
        with self.assertRaises(RuntimeError):
            list(_uncompress_file_tar(path, self.out))
        self.assertFalse(
            [f for f in os.listdir(self.work) if f.endswith(".txt")])

    def test_absolute_path_rejected(self):
        path = self._write(_make_tar([("/tmp/abs_escape.txt", b"X\n", None)]))
        with self.assertRaises(RuntimeError):
            list(_uncompress_file_tar(path, self.out))

    def test_benign_archive_still_extracts(self):
        path = self._write(_make_tar([("sub/file.txt", b"hello\n", None)]))
        list(_uncompress_file_tar(path, self.out))
        target = os.path.join(self.out, "sub", "file.txt")
        self.assertTrue(os.path.exists(target))
        with open(target, "rb") as f:
            self.assertEqual(f.read(), b"hello\n")


if __name__ == "__main__":
    unittest.main()
