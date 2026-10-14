"""Rewrite absolute symlinks inside a rootfs as relative ones.

`qemu-riscv64 -L ROOTFS` redirects the guest's file-name syscalls into ROOTFS,
but the host kernel resolves symlinks inside ROOTFS against the *host* root
(e.g. libblas.so.3 -> /etc/alternatives/... -> /usr/lib/...).  Relative links
resolve the same way inside a chroot and under -L.

    python3 relink_rootfs.py ROOTFS
"""
import os
import sys

root = os.path.abspath(sys.argv[1])
n = 0
for d, dirs, files in os.walk(root):
    rel = os.path.relpath(d, root)
    if rel.split(os.sep)[0] in ("proc", "sys", "dev", "host-rootfs", "home", "tmp"):
        dirs[:] = []
        continue
    for name in dirs + files:
        p = os.path.join(d, name)
        if not os.path.islink(p):
            continue
        t = os.readlink(p)
        if not t.startswith("/"):
            continue
        new = os.path.relpath(t, "/" + os.path.relpath(d, root) if rel != "." else "/")
        os.unlink(p)
        os.symlink(new, p)
        n += 1
print("relinked %d absolute symlinks in %s" % (n, root))
