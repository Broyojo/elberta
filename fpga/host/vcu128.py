#!/usr/bin/env python3
"""Host side of the VCU128 SoC prototype (runs on the machine the board is plugged into; Python stdlib only).

The FPGA exposes, through the Xilinx XDMA driver (/dev/xdma0_*):
  H2C/C2H DMA, AXI address 0x0_0000_0000 + x   memory directly = SoC physical 0x8000_0000 + x (use while the SoC
                                                is in reset: these accesses bypass the SoC caches)
               AXI address 0x4_0000_0000 + p   the SoC front bus at physical address p (coherent through the L2;
                                                used while the SoC runs, e.g. for HTIF tohost/fromhost);
                                                0x1_0000_0000 + p in the first builds (status layout 0)
  user BAR (AXI-Lite)  0x0     GPIO ch1 out: [0] SoC reset (1 at power-up), [1] custom_boot, [7:4] LEDs
                       0x8     GPIO ch2 in : [0] memory ready, [1] PCIe link up, [2] SoC in reset, [3] custom_boot,
                                     [7:5] address layout (1: 4 GB DDR4, 2: 8 GB HBM + 4 GB DDR4)
                       0x10000 DDR4 ECC control registers
Commands:
  program BIT                  JTAG-program the FPGA, re-enumerate PCIe, load the XDMA driver
  status                       print the GPIO status bits
  run ELF [-t SEC]             reset, load an HTIF (Chipyard bare-metal / libgloss) ELF, boot, serve HTIF syscalls
                               (stdout) while mirroring the UART; exit code = program's exit code
  boot BIN|ELF [--at ADDR] [--load FILE@ADDR ...]   load raw images (e.g. OpenSBI fw_payload.bin at 0x80000000), boot,
                               then act as the UART console (stdin -> UART); --until REGEX stops when matched
  memtest [MB]                 DDR4 DMA write/read-back check and bandwidth (SoC held in reset)
  fbtest                       front-bus window read/write check
  uart                         console only
"""
import argparse, mmap, os, re, select, struct, subprocess, sys, termios, time, tty

DDR_BASE = 0x8000_0000
DEV = os.environ.get("XDMA_DEV", "/dev/xdma0")
UART = os.environ.get("SOC_UART", "")
PCI_DEV = os.environ.get("PCI_DEV", "0000:03:00.0")
PCI_PORT = os.environ.get("PCI_PORT", "0000:00:1d.4")   # the root port above it
DRIVER = os.path.expanduser(os.environ.get("XDMA_KO", "~/fpga/drivers/dma_ip_drivers/XDMA/linux-kernel/xdma/xdma.ko"))


class Soc:
    def __init__(self):
        self.h2c = os.open(DEV + "_h2c_0", os.O_WRONLY)
        self.c2h = os.open(DEV + "_c2h_0", os.O_RDONLY)
        fd = os.open(DEV + "_user", os.O_RDWR | os.O_SYNC)
        self.bar = mmap.mmap(fd, 1 << 20, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.layout = self.r32(0x8) >> 5 & 7
        self.fbus = 0x1_0000_0000 if self.layout == 0 else 0x4_0000_0000

    # ---- control GPIO
    def r32(self, off): return struct.unpack_from("<I", self.bar, off)[0]
    def w32(self, off, v): struct.pack_into("<I", self.bar, off, v & 0xFFFFFFFF)
    def ctrl(self, **bits):
        v = self.r32(0x0)
        for name, bit in (("reset", 0), ("boot", 1)):
            if name in bits: v = (v | (1 << bit)) if bits[name] else (v & ~(1 << bit))
        self.w32(0x0, v)
    def status(self):
        s = self.r32(0x8)
        return {"mem_ready": s & 1, "pcie_up": s >> 1 & 1, "soc_reset": s >> 2 & 1, "custom_boot": s >> 3 & 1,
                "uart_tx": s >> 4 & 1, "layout": s >> 5 & 7, "ddr_cal": s >> 8 & 1, "hbm0": s >> 9 & 1, "hbm1": s >> 10 & 1}

    # ---- memory
    def write(self, axi, data, chunk=8 << 20):
        mv = memoryview(data)
        for o in range(0, len(mv), chunk):
            n = os.pwrite(self.h2c, mv[o:o + chunk], axi + o)
            assert n == len(mv[o:o + chunk]), (hex(axi + o), n)
    def read(self, axi, n, chunk=8 << 20):
        out = bytearray()
        while len(out) < n:
            b = os.pread(self.c2h, min(chunk, n - len(out)), axi + len(out))
            assert b, hex(axi + len(out))
            out += b
        return bytes(out)
    def ddr_write(self, paddr, data): self.write(paddr - DDR_BASE, data)
    def ddr_read(self, paddr, n): return self.read(paddr - DDR_BASE, n)
    def fb_write(self, paddr, data): self.write(self.fbus + paddr, data)
    def fb_read(self, paddr, n): return self.read(self.fbus + paddr, n)
    def fb_r64(self, paddr): return struct.unpack("<Q", self.fb_read(paddr, 8))[0]
    def fb_w64(self, paddr, v): self.fb_write(paddr, struct.pack("<Q", v))

    def hold(self):
        self.ctrl(reset=1, boot=0)
        time.sleep(0.01)
    def release(self):
        self.ctrl(boot=1)
        self.ctrl(reset=0)


# ---- ELF64 (little-endian RISC-V) loader
def elf_load(path):
    d = open(path, "rb").read()
    assert d[:4] == b"\x7fELF" and d[4] == 2, "not an ELF64"
    (e_entry, e_phoff, e_shoff) = struct.unpack_from("<QQQ", d, 24)
    (e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from("<HHHHH", d, 54)
    segs = []
    for i in range(e_phnum):
        p_type, _, p_off, _, p_paddr, p_filesz, p_memsz, _ = struct.unpack_from("<IIQQQQQQ", d, e_phoff + i * e_phentsize)
        if p_type == 1 and p_memsz:
            segs.append((p_paddr, d[p_off:p_off + p_filesz] + bytes(p_memsz - p_filesz)))
    syms = {}
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", d, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    for sh in shdrs:
        if sh[1] == 2:  # SHT_SYMTAB
            strtab = shdrs[sh[6]]
            for o in range(sh[4], sh[4] + sh[5], 24):
                st_name, _, _, _, st_value, _ = struct.unpack_from("<IBBHQQ", d, o)
                if st_name:
                    s = d[strtab[4] + st_name:d.index(b"\0", strtab[4] + st_name)].decode()
                    syms[s] = st_value
    return e_entry, segs, syms


# ---- UART
def uart_path():
    if UART: return UART
    byid = "/dev/serial/by-id"
    if os.path.isdir(byid):
        for n in sorted(os.listdir(byid)):
            if "if01" in n: return os.path.join(byid, n)   # FT4232H channel B = USB UART0 (channel A is JTAG)
    return "/dev/ttyUSB1"

def uart_open(baud=115200):
    fd = os.open(uart_path(), os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    a = termios.tcgetattr(fd)
    a[0] = 0; a[1] = 0; a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; a[3] = 0
    rate = getattr(termios, "B%d" % baud)
    a[4] = a[5] = rate
    a[6][termios.VMIN] = 0; a[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd

def uart_drain(fd, out=sys.stdout.buffer):
    got = b""
    while True:
        try: b = os.read(fd, 4096)
        except BlockingIOError: b = b""
        if not b: break
        got += b
    if got:
        out.write(got); out.flush()
    return got


# ---- HTIF (riscv-pk / libgloss "magic memory" syscalls)
SYS_write, SYS_exit, SYS_fstat, SYS_close, SYS_brk = 64, 93, 80, 57, 214

def htif_serve(soc, tohost, fromhost, uart, timeout):
    t0 = time.time(); last_uart = b""
    while True:
        if uart is not None: uart_drain(uart)
        th = soc.fb_r64(tohost)
        if th:
            soc.fb_w64(tohost, 0)
            dev, cmd, payload = th >> 56, (th >> 48) & 0xFF, th & ((1 << 48) - 1)
            if dev == 0 and cmd == 0:
                if payload & 1:
                    return payload >> 1
                mm = struct.unpack("<8q", soc.fb_read(payload, 64))
                n, a = mm[0], mm[1:]
                if n == SYS_write and a[0] in (1, 2):
                    buf = soc.fb_read(a[1], a[2]) if a[2] else b""
                    (sys.stdout.buffer if a[0] == 1 else sys.stderr.buffer).write(buf); sys.stdout.buffer.flush()
                    ret = a[2]
                elif n == SYS_exit:
                    return a[0]
                elif n in (SYS_close,):
                    ret = 0
                else:
                    ret = -38  # ENOSYS
                soc.fb_w64(payload, ret & ((1 << 64) - 1))
                soc.fb_w64(fromhost, 1)
            elif dev == 1 and cmd == 1:
                sys.stdout.buffer.write(bytes([payload & 0xFF])); sys.stdout.buffer.flush()
                soc.fb_w64(fromhost, (1 << 56) | (1 << 48))
            else:
                print(f"[htif] unknown tohost {th:#x}", file=sys.stderr)
        elif time.time() - t0 > timeout:
            print(f"[htif] timeout after {timeout} s", file=sys.stderr)
            return 124
        else:
            time.sleep(0.0005)


def pci_rescan():
    """Remove the root port (with the device) and rescan, so that the kernel re-sizes the port's memory window
    for the BARs of the newly loaded design (the firmware's window only fits the design present at boot)."""
    subprocess.run("sudo rmmod xdma 2>/dev/null", shell=True)
    for d in (PCI_DEV, PCI_PORT):
        if os.path.exists(f"/sys/bus/pci/devices/{d}"):
            subprocess.run(f"echo 1 | sudo tee /sys/bus/pci/devices/{d}/remove >/dev/null", shell=True, check=True)
    time.sleep(0.5)
    subprocess.run("echo 1 | sudo tee /sys/bus/pci/rescan >/dev/null", shell=True, check=True)
    time.sleep(0.5)

def driver_load():
    subprocess.run(f"sudo insmod {DRIVER} poll_mode=1", shell=True, check=True)
    time.sleep(0.5)
    subprocess.run(f"sudo chmod 666 {DEV}_*", shell=True, check=True)

def cmd_program(a):
    subprocess.run("sudo rmmod xdma 2>/dev/null", shell=True)
    if os.path.exists(f"/sys/bus/pci/devices/{PCI_DEV}"):
        subprocess.run(f"echo 1 | sudo tee /sys/bus/pci/devices/{PCI_DEV}/remove >/dev/null", shell=True, check=True)
    subprocess.run(["openFPGALoader", "-b", "vcu128", "--freq", "15000000", a.bit], check=True)
    time.sleep(1.0)
    pci_rescan()
    out = subprocess.run("lspci -d 10ee: -nn", shell=True, capture_output=True, text=True).stdout.strip()
    print("PCIe:", out or "(no Xilinx device after rescan)")
    if out:
        driver_load()
        print(subprocess.run(f"ls {DEV}_*", shell=True, capture_output=True, text=True).stdout.split())

def cmd_status(a):
    print(Soc().status())

def cmd_memtest(a):
    soc = Soc(); soc.hold()
    n = a.mb << 20
    data = os.urandom(n)
    t = time.time(); soc.write(0, data); tw = time.time() - t
    t = time.time(); back = soc.read(0, n); tr = time.time() - t
    ok = back == data
    print(f"DDR4 {a.mb} MB: write {n / tw / 1e6:.0f} MB/s, read {n / tr / 1e6:.0f} MB/s, {'OK' if ok else 'MISMATCH'}")
    if not ok:
        bad = next(i for i in range(n) if back[i] != data[i]); print(f"first mismatch at {bad:#x}")
    hi = (4 << 30) - n   # top of the 4 GB
    soc.write(hi, data[:1 << 20]); print("top-of-DDR 1 MB:", "OK" if soc.read(hi, 1 << 20) == data[:1 << 20] else "MISMATCH")
    return 0 if ok else 1

def cmd_fbtest(a):
    soc = Soc()
    v0 = soc.fb_r64(0x8000_0000)
    soc.fb_w64(0x8000_0000, 0x0123_4567_89AB_CDEF)
    v1 = soc.fb_r64(0x8000_0000)
    print(f"front bus @0x80000000: read {v0:#018x}, after write {v1:#018x}")

def cmd_run(a):
    soc = Soc(); st = soc.status()
    assert st["mem_ready"], st
    entry, segs, syms = elf_load(a.elf)
    soc.hold()
    t = time.time(); total = 0
    for paddr, data in segs:
        soc.ddr_write(paddr, data); total += len(data)
    for k in ("tohost", "fromhost"):
        if k in syms: soc.ddr_write(syms[k], bytes(8))
    print(f"[host] loaded {total / 1e6:.1f} MB in {time.time() - t:.2f} s; entry {entry:#x}", file=sys.stderr)
    uart = uart_open(a.baud) if not a.no_uart else None
    soc.release()
    t = time.time()
    rc = htif_serve(soc, syms["tohost"], syms["fromhost"], uart, a.timeout)
    if uart is not None: time.sleep(0.2); uart_drain(uart)
    print(f"[host] exit {rc} after {time.time() - t:.2f} s", file=sys.stderr)
    soc.hold()
    return rc

def cmd_boot(a):
    soc = Soc(); soc.hold()
    loads = [(int(a.at, 0), a.bin)] + [(int(x.split("@")[1], 0), x.split("@")[0]) for x in a.load]
    for addr, f in loads:
        t = time.time()
        if open(f, "rb").read(4) == b"\x7fELF":   # ELF: its own load addresses
            segs = elf_load(f)[1]
        else:
            segs = [(addr, open(f, "rb").read())]
        for p, d in segs: soc.ddr_write(p, d)
        print(f"[host] {f}: {sum(len(d) for _, d in segs) / 1e6:.1f} MB at {segs[0][0]:#x} ({time.time() - t:.2f} s)", file=sys.stderr)
    uart = uart_open(a.baud)
    soc.release()
    rc = console(uart, a.until, a.timeout)
    # --send: commands typed into the console after --until matched, each followed by a marker it waits for
    for i, c in enumerate(a.send):
        # typed slowly: console input is polled through SBI getchar from an 8-entry UART receive FIFO
        # (the hvc driver slows its polling while input is idle: one character, a pause, then the rest)
        line = (c + f'; echo __do""ne{i}__\n').encode()   # the echoed line does not match the marker
        for k, ch in enumerate(line):
            os.write(uart, bytes([ch])); time.sleep(2.5 if k == 0 else 0.02)
        rc = console(uart, f"__done{i}__\r?\n", a.send_timeout)
    return rc

def console(uart, until=None, timeout=None):
    t0 = time.time(); buf = b""
    interactive = sys.stdin.isatty()
    old = termios.tcgetattr(0) if interactive else None
    if interactive: tty.setcbreak(0)
    try:
        while True:
            r, _, _ = select.select([uart] + ([0] if interactive else []), [], [], 0.2)
            if uart in r:
                g = uart_drain(uart); buf = (buf + g)[-65536:]
                if until and re.search(until.encode(), buf): return 0
            if 0 in r:
                os.write(uart, os.read(0, 256))
            if timeout and time.time() - t0 > timeout:
                print(f"\n[host] console timeout {timeout} s", file=sys.stderr); return 124
    except KeyboardInterrupt:
        return 130
    finally:
        if old: termios.tcsetattr(0, termios.TCSADRAIN, old)

def cmd_uart(a):
    return console(uart_open(a.baud), a.until, a.timeout)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("program"); x.add_argument("bit"); x.set_defaults(f=cmd_program)
    x = s.add_parser("status"); x.set_defaults(f=cmd_status)
    x = s.add_parser("memtest"); x.add_argument("mb", nargs="?", type=int, default=256); x.set_defaults(f=cmd_memtest)
    x = s.add_parser("fbtest"); x.set_defaults(f=cmd_fbtest)
    x = s.add_parser("run"); x.add_argument("elf"); x.add_argument("-t", "--timeout", type=float, default=600)
    x.add_argument("--baud", type=int, default=115200); x.add_argument("--no-uart", action="store_true"); x.set_defaults(f=cmd_run)
    x = s.add_parser("boot"); x.add_argument("bin"); x.add_argument("--at", default="0x80000000")
    x.add_argument("--load", action="append", default=[]); x.add_argument("--until"); x.add_argument("-t", "--timeout", type=float)
    x.add_argument("--send", action="append", default=[], help="shell command to run after --until (repeatable)")
    x.add_argument("--send-timeout", type=float, default=7200)
    x.add_argument("--baud", type=int, default=115200); x.set_defaults(f=cmd_boot)
    x = s.add_parser("uart"); x.add_argument("--until"); x.add_argument("-t", "--timeout", type=float)
    x.add_argument("--baud", type=int, default=115200); x.set_defaults(f=cmd_uart)
    a = p.parse_args()
    sys.exit(a.f(a) or 0)

if __name__ == "__main__":
    main()
