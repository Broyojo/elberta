"""Launch video (square, 1080 x 1080, 30 fps) rendered from the project page.

  python3 -m http.server 8765 --directory docs &
  python paper/video/make_video.py OUT.mp4 [--terminal CLIP.mp4]

Scenes, each captured frame by frame under Playwright's fake clock so every speed is the page's own:
  1. the 28 nm test chip growing: real placement, then real routing (2x speed)
  2. the FPGA prototype: the setup photo, or with --terminal a screen recording of the board (Linux, npu-llm,
     tokens checked), which is cut in as is (speed it up beforehand and say so in its caption)
  3. one agent: the chip against an M4 Mac mini (projected speed vs measured, real Qwen3.5-9B output)
  4. 32 agents served at once
  5. end card with the headline numbers and the page address
Cross-fades of 8 frames join the scenes. Needs playwright (Python) and ffmpeg."""
import argparse
import os
import shutil
import subprocess
import tempfile

from PIL import Image
from playwright.sync_api import sync_playwright

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FPS, W, SCALE, FADE = 30, 720, 1.5, 8
BASE = "http://127.0.0.1:8765/"

# the page with everything hidden but one element; injected before the page's scripts run, so the chip figure and
# the demo see their final layout. Captions sit on top of it.
COMMON = """
header.top, .figures, .foot, section, footer, .demo-note, .demo-head .replay { display: none !important; }
html, body { background: var(--paper) !important; overflow: hidden !important; }
body { padding: 0 !important; }
.wrap { max-width: none !important; padding: 0 34px; }
#vtop { position: fixed; left: 34px; right: 34px; top: 26px; z-index: 50; }
#vtop .k { font: 600 13px/1 var(--body); letter-spacing: 0.08em; text-transform: uppercase; color: var(--teal); }
#vtop .h { font: 700 31px/1.12 var(--display); letter-spacing: -0.02em; color: var(--ink); margin-top: 8px; }
#vbot { position: fixed; left: 0; right: 0; bottom: 0; z-index: 50; padding: 12px 34px 20px; background: var(--paper);
  font: 400 15px/1.35 var(--body); color: var(--ink2); }
"""
SCENE_CSS = {
    "chip": """
.title, #demo { display: none !important; }
.hero { display: flex !important; justify-content: center; align-items: center; height: 1080px; padding: 0 !important; }
.chipfig { display: block !important; width: 700px; margin-top: 70px; }
.chipfig figcaption { display: none; }
""",
    "demo": """
.hero { display: none !important; }
#demo { margin-top: 108px !important; box-shadow: none !important; }
.demo-body { padding: 12px !important; }
.race { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important; gap: 10px !important; }
.out { height: 372px !important; font-size: 11.5px !important; line-height: 1.5 !important; padding: 10px !important; }
.lane-head { padding: 8px 10px !important; }
.lane-head .who small { display: none; }
.prompt { font-size: 13px !important; margin-bottom: 10px !important; }
.grid32 { grid-template-columns: repeat(8, minmax(0, 1fr)) !important; gap: 5px !important; }
.agent { height: 78px !important; font-size: 8px !important; padding: 5px !important; }
.agent .q { font-size: 8.5px !important; }
.agg { grid-template-columns: repeat(4, minmax(0, 1fr)) !important; gap: 8px !important; margin-bottom: 10px !important; }
.agg div { padding: 8px 10px !important; }
.agg .v { font-size: 22px !important; }
.agg .k { font-size: 11px !important; }
""",
}
CAPTIONS = """
(([k, h, b]) => {
  for (const id of ['vtop', 'vbot']) document.getElementById(id)?.remove();
  const t = document.createElement('div'); t.id = 'vtop';
  t.innerHTML = `<div class="k">${k}</div><div class="h">${h}</div>`;
  const f = document.createElement('div'); f.id = 'vbot'; f.textContent = b;
  document.body.append(t, f);
})"""


class Frames:
    def __init__(self, d):
        self.d, self.n, self.last = d, 0, None

    def scene(self, page, seconds, step_ms=None, each=None):
        """Capture `seconds` of video; the page clock advances `step_ms` per frame (default real time)."""
        step = step_ms or 1000 // FPS
        for i in range(int(seconds * FPS)):
            if each:
                each(i / FPS)
            page.clock.run_for(step)
            path = os.path.join(self.d, f"f{self.n:05d}.png")
            page.screenshot(path=path)
            if i < FADE and self.last is not None:  # cross-fade from the previous scene's last frame
                a = Image.open(self.last).convert("RGB")
                b = Image.open(path).convert("RGB")
                Image.blend(a, b, (i + 1) / (FADE + 1)).save(path)
            self.n += 1
        self.last = os.path.join(self.d, f"f{self.n - 1:05d}.png")


def page_for(browser, scene, url=BASE + "index.html"):
    """The page with one scene's styles, added after load. The chip figure starts only if it is visible at load,
    which needs a viewport wider than 1000 px, so that scene renders at 1080 px with captions zoomed to match."""
    chip = scene == "chip"
    pg = browser.new_page(viewport={"width": 1080 if chip else W, "height": 1080 if chip else W},
                          device_scale_factor=1 if chip else SCALE)
    pg.clock.install(time=1_800_000_000_000)
    pg.clock.pause_at(1_800_000_000_000 + 1)  # paused before load: the page's animations start at the first frame, and time
    pg.goto(url, wait_until="networkidle")  # moves only with run_for
    pg.add_style_tag(content=COMMON + SCENE_CSS[scene] + ("#vtop, #vbot { zoom: 1.5; }" if chip else ""))
    pg.evaluate("document.fonts.ready")
    return pg


def html_page(browser, html):
    pg = browser.new_page(viewport={"width": W, "height": W}, device_scale_factor=SCALE)
    pg.clock.install(time=1_800_000_000_000)
    pg.clock.pause_at(1_800_000_000_000 + 1)
    pg.goto(BASE + "index.html", wait_until="networkidle")  # same origin and fonts as the page
    pg.evaluate("""(h) => { document.head.querySelectorAll('script').forEach(s => s.remove());
                           document.body.innerHTML = h; }""", html)
    pg.add_style_tag(content=COMMON)
    pg.evaluate("document.fonts.ready")
    return pg


PHOTO = f"""
<div style="position:fixed;inset:0;background:var(--paper);display:flex;align-items:center;justify-content:center;overflow:hidden">
  <img id="ph" src="{BASE}static/img/fpga_setup.jpg" style="width:660px;border-radius:10px;margin-top:70px;transform-origin:50% 45%">
</div>"""
END = """
<div style="position:fixed;inset:0;background:var(--paper);display:flex;flex-direction:column;justify-content:center;padding:0 56px;gap:22px">
  <div style="font:600 14px/1 var(--body);letter-spacing:.08em;text-transform:uppercase;color:var(--teal)">Elberta · open RISC-V SoC · projected, 4 nm</div>
  <div style="font:750 46px/1.08 var(--display);letter-spacing:-.025em;color:var(--ink)">32 agents at 44 tok/s each<br>for $0.0055 per million tokens</div>
  <div style="font:400 21px/1.45 var(--body);color:var(--ink2)">9× faster and 11× cheaper per token than a Mac mini.<br>Boots Linux. Runs Qwen3.5-9B on an FPGA, token-exact.</div>
  <div style="font:600 20px/1 var(--mono);color:var(--ink);margin-top:10px">broyojo.com/edge-llm-soc</div>
</div>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--terminal", help="screen recording of the FPGA board for scene 2")
    a = ap.parse_args()
    d = tempfile.mkdtemp(prefix="video_frames_")
    fr = Frames(d)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, headless=True)
        # 1. the chip grows (the figure's 13 s cycle: placement 0.5-4.5 s, routing 5-9 s), at 2x
        pg = page_for(b, "chip")
        pg.evaluate(CAPTIONS, ["The Elberta test chip, placed and routed (28 nm)", "1.66 M cells, 4.2 M wires",
                               "Real layout of our Linux-capable test chip (2.8 × 2.8 mm), shown growing at 2× speed."])
        pg.clock.run_for(1300)  # open partway into placement: the first frame is the post's thumbnail
        fr.scene(pg, 4.2, step_ms=2 * 1000 // FPS)
        pg.close()
        # 2. the FPGA prototype (photo with a slow zoom; a terminal recording replaces it when given)
        if not a.terminal:
            pg = html_page(b, PHOTO)
            pg.evaluate(CAPTIONS, ["It runs today, on an FPGA", "Linux, PyTorch and Qwen3.5-9B on our RTL",
                                   "AMD VCU128 board in a laptop's M.2 slot. Tokens match the reference exactly."])
            fr.scene(pg, 3.2, each=lambda t: pg.evaluate(f"document.getElementById('ph').style.transform='scale({1 + 0.05 * t / 3.2})'"))
            pg.close()
        # 3 and 4. the streaming demo: one agent against the M4 Mac mini, then 32 agents
        pg = page_for(b, "demo")
        pg.clock.run_for(800)  # the page's own start-when-visible timer fires first
        pg.click("#tabOne")
        pg.evaluate(CAPTIONS, ["One agent · Qwen3.5-9B", "139 tok/s against 21 on a Mac mini",
                               "Projected speed of our 4 nm design, replaying real model output. The M4 Mac mini runs at the rate we measured."])
        fr.scene(pg, 8.0)
        pg.click("#tabMany")
        pg.evaluate(CAPTIONS, ["32 agents at once", "Every weight read serves all 32",
                               "Projected speed of our 4 nm design, replaying real Qwen3.5-9B output."])
        fr.scene(pg, 7.0)
        pg.close()
        # 5. end card
        pg = html_page(b, END)
        fr.scene(pg, 3.5)
        pg.close()
        b.close()
    tmp = a.out + ".main.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(d, "f%05d.png"),
                    "-vf", "scale=1080:1080:flags=lanczos", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp], check=True)
    shutil.rmtree(d)
    os.replace(tmp, a.out)
    print("wrote", a.out, fr.n, "frames,", round(fr.n / FPS, 1), "s")


if __name__ == "__main__":
    main()
