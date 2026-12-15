"""Capture README screenshots and the Ask demo video from a running dashboard.

Start the dashboard first (uv run streamlit run dashboard/Overview.py), then:

    uv run --no-project --with playwright --with pillow python scripts/capture_screenshots.py

Writes PNGs, ask-demo.gif and ask-demo.mp4 to docs/images/. Needs ffmpeg on PATH for the video.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageChops
from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
WIDTH = 1400
SIDEBAR = 320


def settle(page: Page, extra_ms: int = 2500) -> None:
    """Wait until Streamlit stops running and Plotly has drawn."""
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(800)
    page.locator("[data-testid='stStatusWidget']").wait_for(state="detached", timeout=180_000)
    page.wait_for_timeout(extra_ms)


def trim(path: Path, pad: int = 24) -> None:
    """Crop the empty white space below the content."""
    img = Image.open(path).convert("RGB")
    main = img.crop((SIDEBAR, 0, img.width, img.height))  # the sidebar is grey to the bottom
    bg = Image.new("RGB", main.size, main.getpixel((main.width - 5, main.height - 5)))
    box = ImageChops.difference(main, bg).getbbox()
    if box:
        img.crop((0, 0, img.width, min(img.height, box[3] + pad))).save(path)


def shoot_pages(page: Page, base: str, pages: dict[str, str], height: int) -> None:
    page.set_viewport_size({"width": WIDTH, "height": height})
    for name, route in pages.items():
        page.goto(f"{base}/{route}")
        settle(page)
        path = OUT / f"{name}.png"
        page.screenshot(path=str(path))
        trim(path)
        print("saved", path.name)


def record_ask(browser, base: str, question: str) -> None:
    video_dir = Path(tempfile.mkdtemp())
    ctx = browser.new_context(
        viewport={"width": 1280, "height": 860},
        record_video_dir=str(video_dir),
        record_video_size={"width": 1280, "height": 860},
    )
    page = ctx.new_page()
    t0 = time.monotonic()
    page.goto(f"{base}/Ask")
    settle(page, 800)
    t_ready = time.monotonic() - t0
    box = page.get_by_test_id("stChatInputTextArea")
    box.click()
    box.press_sequentially(question, delay=45)
    page.wait_for_timeout(400)
    box.press("Enter")
    t_sent = time.monotonic() - t0
    page.get_by_role("tab", name="Provenance graph").wait_for(timeout=300_000)
    t_done = time.monotonic() - t0
    page.wait_for_timeout(1500)
    # Show the answer first, then the graph below it.
    page.locator("[data-testid='stChatMessage']").last.evaluate("e => e.scrollIntoView()")
    page.wait_for_timeout(3000)
    page.get_by_role("tab", name="Provenance graph").evaluate(
        "e => e.scrollIntoView({behavior: 'smooth'})"
    )
    page.wait_for_timeout(3500)
    # Static shots of each tab while we are here.
    page.set_viewport_size({"width": 1280, "height": 860})
    page.screenshot(path=str(OUT / "ask-graph.png"))
    for tab, wait in [("Timeline", 3000), ("Chunks and scores", 3500)]:
        page.get_by_role("tab", name=tab).click()
        page.wait_for_timeout(wait)
        slug = "ask-" + tab.split()[0].lower()
        page.screenshot(path=str(OUT / f"{slug}.png"))
    page.get_by_role("tab", name="Provenance graph").click()
    page.wait_for_timeout(2500)
    ctx.close()
    webm = next(video_dir.glob("*.webm"))
    to_media(webm, start=max(t_ready - 0.3, 0), wait=(t_sent + 2.0, t_done - 0.5))
    shutil.rmtree(video_dir, ignore_errors=True)


def to_media(webm: Path, start: float, wait: tuple[float, float]) -> None:
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found; kept", webm)
        return
    gif, mp4 = OUT / "ask-demo.gif", OUT / "ask-demo.mp4"
    # Play the stretch where the LLM is thinking 8x faster so the clip stays short.
    a, b = wait
    if b - a > 1:
        graph = (
            f"[0:v]trim={start}:{a},setpts=PTS-STARTPTS[v0];"
            f"[0:v]trim={a}:{b},setpts=(PTS-STARTPTS)/8[v1];"
            f"[0:v]trim={b},setpts=PTS-STARTPTS[v2];"
            "[v0][v1][v2]concat=n=3:v=1,fps=12,scale=1280:-2,format=yuv420p[out]"
        )
    else:  # cached answer: nothing to speed up
        graph = f"[0:v]trim={start},setpts=PTS-STARTPTS,fps=12,scale=1280:-2,format=yuv420p[out]"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm), "-filter_complex", graph,
         "-map", "[out]", str(mp4)],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
         "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
         "[b][p]paletteuse=dither=bayer:bayer_scale=4", str(gif)],
        check=True,
    )  # fmt: skip
    print("saved", gif.name, mp4.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8501")
    parser.add_argument("--question", default="How did the Apollo 13 crew get back to Earth?")
    parser.add_argument("--skip-ask", action="store_true")
    parser.add_argument(
        "--pages",
        default="overview=,retrieval=Retrieval,generation=Generation,errors=Errors,judge=Judge",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pages = dict(item.split("=", 1) for item in args.pages.split(",") if item)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        shoot_pages(page, args.base, pages, height=3200)
        if not args.skip_ask:
            record_ask(browser, args.base, args.question)
        browser.close()


if __name__ == "__main__":
    main()
