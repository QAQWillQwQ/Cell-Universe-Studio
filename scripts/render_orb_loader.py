#!/usr/bin/env python3
"""Render the supplied Uiverse CSS offline; the shipped app needs no browser.

Chrome uses a disposable profile and a CDP pipe, never a user browser profile
or a listening debugging port. All eight original CSS animations are paused at
deterministic times. The output is a transparent PNG sequence played by Qt.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src/celluniverse_napari_app/resources/loader"


class ChromePipe:
    def __init__(self, chrome: Path, profile: Path, log):
        chrome_read, self.write_fd = os.pipe()
        self.read_fd, chrome_write = os.pipe()
        # Do the fd remapping in a tiny child before exec, so close_fds cannot
        # discard Chrome's required fd 3/4. It also avoids preexec_fn in a
        # threaded application. This asset builder runs on macOS/Linux only.
        wrapper = (
            "import os,sys; r,w=int(sys.argv[1]),int(sys.argv[2]); "
            "os.dup2(r,3); os.dup2(w,4); "
            "os.set_inheritable(3,True); os.set_inheritable(4,True); "
            "os.execv(sys.argv[3],sys.argv[3:])"
        )
        args = [str(chrome), "--headless=new", "--remote-debugging-pipe",
                f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
                "--disable-background-networking", "--disable-component-update",
                "--disable-sync", "--disable-extensions", "--disable-features=Translate",
                "--metrics-recording-only", "--mute-audio", "--disable-gpu",
                "--disable-crash-reporter", "--disable-breakpad", "about:blank"]
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-c", wrapper, str(chrome_read), str(chrome_write), *args],
                pass_fds=(chrome_read, chrome_write), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=log,
            )
        finally:
            os.close(chrome_read)
            os.close(chrome_write)
        self.buffer = bytearray()
        self.serial = 0
        self.session = None

    def call(self, method, params=None, *, session=True, timeout=30):
        self.serial += 1
        identifier = self.serial
        message = {"id": identifier, "method": method, "params": params or {}}
        if session and self.session:
            message["sessionId"] = self.session
        payload = json.dumps(message, separators=(",", ":")).encode() + b"\x00"
        offset = 0
        while offset < len(payload):
            offset += os.write(self.write_fd, payload[offset:])
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            while b"\x00" in self.buffer:
                packet, _, rest = self.buffer.partition(b"\x00")
                self.buffer = bytearray(rest)
                if not packet:
                    continue
                response = json.loads(packet)
                if response.get("id") == identifier:
                    if "error" in response:
                        raise RuntimeError(f"{method}: {response['error']}")
                    return response.get("result", {})
            remaining = max(0, deadline - time.monotonic())
            ready, _, _ = select.select([self.read_fd], [], [], min(1, remaining))
            if ready:
                chunk = os.read(self.read_fd, 1024 * 1024)
                if not chunk:
                    raise RuntimeError(f"Chrome pipe closed during {method}; exit={self.process.poll()}")
                self.buffer.extend(chunk)
            elif self.process.poll() is not None:
                raise RuntimeError(f"Chrome exited during {method}; exit={self.process.returncode}")
        raise TimeoutError(f"Chrome did not complete {method} in {timeout}s")

    def evaluate(self, expression):
        result = self.call("Runtime.evaluate", {"expression": expression, "awaitPromise": True,
                                               "returnByValue": True})
        if result.get("exceptionDetails"):
            raise RuntimeError(str(result["exceptionDetails"]))
        return result.get("result", {}).get("value")

    def close(self):
        try:
            if self.process.poll() is None:
                try:
                    self.call("Browser.close", session=False, timeout=3)
                except (OSError, RuntimeError, TimeoutError):
                    pass
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    self.process.wait(timeout=5)
        finally:
            os.close(self.read_fd)
            os.close(self.write_fd)


def png_information(data):
    from PIL import Image
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    alpha = image.getchannel("A")
    edges = [alpha.crop((0, 0, image.width, 1)), alpha.crop((0, image.height - 1, image.width, image.height)),
             alpha.crop((0, 0, 1, image.height)), alpha.crop((image.width - 1, 0, image.width, image.height))]
    return {"width": image.width, "height": image.height, "alpha_range": alpha.getextrema(),
            "edge_alpha_max": max(edge.getextrema()[1] for edge in edges),
            "visible_bounds": alpha.getbbox()}


def render(chrome, *, count, fps, css_size, scale, output, metadata):
    html = ASSETS / "orb.html"
    if not html.is_file():
        raise FileNotFoundError(html)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="studio_orb_capture_") as temporary:
        capture = Path(temporary)
        with (capture / "chrome.log").open("wb") as log:
            browser = ChromePipe(chrome, capture / "profile", log)
            try:
                version = browser.call("Browser.getVersion", session=False)
                target = browser.call("Target.createTarget", {"url": "about:blank"}, session=False)["targetId"]
                browser.session = browser.call("Target.attachToTarget", {"targetId": target, "flatten": True}, session=False)["sessionId"]
                browser.call("Page.enable")
                browser.call("Runtime.enable")
                browser.call("Emulation.setDeviceMetricsOverride", {
                    "width": css_size, "height": css_size, "deviceScaleFactor": scale, "mobile": False})
                browser.call("Emulation.setDefaultBackgroundColorOverride", {"color": {"r": 0, "g": 0, "b": 0, "a": 0}})
                browser.call("Page.navigate", {"url": html.as_uri()})
                deadline = time.monotonic() + 10
                while browser.evaluate("document.readyState") != "complete":
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Loader HTML did not finish loading")
                    time.sleep(0.02)
                animations = browser.evaluate("""(async()=>{
                    document.documentElement.style.width = '""" + str(css_size) + """px';
                    document.documentElement.style.height = '""" + str(css_size) + """px';
                    document.body.style.width = '""" + str(css_size) + """px';
                    document.body.style.height = '""" + str(css_size) + """px';
                    const all = document.getAnimations();
                    for (const animation of all) animation.pause();
                    await Promise.all(all.map(animation => animation.ready));
                    window.studioOrbAnimations = all;
                    return all.map(animation => ({name: animation.animationName,
                        duration: animation.effect.getTiming().duration,
                        delay: animation.effect.getTiming().delay,
                        direction: animation.effect.getTiming().direction}));
                })()""")
                if len(animations) != 8:
                    raise RuntimeError(f"Expected 8 source CSS animations; Chrome exposed {animations}")
                output.parent.mkdir(parents=True, exist_ok=True)
                records = []
                max_edge = 0
                # PNGs are already compressed. Storing avoids a second costly
                # compression pass and makes random frame reads inexpensive.
                with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
                    for index in range(count):
                        timestamp = index * 1000 / fps
                        browser.evaluate("""(async()=>{
                            for(const animation of window.studioOrbAnimations) animation.currentTime = """ + repr(timestamp) + """;
                            await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
                            return true;
                        })()""")
                        screenshot = browser.call("Page.captureScreenshot", {
                            "format": "png", "fromSurface": True, "captureBeyondViewport": False})
                        data = base64.b64decode(screenshot["data"], validate=True)
                        info = png_information(data)
                        if (info["width"], info["height"]) != (round(css_size * scale), round(css_size * scale)):
                            raise RuntimeError(f"Unexpected screenshot dimensions: {info}")
                        if info["alpha_range"][0] != 0:
                            raise RuntimeError("Loader screenshot is not transparent")
                        max_edge = max(max_edge, info["edge_alpha_max"])
                        name = f"frame_{index:03d}.png"
                        entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                        entry.compress_type = zipfile.ZIP_STORED
                        archive.writestr(entry, data)
                        records.append({"name": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
                        if index % 30 == 0 or index == count - 1:
                            print(f"Captured {index + 1}/{count}: {info}, elapsed={time.monotonic()-started:.1f}s", flush=True)
                document = {"schema": "studio_orb_loader_v1", "source": "orb.html",
                            "source_sha256": hashlib.sha256(html.read_bytes()).hexdigest(),
                            "archive": output.name, "archive_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                            "frame_count": count, "fps": fps, "duration_seconds": count / fps,
                            "width": round(css_size * scale), "height": round(css_size * scale),
                            "css_width": css_size, "css_height": css_size, "device_scale_factor": scale,
                            "transparent": True, "edge_alpha_max": max_edge, "animations": animations,
                            "renderer": version, "browser_rendered": True,
                            "attribution": "Uiverse.io by andrew-manzyk; source supplied by Studio user",
                            "frames": records}
                metadata.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(f"Ready: {output} ({output.stat().st_size} bytes), metadata={metadata}", flush=True)
            except BaseException:
                log.flush()
                print((capture / "chrome.log").read_text(encoding="utf-8", errors="replace")[-6000:], file=sys.stderr)
                raise
            finally:
                browser.close()


def pdf_probe(output: Path, css_size: int):
    """Check the CPU print route without constructing/showing a WebEngineView."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = "--no-sandbox --disable-gpu --disable-gpu-compositing"
    os.environ["QTWEBENGINE_DISABLE_SANDBOX"] = "1"
    os.environ.pop("QT_OPENGL", None)
    from PyQt5 import QtCore, QtGui, QtWidgets, QtWebEngineWidgets
    app = QtWidgets.QApplication([])
    page = QtWebEngineWidgets.QWebEnginePage()
    page.setBackgroundColor(QtGui.QColor(0, 0, 0, 0))
    page.settings().setAttribute(QtWebEngineWidgets.QWebEngineSettings.PrintElementBackgrounds, True)
    result = {"saved": False}

    def completed(data):
        if data:
            output.write_bytes(bytes(data))
            result["saved"] = True
            print(f"PDF captured: {output}, {len(data)} bytes", flush=True)
        app.quit()

    def print_frame(_value):
        layout = QtGui.QPageLayout(QtGui.QPageSize(QtCore.QSizeF(css_size * 25.4 / 96, css_size * 25.4 / 96),
                                                 QtGui.QPageSize.Millimeter),
                                   QtGui.QPageLayout.Portrait, QtCore.QMarginsF(0, 0, 0, 0))
        page.printToPdf(completed, layout)

    def loaded(ok):
        print(f"Page-only CPU print load completed: {ok}", flush=True)
        if not ok:
            app.quit()
            return
        page.runJavaScript("document.getAnimations().forEach(a=>{a.pause();a.currentTime=0}); true", print_frame)

    page.loadFinished.connect(loaded)
    page.load(QtCore.QUrl.fromLocalFile(str(ASSETS / "orb.html")))
    QtCore.QTimer.singleShot(15000, app.quit)
    app.exec_()
    if not result["saved"]:
        raise RuntimeError("Page-only CPU print did not produce a PDF")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome", type=Path, default=Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"))
    parser.add_argument("--frames", type=int, default=360)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--css-size", type=int, default=200)
    parser.add_argument("--scale", type=float, default=2)
    parser.add_argument("--output", type=Path, default=ASSETS / "orb_frames.zip")
    parser.add_argument("--metadata", type=Path, default=ASSETS / "orb_metadata.json")
    parser.add_argument("--pdf-probe", type=Path, help="Try a page-only Qt Chromium CPU PDF capture, without a GL view")
    args = parser.parse_args()
    if args.pdf_probe:
        pdf_probe(args.pdf_probe, args.css_size)
        return
    if os.name != "posix":
        parser.error("The offline Chrome pipe capture helper requires macOS or Linux; bundled frames work on Windows too.")
    if not args.chrome.is_file() or min(args.frames, args.fps, args.css_size, args.scale) <= 0:
        parser.error("Choose an installed Chrome executable and positive capture settings.")
    render(args.chrome, count=args.frames, fps=args.fps, css_size=args.css_size, scale=args.scale,
           output=args.output, metadata=args.metadata)


if __name__ == "__main__":
    main()
