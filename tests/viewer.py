"""Optional Playwright smoke test. Supply the SIA binary and optionally a Chromium path."""
import io
import re
from PIL import Image
import subprocess
import sys
from playwright.sync_api import sync_playwright


def toolbar(page):
    # Find the two white button backgrounds, independent of uptime width.
    image = Image.open(io.BytesIO(page.screenshot())).convert('RGB')
    for y in range(2, 14):
        line = ''.join('1' if min(image.getpixel((x,y))) > 205 else '0'
                       for x in range(image.width))
        spans = list(re.finditer('1{50,}', line))
        if len(spans) >= 2:
            return [(m.start()+m.end())//2 for m in spans]
    raise AssertionError("Toolbar buttons missing")


def download(page):
    with page.expect_download(timeout=15000) as event:
        page.mouse.click(toolbar(page)[1], 14)
    assert re.fullmatch(r"window-\d{14}\.csv", event.value.suggested_filename)
    return event.value.path().read_bytes()


with subprocess.Popen([sys.argv[1], '--headless', '--bind', '127.0.0.1', '--port', '0'],
                      stderr=subprocess.PIPE, text=True) as host:
    try:
        url = host.stderr.readline().split()[-1]
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=sys.argv[2] if len(sys.argv) > 2 else None,
                args=['--enable-unsafe-swiftshader', '--use-angle=swiftshader'])
            page = browser.new_page(viewport={'width': 1280, 'height': 920})
            errors = []
            page.on('pageerror', lambda error: errors.append(error))
            page.goto(url)
            page.wait_for_selector('#state', state='hidden')
            page.wait_for_timeout(3500)
            page.mouse.click(65, 320)
            page.wait_for_timeout(500)
            page.keyboard.press('Space')
            page.wait_for_timeout(650)
            first = download(page)
            page.wait_for_timeout(400)
            assert len(toolbar(page)) == 3
            page.mouse.click(toolbar(page)[2], 14)
            page.wait_for_timeout(400)
            assert len(toolbar(page)) == 2
            assert first.startswith(b'Elapsed s,') and len(first.splitlines()) > 1
            page.wait_for_timeout(2300)
            assert first == download(page)
            page.mouse.click(toolbar(page)[0], 14)
            page.wait_for_timeout(2200)
            assert first != download(page)
            assert not errors, errors
            browser.close()
            print('PASS browser pause, export and resume')
    finally:
        host.terminate()
