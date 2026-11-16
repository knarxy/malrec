"""The end-to-end simulation's browser (`make sim-shots`): the app as a phone
and as a desktop browser, Firefox headless through Selenium. Per viewport:
the start page, each --search (its results, then the first hit's drawer: top,
its "Why"/"Is it for you?" section and the blend with the shown score),
and the first card's full reasoning; screenshots to --out, each drawer's
text printed.

Runs on the machine with the frontend (`make sim-ui`, the API through `make
sim-tunnel`), in its own venv (`make sim-shots` makes .venv-ui). Read the
screenshots, not the printout, for layout.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

VIEWPORTS = {"phone": (390, 844, True), "desktop": (1280, 1400, False)}
PHONE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 "
            "(KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1")


def browser(w: int, h: int, phone: bool) -> webdriver.Firefox:
    o = Options()
    o.add_argument("-headless")
    if phone:
        o.set_preference("general.useragent.override", PHONE_UA)
        o.set_preference("dom.w3c_touch_events.enabled", 1)
    d = webdriver.Firefox(options=o)
    d.set_window_rect(0, 0, w, h)
    return d


def visible(d, css: str) -> list:
    return [e for e in d.find_elements(By.CSS_SELECTOR, css) if e.is_displayed()]


def start(d, url: str) -> None:
    d.get(url)
    WebDriverWait(d, 90).until(EC.presence_of_element_located((By.CSS_SELECTOR, ".topbar")))
    WebDriverWait(d, 180).until(lambda d: d.find_elements(By.CSS_SELECTOR, ".card"))
    time.sleep(1.5)


def drawer(d, out: Path, name: str) -> None:
    """The open drawer: its top, then its first section, and its text."""
    WebDriverWait(d, 30).until(EC.presence_of_element_located((By.CSS_SELECTOR, ".drawer")))
    WebDriverWait(d, 60).until(lambda d: d.find_elements(By.CSS_SELECTOR, ".whypanel"))
    time.sleep(1.5)
    d.save_screenshot(str(out / f"{name}-drawer-top.png"))
    heads = d.find_elements(By.CSS_SELECTOR, ".drawer h3.section-h")
    if heads:
        d.execute_script("arguments[0].scrollIntoView({block: 'start'})", heads[0])
        time.sleep(0.6)
        d.save_screenshot(str(out / f"{name}-drawer-why.png"))
    weigh = d.find_elements(By.CSS_SELECTOR, ".drawer .whypanel .weigh")
    if weigh:                                       # the blend and the shown score's line
        d.execute_script("arguments[0].scrollIntoView({block: 'center'})", weigh[0])
        time.sleep(0.6)
        d.save_screenshot(str(out / f"{name}-drawer-weigh.png"))
    print(f"{name}: {d.find_element(By.CSS_SELECTOR, '.drawer').text.replace(chr(10), ' | ')}\n")
    d.find_element(By.CSS_SELECTOR, ".drawer .close").click()
    time.sleep(0.6)


def search(d, out: Path, name: str, q: str) -> None:
    boxes = visible(d, ".searchbox input")
    if not boxes:                                   # a phone: behind the bar's button
        buttons = visible(d, ".search-open")
        if not buttons:
            print(f"{name}: no search to be seen")
            return
        buttons[0].click()
        time.sleep(0.5)
        boxes = visible(d, ".searchbox input")
    boxes[0].click()
    boxes[0].clear()
    boxes[0].send_keys(q)
    WebDriverWait(d, 30).until(lambda d: visible(d, ".results button"))
    time.sleep(0.8)
    d.save_screenshot(str(out / f"{name}-results.png"))
    visible(d, ".results button")[0].click()
    drawer(d, out, name)


def first_card(d, out: Path, name: str) -> None:
    full = [b for b in visible(d, ".card button")
            if b.text.strip() in ("Ganze Begründung", "Full reasoning")]
    if full:
        full[0].click()
        drawer(d, out, name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5173/")
    ap.add_argument("--out", default="sim-shots")
    ap.add_argument("--search", action="append", default=[],
                    help="a query to look up (repeat); default: fairy tail")
    ap.add_argument("--only", choices=sorted(VIEWPORTS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for vp, (w, h, phone) in VIEWPORTS.items():
        if a.only and vp != a.only:
            continue
        d = browser(w, h, phone)
        try:
            start(d, a.url)
            d.save_screenshot(str(out / f"{vp}-home.png"))
            for q in a.search or ["fairy tail"]:
                search(d, out, f"{vp}-{q.replace(' ', '_')}", q)
            first_card(d, out, f"{vp}-card1")
        finally:
            d.quit()
    print(f"screenshots in {out}/")


if __name__ == "__main__":
    main()
