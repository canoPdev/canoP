# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Screenshots of the tutorial of canoP studio (docs/tutorial/images/), taken with Playwright.

    python docs/tutorial/screenshots.py --clone <clone> --port <port> [build] [run] [campaign]

Page 3 (campaign) submits the 5 runs of the convergence campaign to Slurm, with the sbatch launcher
and 16 OpenMP threads per run, and waits for them (about 10 minutes on 16 cores).

canoP studio must run, in English, from the canoP clone <clone> (its settings, key and build in that
clone) on this machine at http://localhost:<port>. The script drives the page as a user would and
saves the images at twice the resolution of the page, as WebP, in docs/tutorial/images/.

Before each capture the page shows neutral values: the path of the clone becomes ``~/canoP``, the
user name ``user``, the host ``login``, the paths of the software of the cluster ``/opt/...`` and
the environment modules a generic line. Only what the browser shows is changed, not the studio.

Needs the Python packages playwright (with its Chromium: ``python -m playwright install chromium``)
and pillow. On a cluster login node, unset DISPLAY (with X11 forwarding Chromium disables WebGL,
which the view of the results needs); Chromium may also need libraries of the distribution that the
node lacks (libgbm): extract them from the packages of the distribution and add them to
LD_LIBRARY_PATH.
"""
import argparse
import glob
import io
import os
import re
import socket
import time

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
GENERIC_ENV = "module load gcc cmake openmpi hdf5 python\nexport CC=gcc CXX=g++"

NEUTRAL_JS = """([pairs, env]) => {
  const subst = (s) => { for (const [re, to] of pairs) s = s.replace(new RegExp(re, 'g'), to); return s; };
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const t = subst(n.nodeValue);
    if (t !== n.nodeValue) n.nodeValue = t;
  }
  for (const e of document.querySelectorAll('input, textarea')) {
    const label = (e.closest('.v-input') || e).innerText || '';
    if (e.tagName === 'TEXTAREA' && /environment/i.test(label)) e.value = env;
    else if (e.value) e.value = subst(e.value);
    if (e.placeholder) e.placeholder = subst(e.placeholder);
  }
  for (const e of document.querySelectorAll('[title]')) e.title = subst(e.title);
}"""


class Shots:
    """A page of the studio and the captures of its tutorial."""

    def __init__(self, page, clone, out, quality):
        self.pg, self.clone, self.out, self.quality = page, clone, out, quality
        user = os.environ.get("USER") or os.path.basename(os.path.expanduser("~"))
        clones = sorted({clone, os.path.realpath(clone), re.sub(r"^/gpfs", "", os.path.realpath(clone))},
                        key=len, reverse=True)
        self.pairs = [(re.escape(c), "~/canoP") for c in clones]
        self.pairs += [(r"/gpfs/softs/spack[^/]*/opt/spack/[^/]+/([A-Za-z0-9_.+-]+?)-[a-z0-9]{32}", "/opt/$1"),
                       (re.escape(socket.gethostname()), "login"), (r"\b%s\b" % re.escape(user), "user")]

    def neutral(self):
        """Show neutral paths, names and modules in the page."""
        self.pg.evaluate(NEUTRAL_JS, [self.pairs, GENERIC_ENV])

    def save(self, name, locator=None, clip=None):
        """Capture the page (or an element, or a region) as docs/tutorial/images/<name>.webp."""
        self.pg.evaluate("() => document.activeElement && document.activeElement.blur()")
        self.pg.wait_for_timeout(800)
        self.neutral()
        png = locator.screenshot() if locator is not None else self.pg.screenshot(clip=clip)
        image = Image.open(io.BytesIO(png)).convert("RGB")
        path = os.path.join(self.out, name + ".webp")
        image.save(path, "WEBP", quality=self.quality, method=6)
        print("%-32s %5d x %4d  %6.1f kB" % (name, image.width, image.height, os.path.getsize(path) / 1e3))

    # -- page elements ---------------------------------------------------------------------------

    def panel(self, title):
        return self.pg.locator(".v-expansion-panel").filter(
            has=self.pg.locator(".v-expansion-panel-title", has_text=re.compile(r"^\s*" + title))).first

    def open_panels(self, *titles):
        """Open the panels of the settings named in titles, close the others."""
        for title in ("Code and build", "Execution"):
            panel = self.panel(title)
            if ("v-expansion-panel--active" in (panel.get_attribute("class") or "")) != (title in titles):
                panel.locator(".v-expansion-panel-title").click()
                self.pg.wait_for_timeout(1000)

    def tab(self, name):
        self.pg.locator(".v-tabs .v-tab", has_text=re.compile(r"^\s*%s\s*$" % name, re.I)).first.click()
        self.pg.wait_for_timeout(1500)

    def select(self, label, item):
        """Choose `item` in the menu labelled `label`."""
        self.pg.locator(".v-input:visible", has_text=label).first.locator(".v-field").click()
        self.pg.wait_for_timeout(800)
        self.pg.locator(".v-overlay--active .v-list-item", has_text=item).first.click()
        self.pg.wait_for_timeout(1500)


def page_build(s):
    """Tutorial page 1: the settings of the build and of the execution, and the build log."""
    s.pg.set_viewport_size({"width": 1600, "height": 1300})
    s.open_panels("Code and build")
    s.save("build-code-panel", locator=s.panel("Code and build"))
    s.open_panels("Execution")
    launcher = s.pg.locator(".v-input", has_text="Launcher").first.locator(".v-select__selection").inner_text()
    s.select("Launcher", "sbatch")
    s.save("build-execution-panel", locator=s.panel("Execution"))
    s.select("Launcher", launcher.strip())
    # narrow, so that the image is shown at about its size in the documentation
    s.pg.set_viewport_size({"width": 1320, "height": 560})
    s.tab("Log")
    s.pg.get_by_role("button", name="Build", exact=True).first.click()
    s.pg.wait_for_timeout(3000)
    s.save("build-log", clip={"x": 380, "y": 48, "width": 940, "height": 492})


def wait_file(pattern, text, timeout=1800):
    """Wait until a file matching `pattern` contains `text`; return its path."""
    start = time.time()
    while time.time() - start < timeout:
        for path in glob.glob(pattern):
            with open(path, encoding="utf-8", errors="replace") as fd:
                if text in fd.read():
                    return path
        time.sleep(5)
    raise TimeoutError("no %s with %r after %d s" % (pattern, text, timeout))


CONTENT = {"x": 380, "y": 48, "width": 1220, "height": 912}  # tabs and tab content, viewport 1600 x 960


def union(*boxes, margin=12):
    """Region covering the bounding boxes, with a margin."""
    x0 = min(b["x"] for b in boxes) - margin
    y0 = min(b["y"] for b in boxes) - margin
    x1 = max(b["x"] + b["width"] for b in boxes) + margin
    y1 = max(b["y"] + b["height"] for b in boxes) + margin
    return {"x": max(x0, 0), "y": max(y0, 0), "width": x1 - max(x0, 0), "height": y1 - max(y0, 0)}


def page_run_input(s):
    """Tutorial page 2, first part: the blast example in the editor and the description of a key."""
    s.pg.set_viewport_size({"width": 1600, "height": 960})
    s.open_panels()
    s.tab("Run")
    # another example first, so that the blast example is loaded again even if it is already chosen
    s.select("Examples provided with the code", "onephase_gresho")
    s.select("Examples provided with the code", "onephase_blast")
    s.pg.wait_for_timeout(3000)
    s.save("run-example", clip=CONTENT)
    # the description of a key, under the mouse
    blast = s.panel(r"\[blast\]")
    if "v-expansion-panel--active" not in (blast.get_attribute("class") or ""):
        blast.locator(".v-expansion-panel-title").click()
        s.pg.wait_for_timeout(1500)
    key = blast.get_by_text("radius", exact=True).first
    key.hover()
    s.pg.wait_for_timeout(1500)
    tip = s.pg.locator(".v-overlay__content:visible").last
    s.save("run-key-help", clip=union(tip.bounding_box(), key.bounding_box()))
    s.pg.mouse.move(5, 5)


def page_run_results(s):
    """Tutorial page 2, second part: initial condition, run, log, view and table of the campaign."""
    runs = os.path.join(s.clone, "_campaigns", "hors-campagne", "workspace", "*")
    s.pg.set_viewport_size({"width": 1600, "height": 960})
    s.tab("Run")
    s.pg.get_by_role("button", name="Load into the campaign").click()
    s.pg.wait_for_timeout(4000)
    s.pg.get_by_role("button", name="Initial condition").click()
    wait_file(os.path.join(runs, "condition_initiale", "canoP.log"), "Kalypsso timings")
    s.pg.wait_for_timeout(8000)
    s.tab("View")
    s.pg.get_by_label("Mesh").check()
    s.pg.wait_for_timeout(3000)
    s.save("run-initial-condition", clip=CONTENT)
    s.pg.get_by_label("Mesh").uncheck()
    s.tab("Run")
    s.pg.get_by_role("button", name="Run", exact=True).click()
    wait_file(os.path.join(runs, "canoP.log"), "Mcell-updates/s")
    s.pg.wait_for_timeout(8000)
    s.pg.set_viewport_size({"width": 1320, "height": 560})
    s.tab("Log")
    s.pg.get_by_role("button", name="Simulation", exact=True).first.click()
    s.pg.wait_for_timeout(3000)
    s.save("run-log", clip={"x": 380, "y": 48, "width": 940, "height": 492})
    s.pg.set_viewport_size({"width": 1600, "height": 960})
    s.tab("View")
    s.pg.get_by_label("Mesh").check()
    s.pg.wait_for_timeout(3000)
    s.save("run-view", clip=CONTENT)
    s.pg.get_by_label("Mesh").uncheck()
    page_run_campaign(s)


def page_run_campaign(s):
    """Tutorial page 2, end: the run in the table of the campaign hors-campagne, with its details."""
    s.pg.set_viewport_size({"width": 1600, "height": 960})
    s.tab("Campaign")
    s.select("Campaign", "hors-campagne")
    for _ in range(60):  # the table follows the state of the runs every few seconds
        if s.pg.locator("tbody tr", has_text="finished").count():
            break
        s.pg.wait_for_timeout(5000)
    for _ in range(24):  # the metrics are computed in the background once the run is finished
        s.pg.locator("tbody tr", has_text="finished").first.get_by_text("settings_onephase_blast").click()
        s.pg.wait_for_timeout(5000)
        if s.pg.get_by_text(re.compile(r"^\s*Metrics")).count():
            break
    s.save("run-campaign", clip=CONTENT)


FILES = os.path.join(HERE, "files")
CAMPAIGN = "convergence"
SWEEP = "amr.max_refine = 5, 6, 7, 8, 9"


def page_campaign_table(s, name="campaign-prepared"):
    """The table of the campaign convergence."""
    s.pg.set_viewport_size({"width": 1600, "height": 960})
    s.tab("Campaign")
    s.select("Campaign", CAMPAIGN)
    s.pg.wait_for_timeout(3000)
    if name:
        s.save(name, clip=CONTENT)


def page_campaign_prepare(s):
    """Tutorial page 3, first part: the base input file, the campaign, its physics and analysis, a check."""
    import shutil  # pylint: disable=import-outside-toplevel

    s.pg.set_viewport_size({"width": 1600, "height": 960})
    s.open_panels()
    s.tab("Run")
    s.select("Examples provided with the code", "onephase_blast")
    with open(os.path.join(FILES, "convergence.ini"), encoding="utf-8") as fd:
        s.pg.get_by_label("Text of the ini file").fill(fd.read())
    s.pg.keyboard.press("Tab")
    s.pg.wait_for_timeout(3000)
    s.tab("Campaign")
    s.pg.get_by_role("button", name="New campaign").click()
    s.pg.wait_for_timeout(1500)
    s.pg.get_by_label("Name (letters, digits, - and _)").fill(CAMPAIGN)
    s.pg.get_by_label("Parameters to vary").fill(SWEEP)
    s.pg.wait_for_timeout(2000)
    dialog = s.pg.locator(".v-overlay--active .v-card").first
    s.save("campaign-new", locator=dialog)
    s.pg.get_by_role("button", name="Create").click()
    dialog.wait_for(state="hidden", timeout=300000)  # the campaign is made: signac project, git, physics
    s.pg.wait_for_timeout(3000)
    # the physics and the analysis of the campaign: files of its directory
    root = os.path.join(s.clone, "_campaigns", CAMPAIGN)
    shutil.copy(os.path.join(FILES, "sine.py"), os.path.join(root, "physics", "onephase", "initial_conditions"))
    shutil.copy(os.path.join(FILES, "analysis.py"), root)
    page_campaign_table(s, "campaign-prepared")
    # check the initial condition of the coarsest run
    s.pg.locator("tbody tr").first.click()
    s.pg.wait_for_timeout(2000)
    s.pg.get_by_role("button", name="View").first.click()
    s.pg.wait_for_timeout(3000)
    s.tab("Run")
    s.pg.get_by_role("button", name="Initial condition").click()
    wait_file(os.path.join(root, "workspace", "*", "condition_initiale", "canoP.log"), "Kalypsso timings")
    s.pg.wait_for_timeout(8000)
    s.tab("View")
    s.pg.get_by_label("Mesh").check()
    s.pg.wait_for_timeout(3000)
    s.save("campaign-initial-condition", clip=CONTENT)
    s.pg.get_by_label("Mesh").uncheck()


def page_campaign_launch(s, threads=16):
    """Tutorial page 3, second part: the launch of the prepared runs with sbatch, and the finished table."""
    s.pg.set_viewport_size({"width": 1600, "height": 960})
    # a campaign is launched with sbatch: one run per Slurm job, here 1 process of `threads` threads
    s.open_panels("Execution")
    s.select("Launcher", "sbatch")
    s.pg.get_by_label("OpenMP threads").fill(str(threads))
    s.pg.keyboard.press("Tab")
    s.pg.wait_for_timeout(2000)
    s.open_panels()
    page_campaign_table(s, None)
    s.pg.get_by_role("button", name=re.compile(r"Launch the prepared runs")).click()
    s.pg.wait_for_timeout(1500)
    dialog = s.pg.locator(".v-overlay--active .v-card").first
    s.save("campaign-launch", locator=dialog)
    dialog.get_by_role("button", name="Run", exact=True).click()
    dialog.wait_for(state="hidden", timeout=300000)
    page_campaign_finished(s)


def page_campaign_finished(s):
    """The table of the campaign once its runs are finished."""
    page_campaign_table(s, None)
    rows = s.pg.locator(".v-table").first.locator("tbody tr")  # the runs, not the details of a run
    for _ in range(720):  # the table follows the state of the runs every few seconds
        if rows.count() and rows.filter(has_text="finished").count() == rows.count():
            break
        s.pg.wait_for_timeout(5000)
    s.pg.wait_for_timeout(30000)  # the metrics of the last run
    page_campaign_table(s, "campaign-finished")


def page_campaign_analysis(s):
    """Tutorial page 3, end: the Analysis tab, with the graph of the tab and the panel of analysis.py."""
    s.pg.set_viewport_size({"width": 1600, "height": 960})
    s.tab("Analysis")
    s.select("Campaign", CAMPAIGN)
    s.select("Parameter (x)", "amr.max_refine")
    s.select("Metric (y)", "elapsed_s")
    s.pg.wait_for_timeout(8000)  # analyse() reads the last output of each run
    s.save("campaign-analysis", clip=CONTENT)


def page_run(s):
    """Tutorial page 2: a run outside campaigns (blast example): input file, initial condition, run, results."""
    page_run_input(s)
    page_run_results(s)


def page_campaign(s):
    """Tutorial page 3: the campaign, its initial condition, the launch of its runs (sbatch) and the analysis."""
    page_campaign_prepare(s)
    page_campaign_launch(s)
    page_campaign_analysis(s)


PAGES = {"build": page_build, "run": page_run, "campaign": page_campaign}
# parts of the pages, to take some captures again
PARTS = {"run-input": page_run_input, "run-campaign": page_run_campaign, "campaign-prepare": page_campaign_prepare,
         "campaign-table": page_campaign_table, "campaign-launch": page_campaign_launch,
         "campaign-finished": page_campaign_finished, "campaign-analysis": page_campaign_analysis}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clone", required=True, help="canoP clone the studio runs from")
    parser.add_argument("--port", type=int, required=True, help="port of the studio on this machine")
    parser.add_argument("--out", default=os.path.join(HERE, "images"), help="directory of the images")
    parser.add_argument("--quality", type=int, default=82, help="WebP quality (100: best)")
    parser.add_argument("pages", nargs="*", default=list(PAGES), choices=list(PAGES) + list(PARTS),
                        help="pages of the tutorial (%s, default: all, in this order) or parts of them (%s)"
                        % (", ".join(PAGES), ", ".join(PARTS)))
    args = parser.parse_args()
    with open(os.path.join(args.clone, ".local", "canop-studio", "auth_key"), encoding="utf-8") as fd:
        key = fd.read().strip()
    os.makedirs(args.out, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=2)
        page.goto("http://localhost:%d/index.html?secret=%s" % (args.port, key), wait_until="networkidle")
        page.wait_for_timeout(4000)
        shots = Shots(page, args.clone, args.out, args.quality)
        for name in args.pages:
            dict(PAGES, **PARTS)[name](shots)
        browser.close()


if __name__ == "__main__":
    main()
