"""Playwright driver for the usage-dashboard browser test.

Run with the system Python that has Playwright installed:
    python tests/usage_browser_driver.py <base-url>
Exits 0 on success, 1 on the first failed assertion.
"""

import sys

from playwright.sync_api import sync_playwright


def main(base: str) -> int:
    failures = []

    def check(cond, message):
        if not cond:
            failures.append(message)
            print(f"FAIL: {message}")
        else:
            print(f"ok: {message}")

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{base}/ui/status.html")
        page.wait_for_selector("#usage-toggle")
        check(
            page.eval_on_selector("#usage-card", "el => el.parentElement.id") == "live-pane",
            "usage card is inside the live pane",
        )
        check(
            page.eval_on_selector("#usage-card", "el => el.previousElementSibling?.id") == "tiles"
            or page.eval_on_selector("#usage-card", "el => el === el.parentElement.firstElementChild"),
            "usage card is the first element of the live pane",
        )
        check(page.eval_on_selector("#usage-body", "el => el.hidden"), "collapsed by default")
        page.wait_for_function(
            "() => document.querySelector('#usage-today').textContent.includes('today')"
        )
        page.click("#usage-toggle")
        page.wait_for_function("() => !document.querySelector('#usage-body').hidden")
        page.wait_for_selector(".usage-stat")
        stats = page.eval_on_selector_all(".usage-stat-value", "els => els.map(e => e.textContent)")
        check(any("3.8" in s or "3,800" in s for s in stats), f"totals rendered: {stats}")
        page.wait_for_function(
            "() => document.querySelector('#usage-chart')._usageRows?.length > 0"
        )
        check(
            page.eval_on_selector("#usage-chart", "el => el._usageRows.length") >= 3,
            "chart has data rows",
        )
        check(not page.eval_on_selector("#usage-legend", "el => el.hidden"), "legend visible")
        check(
            page.eval_on_selector_all(".usage-legend-item", "els => els.length") == 5,
            "legend has five token series",
        )
        box = page.locator("#usage-chart").bounding_box()
        page.mouse.move(box["x"] + 70, box["y"] + 60)
        page.wait_for_selector("#usage-tooltip:not([hidden])")
        tip = page.inner_text("#usage-tooltip")
        check("Total tokens" in tip and "Cache hit rate" in tip, "tooltip shows details")
        # Drill down needs a coarser view: switch to week (day granularity)
        page.select_option("#usage-period", "week")
        page.wait_for_function(
            "() => document.querySelector('#usage-chart')._usageRows?.length > 0"
        )
        box = page.locator("#usage-chart").bounding_box()
        page.mouse.click(box["x"] + 70, box["y"] + 60)
        page.wait_for_selector("#usage-breadcrumb:not([hidden])")
        page.click("#usage-breadcrumb button")
        page.wait_for_function("() => document.querySelector('#usage-breadcrumb').hidden")
        # The test server has no model loaded, so /v1/model and
        # /v1/model/load_options legitimately fail; ignore those
        unexpected = [e for e in errors if "status of 401" not in e and "status of 503" not in e]
        check(not unexpected, f"no unexpected JS errors: {unexpected}")
        browser.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
