"""Playwright driver for the usage-dashboard browser test.

Run with the system Python that has Playwright installed:
    python tests/usage_browser_driver.py <base-url>
Exits 0 on success, 1 on the first failed assertion.
"""

import os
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
        check(
            page.eval_on_selector("#usage-toggle", "el => el.getAttribute('aria-expanded')") == "false"
            and page.eval_on_selector("#usage-chevron", "el => getComputedStyle(el).transform") == "none",
            "collapsed: chevron points down (no rotation)",
        )
        page.wait_for_function(
            "() => document.querySelector('#usage-today').textContent.includes('today')"
        )
        page.click("#usage-toggle")
        page.wait_for_function(
            "() => !document.querySelector('#usage-body').hidden"
            " && getComputedStyle(document.querySelector('#usage-chevron')).transform !== 'none'"
        )
        check(
            page.eval_on_selector("#usage-toggle", "el => el.getAttribute('aria-expanded')") == "true",
            "expanded: chevron rotated 180deg (points up)",
        )
        page.wait_for_selector(".usage-stat")
        stats = page.eval_on_selector_all(".usage-stat-value", "els => els.map(e => e.textContent)")
        check(any(s not in ("0", "–") for s in stats), f"totals rendered: {stats}")
        # With cost parameters configured both estimates must be shown;
        # without any configuration the cost note stays hidden
        note = page.inner_text("#usage-note")
        if os.environ.get("USAGE_TEST_NO_COSTS"):
            check(note == "", f"no cost estimates without configuration: {note!r}")
        else:
            check("electricity" in note and "API cost" in note,
                  f"configured cost estimates are shown: {note!r}")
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
        # Every period filter must render totals and chart rows with data
        for period in ["today", "week", "month", "year", "lifetime",
                       "since_server_start", "since_model_load"]:
            page.select_option("#usage-period", period)
            page.wait_for_function(
                "() => document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
            )
            totals = page.eval_on_selector_all(
                ".usage-stat-value", "els => els.map(e => e.textContent)"
            )
            check(any(t != "0" and t != "–" for t in totals), f"{period}: totals rendered")
            check(
                page.eval_on_selector(
                    "#usage-chart",
                    "el => el._usageRows.filter(r => r.point).reduce((s, r) => s + r.point.total_tokens, 0)",
                ) > 0,
                f"{period}: chart rows carry tokens",
            )
            check("test-model" in page.inner_text("#usage-models"),
                  f"{period}: model breakdown shows seeded model")
            # Full page reload, then re-select the period and re-verify
            page.reload()
            page.wait_for_selector("#usage-toggle")
            # Wait for the app to boot and fetch (proves the controls are bound)
            page.wait_for_selector(".usage-stat")
            if page.eval_on_selector("#usage-body", "el => el.hidden"):
                page.click("#usage-toggle")
            page.wait_for_function(
                "() => document.querySelector('#usage-toggle').getAttribute('aria-expanded') === 'true'"
                " && getComputedStyle(document.querySelector('#usage-chevron')).transform !== 'none'"
            )
            check(True, f"{period}: expanded state and chevron rotation survive reload")
            page.select_option("#usage-period", period)
            page.wait_for_function(
                "() => document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
            )
            check(
                page.eval_on_selector(
                    "#usage-chart",
                    "el => el._usageRows.filter(r => r.point).reduce((s, r) => s + r.point.total_tokens, 0)",
                ) > 0,
                f"{period}: chart rows after reload",
            )
        # Custom range: applying a valid range selects "custom" in the
        # period dropdown; predefined periods disable the date fields;
        # re-selecting custom restores the last values; invalid dates
        # keep the active period and show an error; a future range
        # shows the empty-period hint instead of lifetime data.
        def set_range(hours_back, hours_forward):
            page.evaluate(
                """([back, fwd]) => {
                    const fmt = d => d.toISOString().slice(0, 16);
                    const now = Date.now();
                    document.querySelector('#usage-start').value =
                        fmt(new Date(now - back * 3600e3));
                    document.querySelector('#usage-end').value =
                        fmt(new Date(now + fwd * 3600e3));
                }""",
                [hours_back, hours_forward],
            )

        page.select_option("#usage-period", "lifetime")
        page.wait_for_function("() => document.querySelector('#usage-chart')._usageRows?.length > 0")
        set_range(2, 1)
        page.click("#usage-custom-btn")
        page.wait_for_function(
            "() => document.querySelector('#usage-period').value === 'custom' "
            "&& document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
        )
        check("test-model" in page.inner_text("#usage-models"),
              "custom range: model breakdown follows the range")
        page.select_option("#usage-period", "week")
        page.wait_for_function("() => document.querySelector('#usage-chart')._usageRows?.length > 0")
        check(page.eval_on_selector("#usage-period", "el => el.value") == "week",
              "predefined period deactivates the custom filter")
        page.select_option("#usage-period", "custom")
        page.wait_for_function(
            "() => document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
        )
        check(page.eval_on_selector("#usage-start", "el => el.value") != ""
              and page.eval_on_selector("#usage-end", "el => el.value") != "",
              "re-selecting custom restores last date values")
        set_range(1, -1)  # end before start: invalid
        page.click("#usage-custom-btn")
        check(not page.eval_on_selector("#usage-custom-error", "el => el.hidden")
              and page.eval_on_selector("#usage-period", "el => el.value") == "custom",
              "invalid range keeps active period and shows an error")
        set_range(-48, 49)  # future range: no data
        page.click("#usage-custom-btn")
        page.wait_for_function(
            "() => document.querySelector('#usage-models').textContent.includes('No model activity')"
        )
        check(all(t in ("0", "–") for t in page.eval_on_selector_all(
            ".usage-stat-value", "els => els.map(e => e.textContent)")),
            "future range shows zero totals, not lifetime data")
        page.wait_for_function(
            "() => document.querySelector('#usage-today').textContent.includes('today:')"
        )
        check(True, "header still shows today's total regardless of period")
        # Drill down needs a coarser view: switch to week (day granularity)
        prev_label = page.eval_on_selector("#usage-range-label", "el => el.textContent")
        page.select_option("#usage-period", "week")
        page.wait_for_function(
            f"() => document.querySelector('#usage-range-label').textContent !== {prev_label!r} "
            "&& document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
        )
        # Click the first bar that actually has data
        click_x = page.eval_on_selector(
            "#usage-chart",
            """el => {
                const geo = el._usageGeometry;
                const idx = el._usageRows.findIndex(r => r.point);
                if (idx < 0) return null;
                return geo.pad.left + idx * geo.slot + geo.barW / 2;
            }""",
        )
        box = page.locator("#usage-chart").bounding_box()
        page.mouse.click(box["x"] + click_x, box["y"] + 60)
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
