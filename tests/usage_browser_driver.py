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
        if os.environ.get("USAGE_TEST_EMPTY"):
            # Regression: with no records at all the chart must show an
            # empty state, not intervals back to the Unix epoch
            page.click("#usage-toggle")
            page.wait_for_function(
                "() => document.querySelector('#usage-range-label').textContent === 'No data yet'"
            )
            check(
                page.eval_on_selector("#usage-chart", "el => el._usageRows.length") == 0,
                "empty store: no chart rows",
            )
            check(
                all(
                    t in ("0", "–")
                    for t in page.eval_on_selector_all(
                        ".usage-stat-value", "els => els.map(e => e.textContent)"
                    )
                ),
                "empty store: zero totals",
            )
            browser.close()
            return 0 if not failures else 1
        check(
            page.eval_on_selector("#usage-card", "el => el.parentElement.id") == "live-pane",
            "usage card is inside the live pane",
        )
        check(
            page.eval_on_selector("#usage-card", "el => el.previousElementSibling?.id") == "tiles"
            or page.eval_on_selector(
                "#usage-card", "el => el === el.parentElement.firstElementChild"
            ),
            "usage card is the first element of the live pane",
        )
        check(page.eval_on_selector("#usage-body", "el => el.hidden"), "collapsed by default")
        check(
            page.eval_on_selector("#usage-toggle", "el => el.getAttribute('aria-expanded')")
            == "false"
            and page.eval_on_selector("#usage-chevron", "el => getComputedStyle(el).transform")
            == "none",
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
            page.eval_on_selector("#usage-toggle", "el => el.getAttribute('aria-expanded')")
            == "true",
            "expanded: chevron rotated 180deg (points up)",
        )
        page.wait_for_selector(".usage-stat")
        stats = page.eval_on_selector_all(".usage-stat-value", "els => els.map(e => e.textContent)")
        check(any(s not in ("0", "–") for s in stats), f"totals rendered: {stats}")
        # Model breakdown collapses independently of the card, defaults
        # collapsed, shows the model count, and persists its state
        check(
            page.eval_on_selector("#usage-models-body", "el => el.hidden")
            and page.eval_on_selector("#usage-models-toggle", "el => el.getAttribute('aria-expanded')")
            == "false",
            "model breakdown collapsed by default",
        )
        check(
            page.eval_on_selector("#usage-models-count", "el => el.textContent") == "2 models",
            "breakdown header shows model count",
        )
        check(
            page.eval_on_selector("#usage-models-chevron", "el => getComputedStyle(el).transform")
            == "none",
            "breakdown chevron points down when collapsed",
        )
        page.click("#usage-models-toggle")
        page.wait_for_function(
            "() => !document.querySelector('#usage-models-body').hidden"
            " && getComputedStyle(document.querySelector('#usage-models-chevron')).transform !== 'none'"
        )
        check(
            "test-model" in page.inner_text("#usage-models"),
            "expanded breakdown shows model rows",
        )
        check(
            page.eval_on_selector("#usage-models-toggle", "el => el.getAttribute('aria-expanded')")
            == "true",
            "expanded breakdown: aria-expanded true",
        )
        check(
            page.eval_on_selector("#usage-note", "el => el.parentElement.id") == "usage-body",
            "cost note stays outside the collapsible breakdown",
        )
        page.reload()
        page.wait_for_selector("#usage-toggle")
        page.wait_for_selector(".usage-stat")
        if page.eval_on_selector("#usage-body", "el => el.hidden"):
            page.click("#usage-toggle")
        page.wait_for_function("() => !document.querySelector('#usage-models-body').hidden")
        check(True, "expanded breakdown state survives reload")
        page.click("#usage-models-toggle")
        page.wait_for_function("() => document.querySelector('#usage-models-body').hidden")
        check(
            page.eval_on_selector("#usage-models-count", "el => el.textContent") == "2 models",
            "collapsed breakdown keeps model count in header",
        )
        # Model filter change updates the count
        page.select_option("#usage-model", "test-model")
        page.wait_for_function(
            "() => document.querySelector('#usage-models-count').textContent === '1 model'"
        )
        check(True, "model filter updates breakdown count")
        page.select_option("#usage-model", "")
        page.wait_for_function(
            "() => document.querySelector('#usage-models-count').textContent === '2 models'"
        )
        # Leave the breakdown expanded for the period checks below
        page.click("#usage-models-toggle")
        page.wait_for_function("() => !document.querySelector('#usage-models-body').hidden")
        # With cost parameters configured both estimates must be shown;
        # without any configuration the cost note stays hidden
        note = page.inner_text("#usage-note")
        if os.environ.get("USAGE_TEST_NO_COSTS"):
            check(note == "", f"no cost estimates without configuration: {note!r}")
        else:
            check(
                "electricity" in note and "API cost" in note,
                f"configured cost estimates are shown: {note!r}",
            )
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
        for period in [
            "today",
            "week",
            "month",
            "year",
            "lifetime",
            "since_server_start",
            "since_model_load",
        ]:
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
                )
                > 0,
                f"{period}: chart rows carry tokens",
            )
            check(
                "test-model" in page.inner_text("#usage-models"),
                f"{period}: model breakdown shows seeded model",
            )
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
                )
                > 0,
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
        page.wait_for_function(
            "() => document.querySelector('#usage-chart')._usageRows?.length > 0"
        )
        # Lifetime navigation is disabled: no shifting to epoch/future
        check(
            all(
                page.eval_on_selector(f"#{bid}", "el => el.disabled")
                for bid in ("usage-prev", "usage-next", "usage-now")
            ),
            "lifetime disables prev/next/Now navigation",
        )
        check(
            page.eval_on_selector("#usage-period", "el => el.value") == "lifetime",
            "disabled navigation keeps lifetime period",
        )
        page.select_option("#usage-period", "week")
        page.wait_for_function("() => !document.querySelector('#usage-prev').disabled")
        check(True, "navigation re-enabled for week")
        page.select_option("#usage-period", "lifetime")
        page.wait_for_function(
            "() => document.querySelector('#usage-chart')._usageRows?.length > 0"
        )
        set_range(2, 1)
        page.click("#usage-custom-btn")
        page.wait_for_function(
            "() => document.querySelector('#usage-period').value === 'custom' "
            "&& document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
        )
        check(
            "test-model" in page.inner_text("#usage-models"),
            "custom range: model breakdown follows the range",
        )
        page.select_option("#usage-period", "week")
        page.wait_for_function(
            "() => document.querySelector('#usage-chart')._usageRows?.length > 0"
        )
        check(
            page.eval_on_selector("#usage-period", "el => el.value") == "week",
            "predefined period deactivates the custom filter",
        )
        page.select_option("#usage-period", "custom")
        page.wait_for_function(
            "() => document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
        )
        check(
            page.eval_on_selector("#usage-start", "el => el.value") != ""
            and page.eval_on_selector("#usage-end", "el => el.value") != "",
            "re-selecting custom restores last date values",
        )
        set_range(1, -1)  # end before start: invalid
        page.click("#usage-custom-btn")
        check(
            not page.eval_on_selector("#usage-custom-error", "el => el.hidden")
            and page.eval_on_selector("#usage-period", "el => el.value") == "custom",
            "invalid range keeps active period and shows an error",
        )
        set_range(-48, 49)  # future range: no data
        page.click("#usage-custom-btn")
        page.wait_for_function(
            "() => document.querySelector('#usage-models').textContent.includes('No model activity')"
        )
        check(
            all(
                t in ("0", "–")
                for t in page.eval_on_selector_all(
                    ".usage-stat-value", "els => els.map(e => e.textContent)"
                )
            ),
            "future range shows zero totals, not lifetime data",
        )
        page.wait_for_function(
            "() => document.querySelector('#usage-today').textContent.includes('today:')"
        )
        check(True, "header still shows today's total regardless of period")
        # Metric switch: generation speed must switch to single bars
        # with a T/s axis and no cache legend, and survive period changes
        page.select_option("#usage-period", "today")
        page.wait_for_function(
            "() => document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
        )
        page.select_option("#usage-metric", "gen_tps")
        page.wait_for_function("() => document.querySelector('#usage-metric').value === 'gen_tps'")
        check(
            page.eval_on_selector("#usage-legend", "el => el.hidden"),
            "generation speed hides the cache legend",
        )
        page.select_option("#usage-period", "week")
        page.wait_for_function(
            "() => document.querySelector('#usage-metric').value === 'gen_tps'"
            " && document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
        )
        check(True, "metric survives period change")
        page.select_option("#usage-metric", "tokens")
        # Every period x every metric must render rows without errors.
        # Without cost configuration the two cost metrics are hidden
        # and fall back to tokens, so only check the rest there.
        metrics = [
            "tokens",
            "gen_tps",
            "prefill_tps",
            "hit_rate",
            "requests",
            "inference_seconds",
            "busy_seconds",
        ]
        if not os.environ.get("USAGE_TEST_NO_COSTS"):
            metrics += ["electricity", "api_cost"]
        for period in [
            "today",
            "week",
            "month",
            "year",
            "lifetime",
            "since_server_start",
            "since_model_load",
        ]:
            for metric in metrics:
                page.select_option("#usage-period", period)
                page.select_option("#usage-metric", metric)
                page.wait_for_function(
                    "() => document.querySelector('#usage-chart')._usageRows?.length > 0"
                )
                check(
                    page.eval_on_selector("#usage-metric", "el => el.value") == metric,
                    f"{period}/{metric}: metric stays selected",
                )
        # Year view must draw visible bars for its week intervals
        page.select_option("#usage-period", "year")
        page.select_option("#usage-metric", "tokens")
        page.wait_for_function(
            "() => document.querySelector('#usage-chart')._usageRows?.some(r => r.point)"
        )
        check(
            page.eval_on_selector("#usage-chart", "el => el._usageRows.filter(r => r.point).length")
            >= 2,
            "year view has multiple week bars with data",
        )
        # Regression: rows can exist while no bar is painted (the first
        # data interval was suppressed as "unrecorded"), so assert on
        # actual canvas pixels, not only on the row model
        colored = page.evaluate(
            """() => {
                const c = document.querySelector('#usage-chart');
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0;
                for (let i = 0; i < d.length; i += 4) {
                    if ((d[i] === 37 && d[i + 1] === 99 && d[i + 2] === 235)
                        || (d[i] === 124 && d[i + 1] === 58 && d[i + 2] === 237)
                        || (d[i] === 234 && d[i + 1] === 88 && d[i + 2] === 12)
                        || (d[i] === 22 && d[i + 1] === 163 && d[i + 2] === 74)) n++;
                }
                return n;
            }"""
        )
        check(colored > 0, f"year view paints visible bars ({colored} series pixels)")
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
