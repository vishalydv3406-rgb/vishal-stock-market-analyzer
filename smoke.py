"""Optional browser acceptance checks. Requires Playwright and Edge."""
from playwright.sync_api import sync_playwright
import sys

with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1520,'height':1100})
    page.set_default_timeout(60000)
    if '--public' in sys.argv:
        page.goto('https://vishalydv3406-rgb.github.io/vishal-stock-market-analyzer/')
        page.locator('.selected').first.wait_for()
        for market,count in [('US',5),('India',6)]:
            page.select_option('#market',market)
            assert page.locator('#stock option').count()==count
            page.select_option('#horizon','5')
            page.select_option('#look','60')
            assert page.locator('.row').count()==21
        page.set_viewport_size({'width':390,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        print('Hosted results passed')
    else:
        page.goto('http://127.0.0.1:8502')
        page.get_by_text('Forecast and realized returns',exact=True).first.wait_for()
        page.locator('.js-plotly-plot').first.wait_for()
        page.screenshot(path='dashboard.png')
        page.get_by_text('Explainable AI',exact=True).first.click()
        page.get_by_text('TreeSHAP',exact=False).first.wait_for()
        page.wait_for_timeout(700)
        page.screenshot(path='explanation.png')
        page.get_by_text('Research assistant',exact=True).first.click()
        page.locator('a[href^="https://www.nasdaq.com/"]:visible, a[href^="https://www.apple.com/"]:visible').first.wait_for()
        page.screenshot(path='retrieval.png')
        page.get_by_text('India',exact=True).first.click()
        page.get_by_text('Market overview',exact=True).first.click()
        page.get_by_text('India market snapshot',exact=True).first.wait_for()
        print('Local dashboard passed')
    browser.close()
