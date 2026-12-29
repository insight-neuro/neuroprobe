// Figure S8. Requires Playwright and Chromium. Run from the repository root:
//   node analyses/leaderboard_screenshot.cjs
// Render a temporary copy so the public website keeps all author credits.
const { chromium } = require('playwright');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

async function capture(page, file, onset) {
    await page.goto(pathToFileURL(file).href);
    await page.selectOption('#release', 'v0.2');
    if (onset) {
        await page.click('#cross-session');
        await page.click('th[data-task="onset"] button');
    }
    await page.locator('tbody:visible tr.data').first().waitFor();
    await page.mouse.move(0, 0);
    await page.evaluate(async () => {
        await document.querySelector('header img').decode();
        document.querySelectorAll('.author, .date, footer, .search, #jump').forEach(el => el.remove());
        document.querySelector('table').style.setProperty('--author', '0px');
        document.querySelector('table').style.setProperty('--date', '0px');
        const viewport = document.querySelector('.viewport');
        if (viewport.scrollWidth > viewport.clientWidth || document.querySelector('.org, .authors, .affiliations, table time')) {
            throw new Error('Check table width and submission metadata before exporting S8');
        }
    });
    const name = onset ? 'cross_session_onset' : 'within_session';
    await page.screenshot({path: 'analyses/figures/v0.2/leaderboard_' + name + '.png', fullPage: true});
}

async function main() {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'leaderboard-'));
    const browser = await chromium.launch({channel: process.env.CHROME_CHANNEL});
    try {
        fs.cpSync('website', dir, {recursive: true});
        execFileSync('python3', ['-c',
            'from website.parse_leaderboard_results import LeaderboardParser; import sys; LeaderboardParser(website_dir=sys.argv[1]).run()', dir]);
        const page = await browser.newPage({viewport: {width: 1200, height: 600}, deviceScaleFactor: 2});
        await page.route(/^https?:/, route => route.abort());
        for (const onset of [false, true]) await capture(page, path.join(dir, 'index.html'), onset);
    } finally {
        await browser.close();
        fs.rmSync(dir, {recursive: true});
    }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
