'use strict';

const table = document.querySelector('#results table');
const viewport = table.parentElement;
const tabs = [...document.querySelectorAll('[role=tab]')];
const filter = document.querySelector('#filter');
const shading = document.querySelector('#shading');
const jump = document.querySelector('#jump');
const release = document.querySelector('#release');
const phone = matchMedia('(max-width: 660px)');
const bodies = [...table.tBodies];
const headers = [...table.tHead.querySelectorAll('[scope=col]')];
let activeBody = bodies[0];
let sortHeader = table.querySelector('th.total');
let ascending = false;

// Normalize the complete split, so searching never changes a score's shade.
function color(relative, overall = false) {
    const t = Math.pow(relative, 1.85) * (overall ? 1.25 : 1);
    const rgb = [249 - 130 * t, 251 - 78 * t, 255 - 9 * t];
    return 'rgb(' + rgb.map(Math.round).join(',') + ')';
}

function shadeSplit(body) {
    const rows = [...body.querySelectorAll('tr.data')];
    const columns = rows.map(row => [...row.querySelectorAll('.total, .heat')]);
    if (!rows.length) return;

    columns[0].forEach((header, index) => {
        const cells = columns.map(row => row[index]).filter(cell => Number.isFinite(Number(cell.textContent)));
        if (!cells.length) return;
        const scores = cells.map(cell => Number(cell.textContent));
        const min = Math.min(...scores);
        const max = Math.max(...scores);
        const overall = header.classList.contains('total');
        cells.forEach((cell, i) => {
            const relative = (scores[i] - min) / (max - min || 1);
            cell.style.setProperty('--bg', color(relative, overall));
            cell.classList.toggle('best', !overall && scores[i] === max);
        });
    });
}

document.body.style.setProperty('--hue', color(0.9));
const scale = document.querySelector('.scale');
for (let i = 0; i < 8; i++) {
    const swatch = document.createElement('i');
    swatch.style.background = color(i / 7);
    scale.append(swatch);
}
bodies.forEach(shadeSplit);

// Move the actual cells so reading order, keyboard access and sorting stay in sync.
function arrangeColumns() {
    const move = (row, selector) => {
        const score = row.querySelector(selector);
        const previous = row.querySelector(phone.matches ? '.model' : '.date');
        previous.after(score);
    };
    move(table.querySelector('colgroup'), '.overall');
    move(table.tHead.rows[0], '.total');
    table.querySelectorAll('tr.data').forEach(row => move(row, '.total'));
    viewport.scrollLeft = 0;
    updateJump();
}

function sortRows() {
    const byTask = sortHeader.classList.contains('task');
    const column = sortHeader.cellIndex + (byTask ? table.tHead.rows[0].querySelectorAll('[rowspan]').length : 0);
    const numeric = byTask || sortHeader.matches('.total, .rank');
    for (const header of headers) header.removeAttribute('aria-sort');
    sortHeader.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');

    const rows = [...activeBody.querySelectorAll('tr.data')];
    const values = rows.map(row => {
        const text = row.cells[column].textContent;
        return {row, value: numeric ? Number(text) : text};
    });
    values.sort((a, b) => {
        // Keep unreported scores last, regardless of sort direction.
        const missing = Number(Number.isNaN(a.value)) - Number(Number.isNaN(b.value));
        if (missing) return missing;
        const diff = numeric ? a.value - b.value : a.value.localeCompare(b.value);
        return diff * (ascending ? 1 : -1) || Number(a.row.cells[0].textContent) - Number(b.row.cells[0].textContent);
    });
    activeBody.append(...values.map(item => item.row));
}

function filterRows() {
    const query = filter.value.trim().toLowerCase();
    let matches = 0;
    for (const row of activeBody.querySelectorAll('tr.data')) {
        const text = row.querySelector('.model').textContent + ' ' + row.querySelector('.author').textContent;
        row.hidden = !text.toLowerCase().includes(query);
        if (!row.hidden) matches++;
    }
    viewport.hidden = jump.hidden = !matches;
    document.querySelector('#noresults').hidden = Boolean(matches);
    updateJump();
    pinHeadings();
}

for (const header of headers) {
    const button = document.createElement('button');
    button.className = 'sort';
    button.setAttribute('aria-label', 'Sort by ' + header.title);
    button.append(...header.childNodes);
    header.append(button);
    button.addEventListener('click', () => {
        ascending = header === sortHeader ? !ascending : header.matches('.rank, .model, .author');
        sortHeader = header;
        sortRows();
    });
}

function activate(tab) {
    activeBody = document.getElementById(tab.id + '-rows');
    for (const body of bodies) body.hidden = body !== activeBody;
    for (const other of tabs) {
        other.setAttribute('aria-selected', String(tab === other));
        other.tabIndex = tab === other ? 0 : -1;
    }
    document.querySelector('#results').setAttribute('aria-labelledby', tab.id);
    table.setAttribute('aria-label', tab.textContent.trim() + ' AUROC');
    sortRows();
    filterRows();
}

tabs.forEach((tab, index) => {
    tab.onclick = () => activate(tab);
    tab.onkeydown = event => {
        const target = {
            ArrowRight: (index + 1) % tabs.length,
            ArrowLeft: (index + tabs.length - 1) % tabs.length,
            Home: 0,
            End: tabs.length - 1
        }[event.key];
        if (target === undefined) return;
        event.preventDefault();
        activate(tabs[target]);
        tabs[target].focus();
    };
});

// The horizontal scroller prevents native sticky positioning against the page.
function pinHeadings() {
    const top = viewport.getBoundingClientRect().top + viewport.clientTop;
    const offset = Math.max(0, Math.min(-top, viewport.clientHeight - table.tHead.offsetHeight));
    table.tHead.style.transform = offset ? `translateY(${offset}px)` : '';
}

function jumpTarget() {
    const first = table.querySelector(phone.matches ? 'th.task' : 'th.total');
    const left = first.offsetLeft - table.querySelector('th.rank').offsetWidth - table.querySelector('th.model').offsetWidth;
    return Math.min(left, viewport.scrollWidth - viewport.clientWidth);
}

function updateJump() {
    const forward = viewport.scrollLeft < jumpTarget() / 2;
    jump.textContent = phone.matches ? (forward ? 'Tasks →' : '← Overall') : (forward ? 'Scores →' : '← Authors');
}
jump.onclick = () => {
    const target = jumpTarget();
    viewport.scrollTo({
        left: viewport.scrollLeft < target / 2 ? target : 0,
        behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'
    });
};

filter.oninput = filterRows;
document.querySelector('#clear').onclick = () => {
    filter.value = '';
    filterRows();
    filter.focus();
};
shading.onchange = () => {
    table.classList.toggle('plain', !shading.checked);
    document.querySelector('.legend').hidden = !shading.checked;
};
release.onchange = () => {
    document.querySelector('#current').hidden = release.value === 'next';
    document.querySelector('#next').hidden = release.value !== 'next';
};
document.querySelector('#back').onclick = () => {
    release.value = 'current';
    release.onchange();
    release.focus();
};

table.classList.add('enhanced');
arrangeColumns();
activate(tabs[0]);
shading.onchange();
release.onchange();
phone.addEventListener('change', arrangeColumns);
viewport.addEventListener('scroll', updateJump, {passive: true});
window.addEventListener('scroll', pinHeadings, {passive: true});
new ResizeObserver(() => {
    pinHeadings();
    updateJump();
}).observe(viewport);
