'use strict';

(() => {
    const intake = [
        { id: 101, branch: 'Meridian', requests: 12 },
        { id: 102, branch: 'Boise', requests: 8 },
        { id: 102, branch: 'Boise', requests: 8 },
        { id: 103, branch: 'Meridian', requests: null },
        { id: 104, branch: 'Nampa', requests: -2 }
    ];
    const monthly = [
        { month: 'January', branch: 'Boise', requests: 8 },
        { month: 'January', branch: 'Meridian', requests: 12 },
        { month: 'January', branch: 'Nampa', requests: 5 },
        { month: 'February', branch: 'Boise', requests: 10 },
        { month: 'February', branch: 'Meridian', requests: 15 },
        { month: 'February', branch: 'Nampa', requests: 5 },
        { month: 'March', branch: 'Boise', requests: 9 },
        { month: 'March', branch: 'Meridian', requests: 13 },
        { month: 'March', branch: 'Nampa', requests: 8 }
    ];
    const branches = [
        { id: 1, name: 'Boise' },
        { id: 2, name: 'Meridian' },
        { id: 3, name: 'Nampa' }
    ];
    const totals = [{ branchId: 1, requests: 10 }, { branchId: 2, requests: 15 }];

    const element = (tag, text) => {
        const node = document.createElement(tag);
        node.textContent = text;
        return node;
    };

    const addRows = (body, rows) => {
        rows.forEach((values) => {
            const row = document.createElement('tr');
            values.forEach((value) => row.append(element('td', String(value))));
            body.append(row);
        });
    };

    const resultTable = (headers, rows) => {
        const wrapper = document.createElement('div');
        wrapper.className = 'role-demo-table-wrap';
        const table = document.createElement('table');
        table.className = 'role-demo-table';
        const head = document.createElement('thead');
        const heading = document.createElement('tr');
        headers.forEach((header) => {
            const cell = element('th', header);
            cell.scope = 'col';
            heading.append(cell);
        });
        head.append(heading);
        const body = document.createElement('tbody');
        addRows(body, rows);
        table.append(head, body);
        wrapper.append(table);
        return wrapper;
    };

    const show = (target, nodes) => target.replaceChildren(...nodes);
    const output = (id) => document.getElementById(id);
    const line = (text) => element('p', text);
    const code = (text) => element('pre', text);

    addRows(output('role-quality-data'), intake.map((row) => [row.id, row.branch, row.requests ?? 'Missing']));
    ['role-query-data', 'role-report-data'].forEach((id) => {
        addRows(output(id), monthly.map((row) => [row.month, row.branch, row.requests]));
    });
    addRows(output('role-join-branches'), branches.map((row) => [row.id, row.name]));
    addRows(output('role-join-requests'), totals.map((row) => [row.branchId, row.requests]));

    output('role-quality-run').addEventListener('click', () => {
        const seen = new Set();
        const findings = [];
        intake.forEach((row, index) => {
            const issues = [];
            if (seen.has(row.id)) issues.push('Duplicate ID');
            seen.add(row.id);
            if (row.requests === null) issues.push('Missing request count');
            if (row.requests !== null && row.requests < 0) issues.push('Negative request count');
            if (issues.length) findings.push([index + 1, row.id, issues.join('; ')]);
        });
        show(output('role-quality-result'), [
            line(`${intake.length - findings.length} of ${intake.length} rows passed; ${findings.length} need review.`),
            line('Duplicate rule: keep the first occurrence and flag later rows. No source rows were changed.'),
            resultTable(['Row', 'ID', 'Finding'], findings)
        ]);
    });

    output('role-query-run').addEventListener('click', () => {
        const branch = output('role-query-branch').value;
        const filtered = monthly.filter((row) => branch === 'all' || row.branch === branch);
        const sums = new Map();
        filtered.forEach((row) => sums.set(row.branch, (sums.get(row.branch) || 0) + row.requests));
        const rows = [...sums.entries()].sort(([a], [b]) => a.localeCompare(b));
        const where = branch === 'all' ? '' : '\nWHERE branch = :branch';
        const query = `SELECT branch, SUM(requests) AS total_requests\nFROM monthly_requests${where}\nGROUP BY branch\nORDER BY branch;`;
        show(output('role-query-result'), [
            line(branch === 'all' ? 'All months, all branches:' : `All months; :branch = ${branch}`),
            code(query),
            resultTable(['Branch', 'Total requests'], rows)
        ]);
    });

    output('role-report-run').addEventListener('click', () => {
        const month = output('role-report-month').value;
        const previous = month === 'February' ? 'January' : 'February';
        const selected = monthly.filter((row) => row.month === month);
        const total = selected.reduce((sum, row) => sum + row.requests, 0);
        const previousTotal = monthly.filter((row) => row.month === previous)
            .reduce((sum, row) => sum + row.requests, 0);
        const delta = total - previousTotal;
        const change = previousTotal === 0 ? 'Percentage change is undefined because the previous total is zero.'
            : `${delta >= 0 ? '+' : ''}${(delta / previousTotal * 100).toFixed(1)}% from ${previous}.`;
        const rows = selected.map((row) => [row.branch, row.requests, `${(row.requests / total * 100).toFixed(1)}%`]);
        show(output('role-report-result'), [
            line(`${month}: ${total} requests; ${previous}: ${previousTotal} requests. ${change}`),
            line('Share is each branch count divided by the selected month’s total.'),
            resultTable(['Branch', 'Requests', 'Share'], rows)
        ]);
    });

    const handoffs = {
        duplicate: {
            title: 'Duplicate ID 102',
            observed: 'Rows 2 and 3 share ID 102 and the same values.',
            expected: 'Each intake ID should occur once.',
            next: 'Confirm with the data owner which row to retain before changing the source.'
        },
        missing: {
            title: 'Missing request count for ID 103',
            observed: 'Row 4 has no request count.',
            expected: 'Each intake record should have a request count.',
            next: 'Ask the data owner for the missing value; do not assume zero.'
        },
        negative: {
            title: 'Negative request count for ID 104',
            observed: 'Row 5 has a request count of -2.',
            expected: 'Request counts should not be negative under this sample rule.',
            next: 'Confirm the source and business rule with the data owner before correcting it.'
        }
    };
    output('role-issue-run').addEventListener('click', () => {
        const issue = handoffs[output('role-issue-type').value];
        show(output('role-issue-result'), [
            line(`Issue: ${issue.title}`),
            line('Reproduce: Run “Check data quality” on the sample intake batch in the first panel.'),
            line(`Observed: ${issue.observed}`),
            line(`Expected: ${issue.expected}`),
            line('Impact: This row is excluded from the sample’s passing count until reviewed.'),
            line(`Next step: ${issue.next}`)
        ]);
    });

    output('role-join-run').addEventListener('click', () => {
        const isLeft = output('role-join-type').value === 'left';
        const joined = branches.flatMap((branch) => {
            const matches = totals.filter((total) => total.branchId === branch.id);
            if (!matches.length) return isLeft ? [[branch.name, 'NULL']] : [];
            return matches.map((match) => [branch.name, match.requests]);
        });
        const join = isLeft ? 'LEFT JOIN' : 'INNER JOIN';
        const query = `SELECT b.branch, r.requests\nFROM branches AS b\n${join} request_totals AS r\n  ON b.branch_id = r.branch_id\nORDER BY b.branch_id;`;
        show(output('role-join-result'), [
            line(isLeft ? 'LEFT JOIN retains all branches; NULL means no matching total, not zero.'
                : 'INNER JOIN keeps only branches with a matching request total.'),
            code(query),
            resultTable(['Branch', 'Requests'], joined)
        ]);
    });

    [
        ['role-query-branch', 'role-query-result', 'Selection changed. Build the summary to update the result.'],
        ['role-report-month', 'role-report-result', 'Selection changed. Create the report to update the result.'],
        ['role-issue-type', 'role-issue-result', 'Selection changed. Create the handoff to update the result.'],
        ['role-join-type', 'role-join-result', 'Selection changed. Compare records to update the result.']
    ].forEach(([selectId, resultId, message]) => {
        output(selectId).addEventListener('change', () => {
            output(resultId).textContent = message;
        });
    });
})();
