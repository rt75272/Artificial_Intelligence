(function () {
    const editor = CodeMirror.fromTextArea(document.getElementById('ide-editor'), {
        mode: 'python', theme: 'monokai', lineNumbers: true, indentUnit: 4,
        autoCloseBrackets: true,
        extraKeys: {
            Tab: (cm) => cm.somethingSelected() ? cm.indentSelection('add') : cm.replaceSelection('    ', 'end'),
            'Ctrl-Enter': () => run(),
            'Cmd-Enter': () => run(),
        },
    });
    const out = document.getElementById('ide-output');
    const input = document.getElementById('ide-command');
    const shellLabel = document.getElementById('ide-shell');
    const runBtn = document.getElementById('ide-run');
    const history = [];
    let hIdx = 0;
    let busy = false;

    function append(text, cls) {
        const span = document.createElement('span');
        if (cls) span.className = cls;
        span.textContent = text;
        out.appendChild(span);
        out.scrollTop = out.scrollHeight;
    }

    async function run(command) {
        if (busy) return;
        command = (command || input.value).trim();
        if (!command) return;
        busy = true;
        runBtn.disabled = true;
        append('$ ' + command + '\n', 'cmd');
        try {
            const res = await fetch('/api/ide/run', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ code: editor.getValue(), command }),
            });
            const data = await res.json();
            if (!res.ok) {
                append((data.error || 'Request failed') + '\n', 'err');
            } else {
                shellLabel.textContent = '(' + data.shell + ')';
                if (data.stdout) append(data.stdout.endsWith('\n') ? data.stdout : data.stdout + '\n');
                if (data.stderr) append(data.stderr.endsWith('\n') ? data.stderr : data.stderr + '\n', 'err');
                if (data.timed_out) append('Timed out.\n', 'err');
                append('[exit ' + data.exit_code + ' · ' + data.elapsed + 's]\n', 'meta');
            }
        } catch (e) {
            append('Network error.\n', 'err');
        } finally {
            busy = false;
            runBtn.disabled = false;
        }
    }

    document.getElementById('ide-form').addEventListener('submit', (e) => {
        e.preventDefault();
        history.push(input.value);
        hIdx = history.length;
        run();
    });
    input.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowUp' && hIdx > 0) { input.value = history[--hIdx]; e.preventDefault(); }
        if (e.key === 'ArrowDown' && hIdx < history.length) { input.value = history[++hIdx] || ''; e.preventDefault(); }
    });
    runBtn.addEventListener('click', () => run());
    document.getElementById('ide-clear').addEventListener('click', () => { out.textContent = ''; });
})();
