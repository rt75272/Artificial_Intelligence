(function () {
    'use strict';

    var canvas = document.getElementById('home-path-canvas');
    if (!canvas) { return; }

    var ctx = canvas.getContext('2d');
    var runButton = document.getElementById('home-path-run');
    var resetButton = document.getElementById('home-path-reset');
    var statusEl = document.getElementById('home-path-status');

    var COLS = 20;
    var ROWS = 13;
    var CELL = canvas.width / COLS;
    var START = { x: 1, y: 6 };
    var GOAL = { x: 18, y: 6 };
    var DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];

    var walls, visited, path, cursor, timer;

    function key(x, y) { return y * COLS + x; }
    function isEndpoint(x, y) {
        return (x === START.x && y === START.y) || (x === GOAL.x && y === GOAL.y);
    }

    function reset() {
        window.clearInterval(timer);
        timer = null;
        walls = {};
        for (var y = 2; y <= 10; y++) { if (y !== 8) { walls[key(9, y)] = true; } }
        visited = {};
        path = [];
        cursor = null;
        runButton.disabled = false;
        statusEl.textContent = 'Ready to search.';
        draw();
    }

    function clearSearch() {
        window.clearInterval(timer);
        timer = null;
        visited = {};
        path = [];
        runButton.disabled = false;
    }

    function fill(x, y, color) {
        ctx.fillStyle = color;
        ctx.fillRect(x * CELL + 1, y * CELL + 1, CELL - 2, CELL - 2);
    }

    function draw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        for (var y = 0; y < ROWS; y++) {
            for (var x = 0; x < COLS; x++) {
                var k = key(x, y);
                if (walls[k]) { fill(x, y, '#e8e8e8'); }
                else if (visited[k]) { fill(x, y, 'rgba(99, 132, 255, 0.35)'); }
                else { fill(x, y, 'rgba(255, 255, 255, 0.06)'); }
            }
        }
        path.forEach(function (p) { fill(p.x, p.y, '#ffd166'); });
        fill(START.x, START.y, '#4ade80');
        fill(GOAL.x, GOAL.y, '#f87171');
        if (cursor) {
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2;
            ctx.strokeRect(cursor.x * CELL + 2, cursor.y * CELL + 2, CELL - 4, CELL - 4);
        }
    }

    function toggle(x, y) {
        if (isEndpoint(x, y)) { return; }
        clearSearch();
        var k = key(x, y);
        if (walls[k]) { delete walls[k]; } else { walls[k] = true; }
        statusEl.textContent = 'Wall updated. Ready to search.';
        draw();
    }

    function search() {
        var queue = [START];
        var seen = {};
        var parent = {};
        var order = [];
        seen[key(START.x, START.y)] = true;
        while (queue.length) {
            var cur = queue.shift();
            if (cur.x === GOAL.x && cur.y === GOAL.y) {
                var route = [];
                var node = cur;
                while (node) {
                    route.unshift(node);
                    node = parent[key(node.x, node.y)];
                }
                return { order: order, route: route };
            }
            order.push(cur);
            for (var i = 0; i < DIRS.length; i++) {
                var nx = cur.x + DIRS[i][0];
                var ny = cur.y + DIRS[i][1];
                var nk = key(nx, ny);
                if (nx < 0 || ny < 0 || nx >= COLS || ny >= ROWS || walls[nk] || seen[nk]) { continue; }
                seen[nk] = true;
                parent[nk] = cur;
                queue.push({ x: nx, y: ny });
            }
        }
        return { order: order, route: null };
    }

    function run() {
        clearSearch();
        var result = search();
        var step = 0;
        runButton.disabled = true;
        statusEl.textContent = 'Searching…';
        timer = window.setInterval(function () {
            for (var n = 0; n < 3 && step < result.order.length; n++, step++) {
                visited[key(result.order[step].x, result.order[step].y)] = true;
            }
            if (step >= result.order.length) {
                window.clearInterval(timer);
                timer = null;
                runButton.disabled = false;
                if (result.route) {
                    path = result.route;
                    statusEl.textContent = 'Shortest path found: ' + (result.route.length - 1) +
                        ' steps after exploring ' + result.order.length + ' cells.';
                } else {
                    statusEl.textContent = 'No route exists. Remove a wall and try again.';
                }
            }
            draw();
        }, 30);
    }

    canvas.addEventListener('click', function (event) {
        var rect = canvas.getBoundingClientRect();
        var x = Math.floor((event.clientX - rect.left) / rect.width * COLS);
        var y = Math.floor((event.clientY - rect.top) / rect.height * ROWS);
        toggle(x, y);
    });

    canvas.addEventListener('keydown', function (event) {
        var moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
        if (!cursor) { cursor = { x: START.x + 1, y: START.y }; }
        if (moves[event.key]) {
            event.preventDefault();
            cursor.x = Math.max(0, Math.min(COLS - 1, cursor.x + moves[event.key][0]));
            cursor.y = Math.max(0, Math.min(ROWS - 1, cursor.y + moves[event.key][1]));
            draw();
        } else if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            toggle(cursor.x, cursor.y);
        }
    });

    canvas.addEventListener('blur', function () { cursor = null; draw(); });
    runButton.addEventListener('click', run);
    resetButton.addEventListener('click', reset);
    reset();
}());
