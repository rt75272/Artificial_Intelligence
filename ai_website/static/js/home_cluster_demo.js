'use strict';

(() => {
    const canvas = document.querySelector('#home-cluster-canvas');
    const status = document.querySelector('#home-cluster-status');
    const clusterCount = document.querySelector('#home-cluster-count');
    const pointCount = document.querySelector('#home-cluster-point-count');
    const runButton = document.querySelector('#home-cluster-run');
    const stepButton = document.querySelector('#home-cluster-step');
    const resetButton = document.querySelector('#home-cluster-reset');

    if (!canvas || !status || !clusterCount || !pointCount || !runButton || !stepButton || !resetButton) {
        console.error('The homepage clustering markup is incomplete.');
        return;
    }

    const context = canvas.getContext('2d');
    if (!context) {
        status.textContent = 'This browser could not start the clustering canvas.';
        console.error('The homepage clustering demo could not get a 2D canvas context.');
        return;
    }

    const initialPoints = [
        { x: 0.15, y: 0.2 }, { x: 0.23, y: 0.29 }, { x: 0.31, y: 0.18 },
        { x: 0.24, y: 0.39 }, { x: 0.34, y: 0.31 },
        { x: 0.57, y: 0.19 }, { x: 0.67, y: 0.25 }, { x: 0.75, y: 0.16 },
        { x: 0.62, y: 0.37 }, { x: 0.78, y: 0.34 },
        { x: 0.37, y: 0.64 }, { x: 0.46, y: 0.74 }, { x: 0.54, y: 0.62 },
        { x: 0.43, y: 0.86 }, { x: 0.57, y: 0.81 }
    ];
    const maxPoints = 50;
    const colors = ['#9bbf3b', '#7568d8', '#e27a53', '#268c91', '#d45183'];
    const state = {
        points: initialPoints.map((point) => ({ ...point })),
        centroids: [],
        assignments: [],
        iteration: 0,
        converged: false,
        cursor: { x: 0.5, y: 0.5 }
    };

    const getThemeColor = (name, fallback) => (
        getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback
    );

    const getPlot = (width, height) => ({
        left: 28,
        top: 20,
        width: width - 48,
        height: height - 42
    });

    const draw = () => {
        const bounds = canvas.getBoundingClientRect();
        if (bounds.width === 0 || bounds.height === 0) return;

        const pixelRatio = window.devicePixelRatio || 1;
        const pixelWidth = Math.round(bounds.width * pixelRatio);
        const pixelHeight = Math.round(bounds.height * pixelRatio);
        if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
            canvas.width = pixelWidth;
            canvas.height = pixelHeight;
        }
        context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

        const width = bounds.width;
        const height = bounds.height;
        const plot = getPlot(width, height);
        const surface = getThemeColor('--surface', '#ffffff');
        const grid = getThemeColor('--line', '#e7e7e5');
        const ink = getThemeColor('--text-primary', '#171717');
        const accent = getThemeColor('--lime', '#c9f36a');

        context.clearRect(0, 0, width, height);
        context.fillStyle = surface;
        context.fillRect(0, 0, width, height);

        context.strokeStyle = grid;
        context.lineWidth = 1;
        for (let index = 0; index <= 4; index += 1) {
            const x = plot.left + (plot.width * index) / 4;
            const y = plot.top + (plot.height * index) / 4;
            context.beginPath();
            context.moveTo(x, plot.top);
            context.lineTo(x, plot.top + plot.height);
            context.moveTo(plot.left, y);
            context.lineTo(plot.left + plot.width, y);
            context.stroke();
        }

        state.points.forEach((point, index) => {
            const x = plot.left + point.x * plot.width;
            const y = plot.top + point.y * plot.height;
            context.beginPath();
            context.arc(x, y, 6, 0, Math.PI * 2);
            context.fillStyle = state.assignments.length
                ? colors[state.assignments[index] % colors.length]
                : getThemeColor('--text-secondary', '#666666');
            context.fill();
            context.lineWidth = 2;
            context.strokeStyle = surface;
            context.stroke();
        });

        state.centroids.forEach((centroid, index) => {
            const x = plot.left + centroid.x * plot.width;
            const y = plot.top + centroid.y * plot.height;
            context.save();
            context.translate(x, y);
            context.rotate(Math.PI / 4);
            context.fillStyle = surface;
            context.strokeStyle = colors[index % colors.length];
            context.lineWidth = 3;
            context.fillRect(-7, -7, 14, 14);
            context.strokeRect(-7, -7, 14, 14);
            context.restore();

            context.beginPath();
            context.arc(x, y, 2.5, 0, Math.PI * 2);
            context.fillStyle = ink;
            context.fill();
        });

        if (document.activeElement === canvas) {
            const x = plot.left + state.cursor.x * plot.width;
            const y = plot.top + state.cursor.y * plot.height;
            context.beginPath();
            context.arc(x, y, 10, 0, Math.PI * 2);
            context.strokeStyle = accent;
            context.lineWidth = 1.5;
            context.setLineDash([3, 3]);
            context.stroke();
            context.setLineDash([]);
        }
    };

    const updatePointCount = () => {
        pointCount.textContent = `${state.points.length} OBSERVATIONS`;
    };

    const resetClustering = () => {
        state.centroids = [];
        state.assignments = [];
        state.iteration = 0;
        state.converged = false;
        draw();
    };

    const initializeCentroids = () => {
        const count = Number(clusterCount.value);
        const centroids = [state.points[0]];

        while (centroids.length < count) {
            let farthestPoint = state.points[0];
            let greatestDistance = -1;
            state.points.forEach((point) => {
                const nearestDistance = Math.min(...centroids.map((centroid) => (
                    (point.x - centroid.x) ** 2 + (point.y - centroid.y) ** 2
                )));
                if (nearestDistance > greatestDistance) {
                    greatestDistance = nearestDistance;
                    farthestPoint = point;
                }
            });
            centroids.push(farthestPoint);
        }

        state.centroids = centroids.map((point) => ({ ...point }));
    };

    const getAssignments = (centroids) => state.points.map((point) => {
        let closestIndex = 0;
        let closestDistance = Infinity;
        centroids.forEach((centroid, index) => {
            const distance = (point.x - centroid.x) ** 2 + (point.y - centroid.y) ** 2;
            if (distance < closestDistance) {
                closestDistance = distance;
                closestIndex = index;
            }
        });
        return closestIndex;
    });

    const getInertia = () => state.points.reduce((total, point, index) => {
        const centroid = state.centroids[state.assignments[index]];
        return total + (point.x - centroid.x) ** 2 + (point.y - centroid.y) ** 2;
    }, 0);

    const iterate = () => {
        if (state.converged) return;
        if (state.points.length < Number(clusterCount.value)) {
            status.textContent = 'Add more points than the number of clusters before running k-means.';
            return;
        }
        if (state.centroids.length === 0) initializeCentroids();

        const previousCentroids = state.centroids.map((centroid) => ({ ...centroid }));
        const assignments = getAssignments(previousCentroids);
        const sums = previousCentroids.map(() => ({ x: 0, y: 0, count: 0 }));
        state.points.forEach((point, index) => {
            const sum = sums[assignments[index]];
            sum.x += point.x;
            sum.y += point.y;
            sum.count += 1;
        });
        state.centroids = sums.map((sum, index) => (
            sum.count
                ? { x: sum.x / sum.count, y: sum.y / sum.count }
                : previousCentroids[index]
        ));
        state.assignments = getAssignments(state.centroids);
        state.iteration += 1;

        const movement = Math.max(...state.centroids.map((centroid, index) => (
            Math.hypot(centroid.x - previousCentroids[index].x, centroid.y - previousCentroids[index].y)
        )));
        state.converged = movement < 0.002;
        draw();

        const inertia = getInertia().toFixed(3);
        status.textContent = state.converged
            ? `Converged after ${state.iteration} ${state.iteration === 1 ? 'iteration' : 'iterations'}. Inertia: ${inertia}. Add points or change k to explore again.`
            : `Iteration ${state.iteration}: centroids moved to better represent their groups. Inertia: ${inertia}.`;
    };

    const addPoint = (x, y) => {
        if (state.points.length >= maxPoints) {
            status.textContent = `The space is full (${maxPoints} points). Reset to start over.`;
            return;
        }
        state.points.push({ x, y });
        resetClustering();
        updatePointCount();
        status.textContent = `Added a point. Run k-means to regroup all ${state.points.length} observations.`;
    };

    runButton.addEventListener('click', () => {
        if (state.converged) {
            status.textContent = 'The model has converged. Add points or change k to start a new run.';
            return;
        }
        let iterations = 0;
        while (!state.converged && iterations < 30) {
            iterate();
            iterations += 1;
        }
        if (!state.converged) {
            status.textContent = `Stopped after ${state.iteration} iterations before convergence. Try a different cluster count.`;
        }
    });
    stepButton.addEventListener('click', iterate);
    clusterCount.addEventListener('change', () => {
        resetClustering();
        status.textContent = `Cluster count set to ${clusterCount.value}. Run k-means to start again.`;
    });
    resetButton.addEventListener('click', () => {
        state.points = initialPoints.map((point) => ({ ...point }));
        resetClustering();
        updatePointCount();
        status.textContent = 'Points reset. Choose a cluster count and run k-means.';
    });

    canvas.addEventListener('pointerdown', (event) => {
        const bounds = canvas.getBoundingClientRect();
        const plot = getPlot(bounds.width, bounds.height);
        state.cursor = {
            x: Math.max(0, Math.min(1, (event.clientX - bounds.left - plot.left) / plot.width)),
            y: Math.max(0, Math.min(1, (event.clientY - bounds.top - plot.top) / plot.height))
        };
        canvas.focus({ preventScroll: true });
        addPoint(state.cursor.x, state.cursor.y);
    });
    canvas.addEventListener('keydown', (event) => {
        const step = event.shiftKey ? 0.1 : 0.04;
        const movement = {
            ArrowLeft: [-step, 0],
            ArrowRight: [step, 0],
            ArrowUp: [0, -step],
            ArrowDown: [0, step]
        }[event.key];

        if (movement) {
            event.preventDefault();
            state.cursor.x = Math.max(0, Math.min(1, state.cursor.x + movement[0]));
            state.cursor.y = Math.max(0, Math.min(1, state.cursor.y + movement[1]));
            draw();
        } else if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            addPoint(state.cursor.x, state.cursor.y);
        }
    });
    canvas.addEventListener('focus', draw);
    canvas.addEventListener('blur', draw);

    if ('ResizeObserver' in window) {
        new ResizeObserver(draw).observe(canvas);
    } else {
        window.addEventListener('resize', draw);
    }
    new MutationObserver(draw).observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['data-theme']
    });

    updatePointCount();
    draw();
})();
