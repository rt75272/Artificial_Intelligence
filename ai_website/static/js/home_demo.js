'use strict';

(() => {
    const canvas = document.querySelector('#home-lab-canvas');
    const status = document.querySelector('#home-lab-status');
    const trainButton = document.querySelector('#home-lab-train');
    const resetButton = document.querySelector('#home-lab-reset');
    const classButtons = document.querySelectorAll('[data-demo-class]');

    if (!canvas || !status || !trainButton || !resetButton || classButtons.length === 0) {
        console.error('The homepage classifier markup is incomplete.');
        return;
    }

    const context = canvas.getContext('2d');
    if (!context) {
        status.textContent = 'This browser could not start the classifier canvas.';
        console.error('The homepage classifier could not get a 2D canvas context.');
        return;
    }

    const initialExamples = [
        { x: 0.18, y: 0.18, label: 'A' },
        { x: 0.31, y: 0.28, label: 'A' },
        { x: 0.4, y: 0.15, label: 'A' },
        { x: 0.28, y: 0.43, label: 'A' },
        { x: 0.42, y: 0.36, label: 'A' },
        { x: 0.58, y: 0.63, label: 'B' },
        { x: 0.72, y: 0.6, label: 'B' },
        { x: 0.64, y: 0.8, label: 'B' },
        { x: 0.82, y: 0.75, label: 'B' },
        { x: 0.56, y: 0.84, label: 'B' }
    ];
    const maxExamples = 50;
    const state = {
        examples: initialExamples.map((example) => ({ ...example })),
        selectedClass: 'A',
        weights: [0, 0, 0],
        trained: false,
        cursor: { x: 0.5, y: 0.5 }
    };

    const getThemeColor = (name, fallback) => (
        getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback
    );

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
        const plot = { left: 28, top: 20, width: width - 48, height: height - 42 };
        const surface = getThemeColor('--surface', '#ffffff');
        const grid = getThemeColor('--line', '#e7e7e5');
        const ink = getThemeColor('--text-primary', '#171717');
        const accent = getThemeColor('--lime', '#c9f36a');

        context.clearRect(0, 0, width, height);
        context.fillStyle = surface;
        context.fillRect(0, 0, width, height);

        context.strokeStyle = grid;
        context.lineWidth = 1;
        for (let step = 0; step <= 4; step += 1) {
            const x = plot.left + (plot.width * step) / 4;
            const y = plot.top + (plot.height * step) / 4;
            context.beginPath();
            context.moveTo(x, plot.top);
            context.lineTo(x, plot.top + plot.height);
            context.moveTo(plot.left, y);
            context.lineTo(plot.left + plot.width, y);
            context.stroke();
        }

        if (state.trained) {
            drawBoundary(plot, accent);
        }

        state.examples.forEach((example) => {
            const x = plot.left + example.x * plot.width;
            const y = plot.top + example.y * plot.height;
            context.beginPath();
            context.arc(x, y, 6, 0, Math.PI * 2);
            context.fillStyle = example.label === 'A' ? accent : ink;
            context.fill();
            context.lineWidth = 2;
            context.strokeStyle = surface;
            context.stroke();
        });

        if (document.activeElement === canvas) {
            drawCursor(plot, accent);
        }
    };

    const drawBoundary = (plot, color) => {
        const [weightX, weightY, bias] = state.weights;
        const intersections = [];
        const addIntersection = (x, y) => {
            if (x < -1 || x > 1 || y < -1 || y > 1) return;
            if (intersections.some((point) => Math.abs(point.x - x) < 0.001 && Math.abs(point.y - y) < 0.001)) return;
            intersections.push({ x, y });
        };

        if (Math.abs(weightY) > 0.00001) {
            [-1, 1].forEach((x) => addIntersection(x, -(bias + weightX * x) / weightY));
        }
        if (Math.abs(weightX) > 0.00001) {
            [-1, 1].forEach((y) => addIntersection(-(bias + weightY * y) / weightX, y));
        }
        if (intersections.length < 2) return;

        let endpoints = [intersections[0], intersections[1]];
        let longestDistance = 0;
        intersections.forEach((start, index) => {
            intersections.slice(index + 1).forEach((end) => {
                const distance = (start.x - end.x) ** 2 + (start.y - end.y) ** 2;
                if (distance > longestDistance) {
                    longestDistance = distance;
                    endpoints = [start, end];
                }
            });
        });

        const toCanvas = ({ x, y }) => ({
            x: plot.left + ((x + 1) / 2) * plot.width,
            y: plot.top + ((1 - y) / 2) * plot.height
        });
        const [start, end] = endpoints.map(toCanvas);
        context.save();
        context.beginPath();
        context.moveTo(start.x, start.y);
        context.lineTo(end.x, end.y);
        context.strokeStyle = color;
        context.lineWidth = 2.5;
        context.setLineDash([7, 5]);
        context.stroke();
        context.restore();
    };

    const drawCursor = (plot, color) => {
        const x = plot.left + state.cursor.x * plot.width;
        const y = plot.top + state.cursor.y * plot.height;
        context.save();
        context.beginPath();
        context.arc(x, y, 10, 0, Math.PI * 2);
        context.strokeStyle = color;
        context.lineWidth = 1.5;
        context.setLineDash([3, 3]);
        context.stroke();
        context.restore();
    };

    const updateSelectedClass = (label) => {
        state.selectedClass = label;
        classButtons.forEach((button) => {
            const selected = button.dataset.demoClass === label;
            button.classList.toggle('is-selected', selected);
            button.setAttribute('aria-pressed', String(selected));
        });
        status.textContent = `Class ${label} selected. Click the training space to add an example.`;
    };

    const addExample = (x, y) => {
        if (state.examples.length >= maxExamples) {
            status.textContent = `The training space is full (${maxExamples} examples). Reset it to start over.`;
            return;
        }
        state.examples.push({ x, y, label: state.selectedClass });
        state.trained = false;
        draw();
        status.textContent = `Added a Class ${state.selectedClass} example. Train the model to update its boundary.`;
    };

    const trainModel = () => {
        const weights = [0, 0, 0];
        let epochs = 0;

        for (epochs = 1; epochs <= 100; epochs += 1) {
            let mistakes = 0;
            state.examples.forEach(({ x, y, label }) => {
                const expected = label === 'A' ? 1 : -1;
                const featureX = x * 2 - 1;
                const featureY = 1 - y * 2;
                const score = weights[0] * featureX + weights[1] * featureY + weights[2];
                if ((score >= 0 ? 1 : -1) !== expected) {
                    const learningRate = 0.2;
                    weights[0] += learningRate * expected * featureX;
                    weights[1] += learningRate * expected * featureY;
                    weights[2] += learningRate * expected;
                    mistakes += 1;
                }
            });
            if (mistakes === 0) break;
        }

        state.weights = weights;
        state.trained = true;
        const correct = state.examples.filter(({ x, y, label }) => {
            const featureX = x * 2 - 1;
            const featureY = 1 - y * 2;
            const score = weights[0] * featureX + weights[1] * featureY + weights[2];
            return (score >= 0 ? 'A' : 'B') === label;
        }).length;
        const accuracy = Math.round((correct / state.examples.length) * 100);
        status.textContent = `Trained on ${state.examples.length} examples. It matches ${correct} (${accuracy}%) of them. Add examples and train again.`;
        draw();
    };

    classButtons.forEach((button) => {
        button.addEventListener('click', () => updateSelectedClass(button.dataset.demoClass));
    });
    trainButton.addEventListener('click', trainModel);
    resetButton.addEventListener('click', () => {
        state.examples = initialExamples.map((example) => ({ ...example }));
        state.trained = false;
        updateSelectedClass('A');
        trainModel();
    });

    canvas.addEventListener('pointerdown', (event) => {
        const bounds = canvas.getBoundingClientRect();
        state.cursor = {
            x: Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
            y: Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height))
        };
        canvas.focus({ preventScroll: true });
        addExample(state.cursor.x, state.cursor.y);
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
            addExample(state.cursor.x, state.cursor.y);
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

    trainModel();
})();
