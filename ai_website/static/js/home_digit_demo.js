'use strict';

(() => {
    const canvas = document.querySelector('#home-digit-canvas');
    const result = document.querySelector('#home-digit-result');
    const predictions = document.querySelector('#home-digit-predictions');
    const predictButton = document.querySelector('#home-digit-predict');
    const sampleButton = document.querySelector('#home-digit-sample');
    const clearButton = document.querySelector('#home-digit-clear');

    if (!canvas || !result || !predictions || !predictButton || !sampleButton || !clearButton) {
        console.error('The homepage digit-recognition markup is incomplete.');
        return;
    }

    const context = canvas.getContext('2d');
    if (!context) {
        result.textContent = 'This browser could not start the drawing canvas.';
        console.error('The homepage digit demo could not get a 2D canvas context.');
        return;
    }

    let isDrawing = false;
    let hasDrawing = false;

    const resetCanvas = () => {
        context.fillStyle = '#ffffff';
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.beginPath();
        hasDrawing = false;
        predictions.replaceChildren();
        result.textContent = 'Draw a digit, then ask the model to predict it.';
    };

    const getCanvasPoint = (event) => {
        const bounds = canvas.getBoundingClientRect();
        return {
            x: ((event.clientX - bounds.left) / bounds.width) * canvas.width,
            y: ((event.clientY - bounds.top) / bounds.height) * canvas.height
        };
    };

    canvas.addEventListener('pointerdown', (event) => {
        event.preventDefault();
        isDrawing = true;
        hasDrawing = true;
        canvas.setPointerCapture(event.pointerId);
        const point = getCanvasPoint(event);
        context.beginPath();
        context.moveTo(point.x, point.y);
        context.lineTo(point.x + 0.1, point.y + 0.1);
        context.strokeStyle = '#171717';
        context.lineWidth = 20;
        context.lineCap = 'round';
        context.lineJoin = 'round';
        context.stroke();
        result.textContent = 'Drawing updated. Ask the model for a fresh prediction.';
        predictions.replaceChildren();
    });

    canvas.addEventListener('pointermove', (event) => {
        if (!isDrawing) return;
        const point = getCanvasPoint(event);
        context.lineTo(point.x, point.y);
        context.stroke();
    });

    const stopDrawing = (event) => {
        if (!isDrawing) return;
        isDrawing = false;
        if (canvas.hasPointerCapture(event.pointerId)) {
            canvas.releasePointerCapture(event.pointerId);
        }
    };
    canvas.addEventListener('pointerup', stopDrawing);
    canvas.addEventListener('pointercancel', stopDrawing);

    const showPredictions = (probabilities) => {
        predictions.replaceChildren();
        const topThree = probabilities
            .map((probability, digit) => ({ digit, probability }))
            .sort((left, right) => right.probability - left.probability)
            .slice(0, 3);

        topThree.forEach(({ digit, probability }, index) => {
            const row = document.createElement('div');
            row.className = `home-digit-prediction${index === 0 ? ' is-top' : ''}`;

            const label = document.createElement('span');
            label.className = 'home-digit-prediction-label';
            label.textContent = String(digit);

            const track = document.createElement('span');
            track.className = 'home-digit-prediction-track';
            const fill = document.createElement('span');
            fill.className = 'home-digit-prediction-fill';
            fill.style.width = `${Math.max(0, Math.min(probability * 100, 100))}%`;
            track.append(fill);

            const score = document.createElement('span');
            score.className = 'home-digit-prediction-score';
            score.textContent = `${(probability * 100).toFixed(1)}%`;

            row.append(label, track, score);
            predictions.append(row);
        });
    };

    predictButton.addEventListener('click', async () => {
        if (!hasDrawing) {
            result.textContent = 'Draw a digit first, then ask the model to predict it.';
            return;
        }

        const controller = new AbortController();
        const timeoutId = window.setTimeout(() => controller.abort(), 30000);
        predictButton.disabled = true;
        result.textContent = 'Sending your drawing to the trained model…';
        predictions.replaceChildren();

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: canvas.toDataURL('image/png') }),
                signal: controller.signal
            });
            const data = await response.json();
            if (!response.ok) {
                throw new Error(data.error || `Prediction failed (HTTP ${response.status}).`);
            }
            if (!Number.isInteger(data.prediction)
                || !Array.isArray(data.probabilities)
                || data.probabilities.length !== 10
                || !data.probabilities.every(Number.isFinite)) {
                throw new Error('The model returned an invalid prediction.');
            }

            result.textContent = `The model predicts ${data.prediction}. Confidence: ${data.confidence}.`;
            showPredictions(data.probabilities);
        } catch (error) {
            console.error('Homepage digit prediction failed:', error);
            result.textContent = error.name === 'AbortError'
                ? 'The prediction timed out. Please try again.'
                : `Could not get a prediction: ${error.message}`;
        } finally {
            window.clearTimeout(timeoutId);
            predictButton.disabled = false;
        }
    });

    sampleButton.addEventListener('click', () => {
        resetCanvas();
        context.strokeStyle = '#171717';
        context.lineWidth = 18;
        context.lineCap = 'round';
        context.lineJoin = 'round';
        context.beginPath();
        context.moveTo(104, 77);
        context.lineTo(140, 40);
        context.lineTo(140, 230);
        context.moveTo(95, 230);
        context.lineTo(185, 230);
        context.stroke();
        hasDrawing = true;
        result.textContent = 'Sample 1 loaded. Ask the model to predict it.';
    });

    clearButton.addEventListener('click', resetCanvas);
    resetCanvas();
})();
