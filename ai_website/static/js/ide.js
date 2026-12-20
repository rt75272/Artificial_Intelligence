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
    const exampleViewer = CodeMirror.fromTextArea(document.getElementById('ide-example-code'), {
        mode: 'python',
        theme: 'monokai',
        lineNumbers: true,
        readOnly: true,
        cursorBlinkRate: -1,
    });
    const out = document.getElementById('ide-output');
    const input = document.getElementById('ide-command');
    const shellLabel = document.getElementById('ide-shell');
    const runBtn = document.getElementById('ide-run');
    const exampleSelect = document.getElementById('ide-example-select');
    const exampleDescription = document.getElementById('ide-example-description');
    const useExampleBtn = document.getElementById('ide-use-example');
    const history = [];
    let hIdx = 0;
    let busy = false;

    const examples = {
        hello: {
            description: 'Start with print statements, a list, and a simple for loop.',
            code: `# Print a greeting for each item
names = ["world", "Python", "developer"]

for name in names:
    print(f"Hello, {name}!")`,
        },
        variables: {
            description: 'Store values, inspect their types, and format them in a readable message.',
            code: `name = "Ada"
age = 28
height = 1.72
is_learning = True

print(f"{name} is {age} years old.")
print(type(height).__name__, type(is_learning).__name__)`,
        },
        conditionals: {
            description: 'Use if, elif, and else to choose one path from a value.',
            code: `temperature = 72

if temperature >= 85:
    print("Bring water and find some shade.")
elif temperature >= 60:
    print("Perfect weather for a walk.")
else:
    print("A light jacket would help.")`,
        },
        loops: {
            description: 'Iterate through values and build a running total.',
            code: `scores = [72, 88, 95, 81]
total = 0

for score in scores:
    total += score

average = total / len(scores)
print(f"Average score: {average:.1f}")`,
        },
        functions: {
            description: 'Define a reusable function, return its result, and call it with different inputs.',
            code: `def calculate_area(width, height):
    return width * height

small_room = calculate_area(10, 12)
large_room = calculate_area(15, 18)

print(f"Small room: {small_room} sq ft")
print(f"Large room: {large_room} sq ft")`,
        },
        collections: {
            description: 'Access ordered list items and key-value data stored in a dictionary.',
            code: `languages = ["Python", "JavaScript", "SQL"]
developer = {
    "name": "Ada",
    "role": "Software Developer",
    "favorite_language": languages[0],
}

print(languages)
print(developer["name"])
print(developer["favorite_language"])`,
        },
        'numpy-stats': {
            description: 'Use NumPy to summarize a numeric dataset with mean, spread, and percentiles.',
            code: `import numpy as np

temperatures = np.array([68, 71, 74, 72, 69, 77, 75, 73])

print(f"Mean: {temperatures.mean():.1f}")
print(f"Median: {np.median(temperatures):.1f}")
print(f"Std dev: {temperatures.std():.1f}")
print(f"25th-75th percentile: {np.percentile(temperatures, [25, 75])}")`,
        },
        'data-cleaning': {
            description: 'Remove missing entries, convert values, and keep a clean numeric dataset.',
            code: `raw_sales = ["125", "98", "", None, "143", "not available", "110"]

clean_sales = []
for value in raw_sales:
    try:
        clean_sales.append(float(value))
    except (TypeError, ValueError):
        continue

print(f"Kept {len(clean_sales)} of {len(raw_sales)} rows")
print(f"Clean sales: {clean_sales}")
print(f"Total: {sum(clean_sales):.0f}")`,
        },
        'descriptive-stats': {
            description: 'Calculate central tendency and variation using Python statistics tools.',
            code: `from statistics import mean, median, stdev

study_hours = [2, 3, 4, 4, 5, 7, 8, 3]

print(f"Average: {mean(study_hours):.1f} hours")
print(f"Median: {median(study_hours):.1f} hours")
print(f"Sample std dev: {stdev(study_hours):.1f} hours")
print(f"Range: {max(study_hours) - min(study_hours)} hours")`,
        },
        'linear-regression': {
            description: 'Fit a small regression model and predict a numeric target from a new input.',
            code: `from sklearn.linear_model import LinearRegression

square_feet = [[800], [1000], [1200], [1500], [1800]]
prices = [210, 250, 285, 340, 400]

model = LinearRegression()
model.fit(square_feet, prices)

prediction = model.predict([[1300]])[0]
print(f"Predicted price: {prediction:.1f} thousand")
print(f"Price increase per square foot: {model.coef_[0]:.2f} thousand")`,
        },
        classification: {
            description: 'Train a logistic-regression classifier to label compact sensor readings.',
            code: `from sklearn.linear_model import LogisticRegression

readings = [[1, 2], [2, 1], [2, 3], [8, 9], [9, 8], [10, 9]]
labels = ["normal", "normal", "normal", "alert", "alert", "alert"]

model = LogisticRegression()
model.fit(readings, labels)

for sample in [[2, 2], [9, 10]]:
    print(sample, "->", model.predict([sample])[0])`,
        },
        clustering: {
            description: 'Use K-means to discover groups without supplying labels to the model.',
            code: `from sklearn.cluster import KMeans

points = [
    [1, 2], [2, 1], [2, 3],
    [8, 8], [9, 7], [10, 9],
]

model = KMeans(n_clusters=2, random_state=0, n_init=10)
groups = model.fit_predict(points)

for point, group in zip(points, groups):
    print(f"{point} -> cluster {group}")
print("Cluster centers:", model.cluster_centers_)`,
        },
        'model-evaluation': {
            description: 'Measure a classifier on held-out data with accuracy and a confusion matrix.',
            code: `from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

data = load_iris()
x_train, x_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=7
)

model = LogisticRegression(max_iter=500)
model.fit(x_train, y_train)
predictions = model.predict(x_test)

print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))`,
        },
        'neural-network': {
            description: 'Train a small multi-layer neural network to learn the XOR pattern.',
            code: `import numpy as np
from sklearn.neural_network import MLPClassifier

features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
targets = np.array([0, 1, 1, 0])

model = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation="tanh",
    solver="lbfgs",
    max_iter=1000,
    random_state=7,
)
model.fit(features, targets)

for row, prediction in zip(features, model.predict(features)):
    print(f"{row.tolist()} -> {prediction}")`,
        },
        'rule-based-ai': {
            description: 'Build a transparent keyword-based assistant before moving to a trained model.',
            code: `def respond(message):
    text = message.lower()
    if "hello" in text:
        return "Hello! What would you like to explore?"
    if "machine learning" in text:
        return "Machine learning finds patterns from examples."
    if "python" in text:
        return "Python is useful for data science and AI."
    return "Try asking about Python or machine learning."

questions = [
    "Hello there",
    "How does machine learning work?",
    "Why use Python?",
]

for question in questions:
    print(question)
    print(respond(question))`,
        },
    };
    let selectedExample = examples[exampleSelect.value];

    function renderExample() {
        selectedExample = examples[exampleSelect.value];
        exampleDescription.textContent = selectedExample.description;
        exampleViewer.setValue(selectedExample.code);
        exampleViewer.refresh();
    }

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
    exampleSelect.addEventListener('change', renderExample);
    useExampleBtn.addEventListener('click', () => {
        editor.setValue(selectedExample.code);
        editor.focus();
        editor.setCursor(0, 0);
    });
    renderExample();
})();
