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
            code: `# A list stores several names that share the same type of data.
names = ["world", "Python", "developer"]

# Visit each name in the list, one at a time.
for name in names:
    # The f-string inserts the current name into the message.
    print(f"Hello, {name}!")`,
        },
        variables: {
            description: 'Store values, inspect their types, and format them in a readable message.',
            code: `# Strings hold text, integers hold whole numbers,
# floats hold decimals, and booleans hold True or False.
name = "Ada"          # str
age = 28              # int
height = 1.72         # float
is_learning = True    # bool

# Insert a variable directly into a formatted string.
print(f"{name} is {age} years old.")

# type() identifies the Python type of each value.
print(type(height).__name__, type(is_learning).__name__)`,
        },
        conditionals: {
            description: 'Use if, elif, and else to choose one path from a value.',
            code: `# This value is tested by each condition below.
temperature = 72

# The first condition that evaluates to True is the only one that runs.
if temperature >= 85:
    print("Bring water and find some shade.")
elif temperature >= 60:
    print("Perfect weather for a walk.")
# else handles every remaining value.
else:
    print("A light jacket would help.")`,
        },
        loops: {
            description: 'Iterate through values and build a running total.',
            code: `# The source values form an ordered list.
scores = [72, 88, 95, 81]

# Begin the accumulator at zero.
total = 0

# Add each score to the running total.
for score in scores:
    total += score

# Divide by the number of scores to calculate the mean.
average = total / len(scores)

# :.1f displays the result with one decimal place.
print(f"Average score: {average:.1f}")`,
        },
        functions: {
            description: 'Define a reusable function, return its result, and call it with different inputs.',
            code: `# def creates a reusable function with two input parameters.
def calculate_area(width, height):
    # return sends the calculated value back to the caller.
    return width * height

# Passing different arguments reuses the same calculation.
small_room = calculate_area(10, 12)
large_room = calculate_area(15, 18)

# Display the two returned values.
print(f"Small room: {small_room} sq ft")
print(f"Large room: {large_room} sq ft")`,
        },
        collections: {
            description: 'Access ordered list items and key-value data stored in a dictionary.',
            code: `# A list keeps ordered items and accesses them by position.
languages = ["Python", "JavaScript", "SQL"]

# A dictionary stores descriptive key-value pairs.
developer = {
    "name": "Ada",
    "role": "Software Developer",
    "favorite_language": languages[0],
}

# Print the complete list.
print(languages)

# Square brackets select a dictionary value by its key.
print(developer["name"])
print(developer["favorite_language"])`,
        },
        'numpy-stats': {
            description: 'Use NumPy to summarize a numeric dataset with mean, spread, and percentiles.',
            code: `# NumPy provides fast arrays and numerical summary functions.
import numpy as np

# Convert the readings into a NumPy array.
temperatures = np.array([68, 71, 74, 72, 69, 77, 75, 73])

# mean() finds the average; median() finds the middle value.
print(f"Mean: {temperatures.mean():.1f}")
print(f"Median: {np.median(temperatures):.1f}")

# Standard deviation describes how spread out the values are.
print(f"Std dev: {temperatures.std():.1f}")

# Percentiles show the boundaries of the middle 50% of the data.
print(f"25th-75th percentile: {np.percentile(temperatures, [25, 75])}")`,
        },
        'data-cleaning': {
            description: 'Remove missing entries, convert values, and keep a clean numeric dataset.',
            code: `# Raw data can mix valid numbers with missing or invalid values.
raw_sales = ["125", "98", "", None, "143", "not available", "110"]

# This list will contain only successfully converted numbers.
clean_sales = []

# Process every raw value independently.
for value in raw_sales:
    try:
        # float() converts numeric text into a usable decimal number.
        clean_sales.append(float(value))
    except (TypeError, ValueError):
        # Skip empty, missing, and non-numeric values.
        continue

# Report how much data survived the cleaning step.
print(f"Kept {len(clean_sales)} of {len(raw_sales)} rows")
print(f"Clean sales: {clean_sales}")
print(f"Total: {sum(clean_sales):.0f}")`,
        },
        'descriptive-stats': {
            description: 'Calculate central tendency and variation using Python statistics tools.',
            code: `# Python's statistics module supplies common summary calculations.
from statistics import mean, median, stdev

# A sample dataset of weekly study hours.
study_hours = [2, 3, 4, 4, 5, 7, 8, 3]

# The mean is the arithmetic average of all observations.
print(f"Average: {mean(study_hours):.1f} hours")

# The median is less affected by unusually large or small values.
print(f"Median: {median(study_hours):.1f} hours")

# Sample standard deviation summarizes the data's spread.
print(f"Sample std dev: {stdev(study_hours):.1f} hours")

# Range is the distance between the largest and smallest values.
print(f"Range: {max(study_hours) - min(study_hours)} hours")`,
        },
        'linear-regression': {
            description: 'Fit a small regression model and predict a numeric target from a new input.',
            code: `# LinearRegression learns a numeric relationship from examples.
from sklearn.linear_model import LinearRegression

# Each feature row contains the square footage of one property.
square_feet = [[800], [1000], [1200], [1500], [1800]]

# Each target is the matching price in thousands.
prices = [210, 250, 285, 340, 400]

# Create the model, then fit a line to the input-target pairs.
model = LinearRegression()
model.fit(square_feet, prices)

# Predict the target for a property not present in the training data.
prediction = model.predict([[1300]])[0]

# The coefficient is the learned price increase per square foot.
print(f"Predicted price: {prediction:.1f} thousand")
print(f"Price increase per square foot: {model.coef_[0]:.2f} thousand")`,
        },
        classification: {
            description: 'Train a logistic-regression classifier to label compact sensor readings.',
            code: `# Logistic regression predicts a category rather than a number.
from sklearn.linear_model import LogisticRegression

# Each row contains two sensor measurements for one observation.
readings = [[1, 2], [2, 1], [2, 3], [8, 9], [9, 8], [10, 9]]

# These labels are the categories the model should learn.
labels = ["normal", "normal", "normal", "alert", "alert", "alert"]

# Fit the model to the labeled training examples.
model = LogisticRegression()
model.fit(readings, labels)

# Predict a label for two new, previously unseen sensor readings.
for sample in [[2, 2], [9, 10]]:
    print(sample, "->", model.predict([sample])[0])`,
        },
        clustering: {
            description: 'Use K-means to discover groups without supplying labels to the model.',
            code: `# KMeans groups nearby points without using predefined labels.
from sklearn.cluster import KMeans

# Two-dimensional points will be assigned to discovered clusters.
points = [
    [1, 2], [2, 1], [2, 3],
    [8, 8], [9, 7], [10, 9],
]

# Create two clusters and use a fixed seed for repeatable results.
model = KMeans(n_clusters=2, random_state=0, n_init=10)

# fit_predict learns the centers and returns each point's group.
groups = model.fit_predict(points)

# Compare every point with the cluster assigned to it.
for point, group in zip(points, groups):
    print(f"{point} -> cluster {group}")

# Centers are the average position of the points in each cluster.
print("Cluster centers:", model.cluster_centers_)`,
        },
        'model-evaluation': {
            description: 'Measure a classifier on held-out data with accuracy and a confusion matrix.',
            code: `# Import a sample dataset, a model, and evaluation helpers.
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# Features describe each flower; the target stores its species.
data = load_iris()

# Hold back 25% of the rows to test performance after training.
x_train, x_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=7
)

# Train only on the training partition.
model = LogisticRegression(max_iter=500)
model.fit(x_train, y_train)

# Use the held-out features to create predictions for evaluation.
predictions = model.predict(x_test)

# Accuracy is the fraction of correct predictions.
print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")

# The confusion matrix shows correct and incorrect labels by class.
print("Confusion matrix:")
print(confusion_matrix(y_test, predictions))`,
        },
        'neural-network': {
            description: 'Train a small multi-layer neural network to learn the XOR pattern.',
            code: `# NumPy prepares numeric arrays for the neural network.
import numpy as np
# MLPClassifier creates a small multi-layer neural network.
from sklearn.neural_network import MLPClassifier

# XOR inputs have two binary features.
features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

# XOR is 1 only when the two inputs are different.
targets = np.array([0, 1, 1, 0])

# One hidden layer allows the model to learn this non-linear rule.
model = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation="tanh",
    solver="lbfgs",
    max_iter=1000,
    random_state=7,
)

# Training adjusts the network's internal weights.
model.fit(features, targets)

# Compare each input row with the trained network's prediction.
for row, prediction in zip(features, model.predict(features)):
    print(f"{row.tolist()} -> {prediction}")`,
        },
        'rule-based-ai': {
            description: 'Build a transparent keyword-based assistant before moving to a trained model.',
            code: `# This simple assistant uses explicit rules instead of training.
def respond(message):
    # Lowercase input makes keyword matching case-insensitive.
    text = message.lower()

    # Return immediately when a known keyword is found.
    if "hello" in text:
        return "Hello! What would you like to explore?"
    if "machine learning" in text:
        return "Machine learning finds patterns from examples."
    if "python" in text:
        return "Python is useful for data science and AI."

    # A fallback keeps the assistant useful for unknown messages.
    return "Try asking about Python or machine learning."

# Sample questions exercise each branch of the rules.
questions = [
    "Hello there",
    "How does machine learning work?",
    "Why use Python?",
]

# Show both the user's message and the generated response.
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
