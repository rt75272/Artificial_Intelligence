#!/usr/bin/env python3
"""Personal Portfolio Website.

A Flask-based personal website showcasing projects and technical expertise.
"""

import base64
import io
import logging
import os
import pickle
import random
import resource
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from functools import lru_cache

import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, send_file, url_for
from PIL import Image
from sklearn.ensemble import RandomForestRegressor

from habit_game import habit_bp
from website_blueprint import website_bp

# Configure application logging.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _json_object_body() -> dict | None:
    """Return a JSON object body, or None when the payload is not an object."""
    payload = request.get_json(silent=True)
    if payload is None:
        return {}
    return payload if isinstance(payload, dict) else None


# Initialize Flask application.
app = Flask(__name__)
app.register_blueprint(habit_bp)
app.register_blueprint(website_bp, url_prefix='/website')

# Global model variables.
digit_model = None
scaler = None
fab_yield_model = None
fab_feature_importance = {}
fab_prediction_sigma = 1.2
FAB_FEATURE_CONFIG = {
    'etch_uniformity': {'label': 'Etch Uniformity (%)', 'min': 80.0, 'max': 100.0, 'default': 95.0, 'step': 0.1},
    'overlay_error': {'label': 'Overlay Error (nm)', 'min': 0.5, 'max': 8.0, 'default': 2.0, 'step': 0.1},
    'particle_count': {'label': 'Particle Count (ppm)', 'min': 0.0, 'max': 120.0, 'default': 30.0, 'step': 1.0},
    'chamber_pressure': {'label': 'Chamber Pressure (mTorr)', 'min': 35.0, 'max': 75.0, 'default': 55.0, 'step': 0.5},
    'temperature_delta': {'label': 'Temperature Drift (°C)', 'min': -4.0, 'max': 4.0, 'default': 0.0, 'step': 0.1},
    'tool_age_days': {'label': 'Tool Age (days)', 'min': 30.0, 'max': 1500.0, 'default': 365.0, 'step': 5.0},
    'vibration_index': {'label': 'Vibration Index', 'min': 0.1, 'max': 2.5, 'default': 0.8, 'step': 0.1}
}

# Domain logic mapping wafer defect profiles to factory machines and actions.
DEFECT_PROFILES = [
    {
        'type': 'Center',
        'name': 'Center Defect Cluster',
        'machine': 'CMP Polish Head',
        'tool_id': 'CMP-POL-04',
        'action': 'Inspect for uneven pneumatic pressure & polish pad wear.',
        'yield_impact': '-4.2%',
        'severity': 'High',
        'mechanism': 'Slurry distribution imbalance or localized downforce anomaly during chemical mechanical planarization causing central dielectric over-polish.'
    },
    {
        'type': 'Edge-Ring',
        'name': 'Edge-Ring Anomaly',
        'machine': 'RTP Annealing Furnace',
        'tool_id': 'RTP-FURN-02',
        'action': 'Check zone 4 temperature controller & quartz ring alignment.',
        'yield_impact': '-8.7%',
        'severity': 'Critical',
        'mechanism': 'Thermal gradient mismatch near wafer periphery during rapid thermal processing leading to localized slip lines and gate oxide breakdown.'
    },
    {
        'type': 'Scratch',
        'name': 'Linear Surface Scratch',
        'machine': 'Wafer Handling Robot',
        'tool_id': 'ROBOT-ARM-01',
        'action': 'Inspect transfer blade for particle buildup & recalibrate pick-and-place alignment.',
        'yield_impact': '-2.1%',
        'severity': 'Medium',
        'mechanism': 'Mechanical abrasion or silicon micro-particulates on the vacuum transfer blade during inter-bay cassette transport.'
    },
    {
        'type': 'Random',
        'name': 'Random Particle Contamination',
        'machine': 'Cleanroom Ambient',
        'tool_id': 'HVAC-HEPA-BAY3',
        'action': 'Check HEPA filtration particle counts & laminar airflow velocity.',
        'yield_impact': '-0.8%',
        'severity': 'Low',
        'mechanism': 'Airborne sub-micron particulate fallout between lithography exposure and photoresist develop.'
    },
    {
        'type': 'Edge-Loc',
        'name': 'Localized Edge Defect',
        'machine': 'Litho Coater Track',
        'tool_id': 'LITH-EBR-03',
        'action': 'Calibrate Edge Bead Removal (EBR) solvent dispense nozzle & spin speed.',
        'yield_impact': '-3.5%',
        'severity': 'Medium',
        'mechanism': 'Incomplete edge bead removal causing photoresist flaking and peripheral pattern bridging.'
    },
    {
        'type': 'Donut',
        'name': 'Donut / Ring-Core Anomaly',
        'machine': 'ICP Plasma Etch Chamber',
        'tool_id': 'ETCH-ICP-02',
        'action': 'Verify RF coil tuning matching network and gas distribution showerhead holes.',
        'yield_impact': '-6.1%',
        'severity': 'High',
        'mechanism': 'Plasma density non-uniformity and reactive ion flux imbalance midway between center and wafer boundary.'
    },
    {
        'type': 'None',
        'name': 'Normal (Defect-Free)',
        'machine': 'All Systems Nominal',
        'tool_id': 'FAB-ONLINE',
        'action': 'No maintenance required. Wafer meets strict yield thresholds (>99.5%).',
        'yield_impact': '0.0%',
        'severity': 'Nominal',
        'mechanism': 'Normal baseline process operation with standard statistical yield distribution.'
    }
]

# Application configuration.
class Config:
    """Application configuration settings."""
    # Security configuration.
    SECRET_KEY = os.environ.get('SECRET_KEY') or secrets.token_hex(16)
    DATABASE_URL = os.environ.get('DATABASE_URL')
    # Development settings.
    DEBUG = os.environ.get('FLASK_ENV') == 'development'
    # Server configuration.
    HOST = os.environ.get('FLASK_HOST', '0.0.0.0')
    # Use Render's PORT if present, otherwise use FLASK_PORT or default 5000.
    PORT = int(os.environ.get('PORT') or os.environ.get('FLASK_PORT', 5000))

# Apply configuration to Flask app.
app.config.from_object(Config)

def load_sklearn_model():
    """Load the pre-trained scikit-learn model and scaler from disk.

    Returns:
        tuple: (model, scaler) if successful, (None, None) if failed.
    """
    try:
        logger.info("Loading digit recognition model...")
        # Get absolute path to app directory.
        app_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(app_dir, 'sklearn_digit_model.pkl')
        scaler_path = os.path.join(app_dir, 'sklearn_scaler.pkl')
        # Check if model file exists.
        if not os.path.exists(model_path):
            logger.error(f"Model file {model_path} not found!")
            return None, None
        # Load the trained model.
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        # Load the data scaler.
        scaler = None
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
        logger.info("Model loaded successfully")
        return model, scaler
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return None, None

def enhanced_preprocess(image_data: str) -> np.ndarray | None:
    """Convert base64 image data to normalized numpy array for model prediction.

    Args:
        image_data: Base64 encoded image string from HTML5 canvas.

    Returns:
        numpy.ndarray: Processed 784-element array ready for model input, 
                      or None if processing fails.
    """
    try:
        # Remove data URL prefix if present.
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        # Decode base64 image data.
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        # Convert to grayscale if needed.
        if image.mode != 'L':
            image = image.convert('L')
        # Find the bounding box of drawn content.
        bbox = image.getbbox()
        if bbox:
            left, top, right, bottom = bbox
            width = right - left
            height = bottom - top
            # Add padding to preserve aspect ratio.
            padding = int(0.2 * max(width, height))
            left = max(0, left - padding)
            top = max(0, top - padding)
            right = min(image.width, right + padding)
            bottom = min(image.height, bottom + padding)
            image = image.crop((left, top, right, bottom))
        # Resize to MNIST standard 28x28 pixels.
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        # Convert to numpy array.
        img_array = np.array(image, dtype=np.float32)
        # Invert colors if needed (MNIST expects white on black).
        if np.mean(img_array) > 127:
            img_array = 255 - img_array
        # Normalize pixel values to [0, 1] range.
        img_array = img_array / 255.0
        # Flatten to 784-element vector.
        img_array = img_array.reshape(1, 784)
        return img_array
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return None

def _register_template_route(
    rule: str,
    endpoint: str,
    template_name: str,
    *,
    aliases: tuple[str, ...] = (),
    context_factory: Callable[[], dict] | None = None,
) -> None:
    """Register a route that renders a static template, with optional aliases."""
    def _render_view():
        context = context_factory() if context_factory else {}
        return render_template(template_name, **context)

    _render_view.__name__ = endpoint
    app.add_url_rule(rule, endpoint=endpoint, view_func=_render_view)
    for idx, alias in enumerate(aliases):
        app.add_url_rule(alias, endpoint=f"{endpoint}__alias_{idx}", view_func=_render_view)


_register_template_route('/', 'home', 'home.html')
_register_template_route('/about', 'about', 'about.html')
_register_template_route('/data-engineering', 'data_engineering', 'data_engineering.html')
_register_template_route('/software-development', 'software_development', 'software_development.html')
_register_template_route('/web-development', 'web_development', 'web_development.html')
_register_template_route('/ai-ml', 'ai_ml', 'ai_ml.html')

@app.route('/resume')
def resume():
    """Serve the personal resume PDF."""
    resume_path = os.path.join(app.root_path, 'Resume.pdf')
    if not os.path.exists(resume_path):
        return "Resume not found.", 404
    return send_file(resume_path, as_attachment=False, mimetype='application/pdf')

_register_template_route('/cycling', 'cycling', 'cycling.html')
_register_template_route('/projects', 'projects', 'projects.html')
_register_template_route('/demos/handwriting', 'handwriting_demo', 'handwriting.html')
_register_template_route('/demos/linear-regression', 'linear_regression_demo', 'linear_regression_demo.html')
_register_template_route('/demos/kmeans', 'kmeans_demo', 'kmeans_demo.html')
_register_template_route('/demos/decision-tree', 'decision_tree_demo', 'decision_tree_demo.html')
_register_template_route('/demos/neural-network', 'neural_network_demo', 'neural_network_demo.html')
_register_template_route('/demos/svm', 'svm_demo', 'svm_demo.html')
_register_template_route(
    '/demos/wafer-sandbox',
    'wafer_sandbox_demo',
    'wafer_sandbox.html',
    aliases=('/wafer-sandbox',),
)
_register_template_route('/demos/game-of-life', 'game_of_life_demo', 'game_of_life.html')
_register_template_route(
    '/demos/fab-yield-intelligence',
    'fab_yield_intelligence_demo',
    'fab_yield_intelligence.html',
    context_factory=lambda: {'fab_features': FAB_FEATURE_CONFIG},
)
_register_template_route('/demos/pathfinding', 'pathfinding_demo', 'pathfinding.html')

IDE_ENABLED = os.environ.get('AI_IDE_ENABLED', '1') != '0'
IDE_TIMEOUT = 10
IDE_MAX_OUTPUT = 20000
IDE_MAX_CODE = 50000
IDE_MAX_COMMAND = 500
IDE_MIN_PROCESSES = 64
IDE_PROCESS_HEADROOM = 32


def _current_user_thread_count() -> int:
    """Count threads owned by the app user, as RLIMIT_NPROC does on Linux."""
    user_id = str(os.getuid())
    thread_count = 0
    for entry in os.scandir('/proc'):
        if not entry.name.isdigit():
            continue
        try:
            with open(os.path.join(entry.path, 'status'), encoding='utf-8') as fh:
                values = fh.readlines()
        except OSError:
            continue

        owner_id = next(
            (
                line.split()[1]
                for line in values
                if line.startswith('Uid:')
            ),
            '',
        )
        if owner_id != user_id:
            continue
        thread_count += next(
            (
                int(line.split()[1])
                for line in values
                if line.startswith('Threads:')
            ),
            1,
        )
    return thread_count


def _ide_limits(process_limit: int) -> None:
    """Apply resource limits to the shell subprocess."""
    resource.setrlimit(resource.RLIMIT_CPU, (IDE_TIMEOUT, IDE_TIMEOUT))
    resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (5 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_NPROC, (process_limit,) * 2)


def _ide_process_limit() -> int:
    """Allow limited child creation without blocking unrelated user processes."""
    # Linux counts NPROC across the whole user, not just this subprocess.
    # Preserve a small allowance while allowing the server to run on shared
    # development hosts with unrelated processes owned by the same account.
    return max(
        IDE_MIN_PROCESSES,
        _current_user_thread_count() + IDE_PROCESS_HEADROOM,
    )


@app.route('/ide')
def ide():
    """Render the interactive Python IDE page."""
    return render_template('ide.html', ide_enabled=IDE_ENABLED)


@app.route('/api/ide/run', methods=['POST'])
def ide_run():
    """Save the editor code as main.py and run a shell command next to it."""
    if not IDE_ENABLED:
        return jsonify({'error': 'The IDE is disabled on this server.'}), 403
    data = _json_object_body()
    if data is None:
        return jsonify({'error': 'JSON body must be an object.'}), 400
    code = data.get('code', '')
    command = (data.get('command') or 'python3 main.py').strip()
    if not isinstance(code, str) or not isinstance(command, str):
        return jsonify({'error': 'Invalid request.'}), 400
    if len(code) > IDE_MAX_CODE or len(command) > IDE_MAX_COMMAND:
        return jsonify({'error': 'Code or command too long.'}), 400
    shell = shutil.which('zsh') or shutil.which('bash') or '/bin/sh'
    workdir = tempfile.mkdtemp(prefix='ide_')
    try:
        with open(os.path.join(workdir, 'main.py'), 'w', encoding='utf-8') as fh:
            fh.write(code)
        # `python`/`python3` resolve to the interpreter running the app
        env = {
            'PATH': os.path.dirname(sys.executable) + os.pathsep + '/usr/local/bin:/usr/bin:/bin',
            'HOME': workdir,
            'TERM': 'dumb',
            'PYTHONDONTWRITEBYTECODE': '1',
            'PYTHONUNBUFFERED': '1',
            'OPENBLAS_NUM_THREADS': '1',
            'OMP_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1',
        }
        started = time.time()
        process_limit = _ide_process_limit()
        try:
            proc = subprocess.run(
                [shell, '-c', command], cwd=workdir, env=env, capture_output=True,
                timeout=IDE_TIMEOUT,
                preexec_fn=lambda: _ide_limits(process_limit),
                stdin=subprocess.DEVNULL,
            )
            out, err, rc, timed_out = proc.stdout, proc.stderr, proc.returncode, False
        except subprocess.TimeoutExpired as exc:
            out, err, rc, timed_out = exc.stdout or b'', exc.stderr or b'', 124, True

        def decode(output: bytes) -> str:
            return output[:IDE_MAX_OUTPUT].decode('utf-8', 'replace')

        return jsonify({
            'stdout': decode(out), 'stderr': decode(err), 'exit_code': rc,
            'timed_out': timed_out, 'shell': os.path.basename(shell),
            'elapsed': round(time.time() - started, 3),
        })
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

_register_template_route('/demos/monte-carlo-pi', 'monte_carlo_pi_demo', 'monte_carlo_pi.html')
_register_template_route('/demos/password-strength', 'password_strength_demo', 'password_strength.html')
_register_template_route('/demos/chatbot', 'chatbot_demo', 'chatbot.html')
_register_template_route('/demos/particle-swarm', 'particle_swarm_demo', 'particle_swarm_demo.html')
_register_template_route('/demos/ai-game', 'ai_game_demo', 'ai_game.html')
_register_template_route('/demos/neuromorphic-brain', 'neuromorphic_brain_demo', 'neuromorphic_brain.html')
_register_template_route('/demos/spiking-neural-network', 'spiking_neural_network_demo', 'spiking_neural_network.html')
_register_template_route('/demos/questlog', 'questlog_demo', 'questlog.html')
_register_template_route('/learn', 'learn', 'learn.html')

@app.route('/learn-electrician')
def learn_electrician():
    """Redirect the legacy electrician landing page to its Learn category."""
    return redirect(url_for('learn') + '#electrician')

@app.route('/learn-electrician/<topic>')
def learn_electrician_topic(topic):
    """Render a specific electrician apprenticeship topic."""
    topics = {
        'ohms-law': {
            'title': "Ohm's Law", 
            'icon': 'fa-plug',
            'content': "Ohm's Law describes the relationship between Voltage (V), Current (I), and Resistance (R). The core formula is V = I × R. The Power Formula (Watt's Law) adds Power (P) in watts, where P = V × I. These form the absolute foundation of circuit design and troubleshooting.",
            'interactive_type': 'ohms-law-calc',
            'quiz': [
                {
                    'q': 'If a circuit has a voltage of 120V and a resistance of 60Ω, what is the current?',
                    'opts': ['2A', '0.5A', '7200A', '60A'],
                    'answer': 0,
                    'ok': '✓ Correct! I = V / R. 120 / 60 = 2A.',
                    'bad': '✗ Not quite. Remember I = V / R.'
                },
                {
                    'q': 'What happens to current if resistance increases and voltage stays the same?',
                    'opts': ['Increases', 'Decreases', 'Stays the same', 'Goes to zero'],
                    'answer': 1,
                    'ok': '✓ Correct! Current is inversely proportional to resistance.',
                    'bad': '✗ Not quite. If resistance goes up, it is harder for current to flow.'
                },
                {
                    'q': 'What is the power consumed by a 120V circuit drawing 10 amps?',
                    'opts': ['12 Watts', '1200 Watts', '120 Watts', '14400 Watts'],
                    'answer': 1,
                    'ok': '✓ Correct! Power = Voltage × Current. 120V × 10A = 1200W.',
                    'bad': '✗ Not quite. Use the Power formula: P = V × I.'
                }
            ]
        },
        'series-parallel': {
            'title': "Series vs. Parallel Circuits", 
            'icon': 'fa-network-wired',
            'content': "In a series circuit, components are connected end-to-end, so the same current flows through all of them. In a parallel circuit, components are connected across the same voltage points, so the voltage is the same across each, but the current splits. Most house wiring is parallel so turning off one light doesn't turn off all of them.",
            'interactive_type': 'series-parallel-vis',
            'quiz': [
                {
                    'q': 'In a series circuit, what happens if one light bulb burns out?',
                    'opts': ['The others get brighter', 'The others get dimmer', 'All bulbs go out', 'Nothing changes'],
                    'answer': 2,
                    'ok': '✓ Correct! A series circuit has only one path for current. If it breaks, current stops.',
                    'bad': '✗ Not quite. Think about the path of the current.'
                },
                {
                    'q': 'How are outlets in a standard residential room wired?',
                    'opts': ['In Series', 'In Parallel', 'Both', 'Neither'],
                    'answer': 1,
                    'ok': '✓ Correct! They are in parallel so they all receive 120V independent of each other.',
                    'bad': '✗ Not quite. If they were in series, unplugging a lamp would kill the TV.'
                }
            ]
        },
        'safety': {
            'title': "Electrical Safety", 
            'icon': 'fa-shield-alt',
            'content': "Safety is paramount in electrical work. Lockout/Tagout (LOTO) is a safety procedure used to ensure that dangerous machines are properly shut off and not able to be started up again prior to the completion of maintenance. Arc flash and shock are the two primary electrical hazards.",
            'interactive_type': 'none',
            'quiz': [
                {
                    'q': 'What is the primary purpose of Lockout/Tagout (LOTO)?',
                    'opts': ['To save energy', 'To prevent accidental re-energization', 'To organize equipment', 'To pass inspection'],
                    'answer': 1,
                    'ok': '✓ Correct! LOTO ensures equipment is safely de-energized and cannot be turned on.',
                    'bad': '✗ Not quite. It is a critical safety measure for maintenance.'
                },
                {
                    'q': 'Which of the following is NOT an acceptable way to test if a wire is live?',
                    'opts': ['Non-contact voltage tester', 'Multimeter', 'Touching it quickly', 'Plug-in tester'],
                    'answer': 2,
                    'ok': '✓ Correct! Never touch a wire to test if it is live.',
                    'bad': '✗ Not quite. Always use a proper testing device.'
                }
            ]
        },
        'nec': {
            'title': "National Electrical Code (NEC)", 
            'icon': 'fa-book-open',
            'content': "The NEC is a standard for the safe installation of electrical wiring and equipment. It is updated every three years (e.g., 2017, 2020, 2023) and is adopted by states and municipalities as law. Understanding how to navigate the index and articles is a vital skill.",
            'interactive_type': 'none',
            'quiz': [
                {
                    'q': 'How often is the National Electrical Code (NEC) typically updated?',
                    'opts': ['Every year', 'Every 2 years', 'Every 3 years', 'Every 5 years'],
                    'answer': 2,
                    'ok': '✓ Correct! The NFPA updates the NEC every 3 years.',
                    'bad': '✗ Not quite. The cycle is every three years.'
                }
            ]
        },
        'ac-dc': {
            'title': "AC/DC Theory", 
            'icon': 'fa-lightbulb',
            'content': "Alternating Current (AC) periodically reverses direction, which is standard for grid power because it can be easily transformed to different voltages. Direct Current (DC) flows in one direction, typical in batteries, solar panels, and electronics.",
            'interactive_type': 'ac-dc-vis',
            'quiz': [
                {
                    'q': 'Why is AC predominantly used for power distribution instead of DC?',
                    'opts': ['It is safer', 'It can easily be stepped up/down with transformers', 'It is cheaper to generate', 'It travels faster'],
                    'answer': 1,
                    'ok': '✓ Correct! Transformers allow AC voltage to be stepped up for efficient long-distance transmission.',
                    'bad': '✗ Not quite. The main advantage is voltage transformation.'
                },
                {
                    'q': 'Which frequency is standard for AC power in North America?',
                    'opts': ['50 Hz', '60 Hz', '120 Hz', '240 Hz'],
                    'answer': 1,
                    'ok': '✓ Correct! 60 Hz is standard in the US and Canada.',
                    'bad': '✗ Not quite. The standard frequency in North America is 60 cycles per second.'
                }
            ]
        },
        'tools': {
            'title': "Tools & Materials", 
            'icon': 'fa-tools',
            'content': "Electricians use multimeters to measure voltage, current, and resistance. Wire strippers are used to remove insulation, and lineman's pliers are used for cutting, twisting, and gripping wires. Materials like EMT conduit and THHN wire are standard in commercial settings.",
            'interactive_type': 'none',
            'quiz': [
                {
                    'q': 'What tool is best for measuring if a circuit is live (has voltage)?',
                    'opts': ['Lineman pliers', 'Wire strippers', 'Multimeter / Voltage tester', 'Tape measure'],
                    'answer': 2,
                    'ok': '✓ Correct! A multimeter or voltage tester safely indicates presence of voltage.',
                    'bad': '✗ Not quite. You need a tool designed to read electrical properties.'
                }
            ]
        },
        'transformers': {
            'title': "Transformers", 
            'icon': 'fa-charging-station',
            'content': "A transformer transfers electrical energy between two or more circuits through electromagnetic induction. They are used to 'step up' or 'step down' AC voltages. A step-down transformer has fewer turns on the secondary coil than on the primary.",
            'interactive_type': 'none',
            'quiz': [
                {
                    'q': 'Can a standard transformer change DC voltage?',
                    'opts': ['Yes, just like AC', 'No, transformers only work with AC', 'Only if it is a step-up', 'Only if it is a step-down'],
                    'answer': 1,
                    'ok': '✓ Correct! Electromagnetic induction requires a changing magnetic field, which AC provides.',
                    'bad': '✗ Not quite. Transformers rely on the alternating magnetic field of AC.'
                },
                {
                    'q': 'A transformer has 100 turns on the primary and 50 turns on the secondary. If 120V is applied to the primary, what is the secondary voltage?',
                    'opts': ['240V', '60V', '120V', '0V'],
                    'answer': 1,
                    'ok': '✓ Correct! It is a 2:1 step-down transformer. 120 / 2 = 60V.',
                    'bad': '✗ Not quite. The voltage ratio is the same as the turns ratio.'
                }
            ]
        },
        'wire-sizing': {
            'title': "Wire Sizing & Ampacity", 
            'icon': 'fa-ruler',
            'content': "American Wire Gauge (AWG) determines the physical thickness of a wire. A smaller AWG number means a thicker wire. 'Ampacity' is the maximum current a conductor can carry continuously without exceeding its temperature rating.",
            'interactive_type': 'none',
            'quiz': [
                {
                    'q': 'Which wire is thicker?',
                    'opts': ['14 AWG', '12 AWG', '10 AWG', 'They are the same'],
                    'answer': 2,
                    'ok': '✓ Correct! In the AWG system, a smaller number indicates a thicker wire.',
                    'bad': '✗ Not quite. The AWG scale is inverse—smaller numbers mean thicker wire.'
                },
                {
                    'q': 'What is the standard breaker size for a 12 AWG copper wire in a residential setting?',
                    'opts': ['15 Amp', '20 Amp', '30 Amp', '50 Amp'],
                    'answer': 1,
                    'ok': '✓ Correct! 12 AWG is typically protected by a 20 Amp breaker.',
                    'bad': '✗ Not quite. 12 AWG is standard for 20A circuits.'
                }
            ]
        },
        'motors': {
            'title': "Motors & Generators", 
            'icon': 'fa-cogs',
            'content': "Motors convert electrical energy into mechanical energy, while generators convert mechanical energy into electrical energy. Both rely on electromagnetism. Three-phase motors are extremely common in industrial applications due to their efficiency and smooth power delivery.",
            'interactive_type': 'none',
            'quiz': [
                {
                    'q': 'What does a generator do?',
                    'opts': ['Converts electrical energy to mechanical', 'Converts mechanical energy to electrical', 'Stores electricity', 'Steps down voltage'],
                    'answer': 1,
                    'ok': '✓ Correct! Generators take mechanical spinning force and turn it into electricity.',
                    'bad': '✗ Not quite. A generator generates electricity from motion.'
                }
            ]
        },
        'grounding': {
            'title': "Grounding & Bonding", 
            'icon': 'fa-bolt',
            'content': "Grounding is a direct connection to the earth to help safely dissipate fault currents and lightning. Bonding is connecting all metal parts of an electrical system together to ensure there's no voltage difference between them, preventing shock hazards.",
            'interactive_type': 'none',
            'quiz': [
                {
                    'q': 'What is the purpose of bonding?',
                    'opts': ['To create a path to the earth', 'To ensure metal parts have the same electrical potential', 'To increase voltage', 'To act as a neutral wire'],
                    'answer': 1,
                    'ok': '✓ Correct! Bonding ties metal parts together so there is no voltage difference that could shock someone.',
                    'bad': '✗ Not quite. Grounding connects to earth, bonding connects parts together.'
                }
            ]
        }
    }
    
    topic_data = topics.get(topic)
    if not topic_data:
        return render_template('404.html'), 404
        
    return render_template('learn_electrician_topic.html', topic_data=topic_data)

@app.route('/api/svm', methods=['POST'])
def train_svm():
    """Train an SVM classifier and return decision boundary with support vectors.

    Expected JSON input:
        {"points": [{"x": 0.5, "y": 0.3, "class": 0}, ...]}.

    Returns:
        JSON response with decision boundary grid and support vector indices.
    """
    try:
        from sklearn.svm import SVC
        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        points = data.get('points', [])
        if len(points) < 2:
            return jsonify({'error': 'Need at least 2 points'}), 400
        # Extract features and labels.
        X = np.array([[p['x'], p['y']] for p in points])
        y = np.array([p['class'] for p in points])
        # Check if we have both classes.
        if len(np.unique(y)) < 2:
            return jsonify({'error': 'Need points from both classes'}), 400
        # Train SVM with linear kernel.
        model = SVC(kernel='linear', C=1.0)
        model.fit(X, y)
        # Get support vectors.
        support_indices = model.support_.tolist()
        # Generate prediction grid.
        grid_size = 50
        grid = []
        confidence_grid = []
        for i in range(grid_size):
            row = []
            conf_row = []
            for j in range(grid_size):
                x_coord = j / grid_size
                y_coord = i / grid_size
                pred = model.predict([[x_coord, y_coord]])[0]
                # Get decision function value for margin visualization.
                decision_val = model.decision_function([[x_coord, y_coord]])[0]
                row.append(int(pred))
                conf_row.append(float(decision_val))
            grid.append(row)
            confidence_grid.append(conf_row)
        return jsonify({
            'grid': grid,
            'confidence': confidence_grid,
            'support_vectors': support_indices
        })
    except Exception as e:
        logger.error(f"SVM training error: {str(e)}")
        return jsonify({'error': 'Training failed'}), 500

@app.route('/api/neural-network', methods=['POST'])
def predict_pattern():
    """Process drawn pattern and return neuron activations.

    Expected JSON input:
        {"pixels": [[0.1, 0.5, ...], ...]}.

    Returns:
        JSON response with layer activations and prediction.
    """
    try:
        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        pixels = data.get('pixels', [])
        if not pixels:
            return jsonify({'error': 'No pixel data provided'}), 400
        # Convert to numpy array.
        pixel_array = np.array(pixels)
        from PIL import Image as PILImage
        from PIL import ImageOps
        img = PILImage.fromarray(pixel_array.astype('uint8'))
        # Invert if needed so digit is white on black background.
        img_array = np.array(img)
        if np.mean(img_array) > 127:
            img = ImageOps.invert(img)
        # Find bounding box of drawn content.
        img_array = np.array(img)
        rows = np.any(img_array > 30, axis=1)
        cols = np.any(img_array > 30, axis=0)
        if rows.any() and cols.any():
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            # Crop to content with padding.
            pad = 10
            rmin = max(0, rmin - pad)
            rmax = min(img_array.shape[0], rmax + pad)
            cmin = max(0, cmin - pad)
            cmax = min(img_array.shape[1], cmax + pad)
            img = img.crop((cmin, rmin, cmax, rmax))
        # Resize to 20x20 maintaining aspect ratio.
        img.thumbnail((20, 20), PILImage.Resampling.LANCZOS)
        # Create 28x28 image with digit centered.
        final_img = PILImage.new('L', (28, 28), 0)
        offset_x = (28 - img.width) // 2
        offset_y = (28 - img.height) // 2
        final_img.paste(img, (offset_x, offset_y))
        # Convert to array and normalize.
        img_array = np.array(final_img)
        flat_pixels = img_array.flatten() / 255.0
        # Use trained model for actual prediction if available.
        if digit_model is not None:
            # Apply scaler if available.
            if scaler is not None:
                flat_pixels = scaler.transform([flat_pixels])[0]
            # Get prediction from trained model.
            prediction = digit_model.predict([flat_pixels])[0]
            # Get probability estimates if available.
            if hasattr(digit_model, 'predict_proba'):
                probabilities = digit_model.predict_proba([flat_pixels])[0]
            else:
                # Create one-hot style probabilities.
                probabilities = np.zeros(10)
                probabilities[prediction] = 1.0
        else:
            # Fallback if no model available.
            logger.warning("No trained model available, using random prediction")
            prediction = 0
            probabilities = np.random.dirichlet(np.ones(10))
        # Generate layer activations for visualization.
        input_size = len(flat_pixels)
        hidden1_size = 64
        hidden2_size = 32
        # Create synthetic layer activations based on input.
        np.random.seed(int(flat_pixels.sum() * 1000) % 2**32)
        w1 = np.random.randn(input_size, hidden1_size) * 0.1
        w2 = np.random.randn(hidden1_size, hidden2_size) * 0.1
        # Forward pass for visualization.
        h1 = np.maximum(0, np.dot(flat_pixels, w1))
        h2 = np.maximum(0, np.dot(h1, w2))
        # Sample neurons for visualization.
        layer1_activations = h1[:16].tolist()
        layer2_activations = h2[:16].tolist()
        output_activations = probabilities.tolist()
        return jsonify({
            'layer1': layer1_activations,
            'layer2': layer2_activations,
            'output': output_activations,
            'prediction': int(prediction)
        })
    except Exception as e:
        logger.error(f"Neural network prediction error: {str(e)}")
        return jsonify({'error': 'Prediction failed'}), 500

@app.route('/api/game-of-life', methods=['POST'])
def step_game_of_life():
    """Compute the next Game of Life generation from a provided grid.

    Expected JSON input:
        {"grid": [[0,1,0,...], ...]}.

    Returns:
        JSON response with the updated grid.
    """
    try:
        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        grid = data.get('grid', [])
        if (
            not isinstance(grid, list)
            or not grid
            or any(not isinstance(row, list) or not row for row in grid)
        ):
            return jsonify({'error': 'Grid must be a non-empty 2D array.'}), 400
        width = len(grid[0])
        if any(len(row) != width for row in grid):
            return jsonify({'error': 'Grid rows must have equal lengths.'}), 400
        if any(cell not in (0, 1) for row in grid for cell in row):
            return jsonify({'error': 'Grid cells must be 0 or 1.'}), 400
        arr = np.array(grid, dtype=int)
        # Use numpy roll to sum neighbors with wrap-around boundaries.
        neighbors = (
            np.roll(np.roll(arr, 1, 0), 1, 1) + np.roll(np.roll(arr, 1, 0), 0, 1) +
            np.roll(np.roll(arr, 1, 0), -1, 1) + np.roll(np.roll(arr, 0, 0), 1, 1) +
            np.roll(np.roll(arr, 0, 0), -1, 1) + np.roll(np.roll(arr, -1, 0), 1, 1) +
            np.roll(np.roll(arr, -1, 0), 0, 1) + np.roll(np.roll(arr, -1, 0), -1, 1)
        )
        new_arr = ((neighbors == 3) | ((arr == 1) & (neighbors == 2))).astype(int)
        return jsonify({'grid': new_arr.tolist()})
    except Exception as e:
        logger.error(f"Game of Life step error: {str(e)}")
        return jsonify({'error': 'Step failed'}), 500


@app.route('/api/pathfinding', methods=['POST'])
def solve_pathfinding():
    """Solve a grid shortest path with A* (4-neighbor)."""
    try:
        import heapq
        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        grid = data.get('grid', [])
        start = data.get('start')
        goal = data.get('goal')
        if (
            not isinstance(grid, list)
            or not grid
            or any(not isinstance(row, list) or not row for row in grid)
            or start is None
            or goal is None
        ):
            return jsonify({'error': 'Missing grid, start, or goal.'}), 400
        rows = len(grid)
        cols = len(grid[0])
        if any(len(row) != cols for row in grid):
            return jsonify({'error': 'Grid rows must have equal lengths.'}), 400
        if any(cell not in (0, 1) for row in grid for cell in row):
            return jsonify({'error': 'Grid cells must be 0 or 1.'}), 400
        try:
            if len(start) != 2 or len(goal) != 2:
                raise ValueError
            sr, sc = int(start[0]), int(start[1])
            gr, gc = int(goal[0]), int(goal[1])
        except (TypeError, ValueError):
            return jsonify({'error': 'Start and goal must be [row, column].'}), 400
        if not (0 <= sr < rows and 0 <= sc < cols and 0 <= gr < rows and 0 <= gc < cols):
            return jsonify({'error': 'Start or goal out of bounds.'}), 400
        if grid[sr][sc] == 1 or grid[gr][gc] == 1:
            return jsonify({'error': 'Start/goal cannot be on a wall.'}), 400
        def h(r, c):
            return abs(r - gr) + abs(c - gc)
        open_heap = []
        heapq.heappush(open_heap, (h(sr, sc), 0, (sr, sc)))
        came_from = {}
        g_score = {(sr, sc): 0}
        closed = set()
        while open_heap:
            _, g, (r, c) = heapq.heappop(open_heap)
            if (r, c) in closed:
                continue
            closed.add((r, c))
            if (r, c) == (gr, gc):
                path = [(gr, gc)]
                while path[-1] != (sr, sc):
                    path.append(came_from[path[-1]])
                path.reverse()
                return jsonify({'path': path})
            for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
                    ng = g + 1
                    if ng < g_score.get((nr, nc), 1e9):
                        g_score[(nr, nc)] = ng
                        came_from[(nr, nc)] = (r, c)
                        heapq.heappush(open_heap, (ng + h(nr, nc), ng, (nr, nc)))
        return jsonify({'path': []})
    except Exception as e:
        logger.error(f"Pathfinding error: {e}")
        return jsonify({'error': 'Pathfinding failed.'}), 500

@app.route('/api/monte-carlo-pi', methods=['POST'])
def monte_carlo_pi():
    """Estimate π using Monte Carlo sampling in a unit square."""
    try:
        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        raw_samples = data.get('samples', 10000)
        if isinstance(raw_samples, bool):
            return jsonify({'error': 'Invalid sample count.'}), 400
        try:
            samples = int(raw_samples)
        except (TypeError, ValueError):
            return jsonify({'error': 'Invalid sample count.'}), 400
        if isinstance(raw_samples, float) and not raw_samples.is_integer():
            return jsonify({'error': 'Invalid sample count.'}), 400
        if samples <= 0 or samples > 5_000_000:
            return jsonify({'error': 'Invalid sample count.'}), 400
        # Generate random points in [-1,1]x[-1,1].
        xy = np.random.uniform(-1.0, 1.0, size=(samples, 2))
        # Count points inside unit circle.
        dist_sq = xy[:,0]*xy[:,0] + xy[:,1]*xy[:,1]
        inside_mask = dist_sq <= 1.0
        inside = int(np.sum(inside_mask))
        pi_est = 4.0 * inside / float(samples)
        # Return a subset of points for visualization (max 2000).
        viz_count = min(samples, 2000)
        viz_idx = np.random.choice(samples, viz_count, replace=False)
        viz_points = xy[viz_idx].tolist()
        viz_inside = inside_mask[viz_idx].tolist()
        return jsonify({'pi': float(pi_est), 'inside': inside, 'total': samples, 'points': viz_points, 'points_inside': viz_inside})
    except Exception as e:
        logger.error(f"Monte Carlo error: {e}")
        return jsonify({'error': 'Computation failed.'}), 500

@app.route('/api/chatbot', methods=['POST'])
def chatbot_response():
    """Generate chatbot response using rule-based NLP."""
    try:
        import random
        import re
        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        message = data.get('message', '')
        if not isinstance(message, str):
            return jsonify({'error': 'Message must be text.'}), 400
        message = message.lower().strip()
        if not message:
            return jsonify({'response': 'Please say something!'})
        # Greeting patterns.
        if re.search(r'\b(hi|hello|hey|greetings|sup|howdy)\b', message):
            responses = ['Hello! How can I help you today?', 'Hi there! What would you like to know?', 'Hey! Ask me anything about AI or machine learning.', 'Greetings! Ready to chat?', 'Hi! Great to see you here.', 'Hello! What brings you here today?']
            return jsonify({'response': random.choice(responses)})
        # Farewell patterns.
        if re.search(r'\b(bye|goodbye|see you|farewell|later|cya)\b', message):
            responses = ['Goodbye! Have a great day!', 'See you later!', 'Bye! Come back anytime.', 'Take care!', 'Until next time!', 'Farewell! Happy coding!']
            return jsonify({'response': random.choice(responses)})
        # Name query.
        if re.search(r'\b(your name|who are you|what are you|introduce yourself)\b', message):
            responses = ["I'm a simple rule-based chatbot created to demonstrate conversational AI. I use pattern matching and predefined responses.", "I'm an AI chatbot designed to chat about technology and answer questions!", "I'm a conversational bot that loves talking about AI, ML, and programming."]
            return jsonify({'response': random.choice(responses)})
        # Help query.
        if re.search(r'\b(help|what can you do|commands|capabilities)\b', message):
            responses = ['I can chat about AI, machine learning, answer basic questions, and have simple conversations. Try asking me about neural networks, Python, or just say hello!', 'I love discussing technology! Ask me about AI, ML, programming, or just have a casual chat.', 'I can help with questions about machine learning, Python, data science, and more. What interests you?']
            return jsonify({'response': random.choice(responses)})
        # Machine learning questions.
        if re.search(r'\b(machine learning|ml|deep learning|supervised|unsupervised)\b', message):
            responses = ['Machine learning is fascinating! It allows computers to learn from data without explicit programming.', 'ML has three main types: supervised learning (labeled data), unsupervised learning (patterns), and reinforcement learning (rewards)!', 'Machine learning powers everything from recommendation systems to self-driving cars!', 'Interesting ML fact: Neural networks can learn incredibly complex patterns that even humans struggle to define.']
            return jsonify({'response': random.choice(responses)})
        # Neural networks.
        if re.search(r'\b(neural network|deep learning|cnn|rnn|transformer)\b', message):
            responses = ['Neural networks are inspired by the human brain and excel at pattern recognition.', 'Deep learning uses multi-layer neural networks to learn hierarchical representations of data.', 'CNNs are great for images, RNNs for sequences, and Transformers have revolutionized NLP!', 'Neural networks learn by adjusting weights through backpropagation. Pretty cool, right?']
            return jsonify({'response': random.choice(responses)})
        # AI general.
        if re.search(r'\b(artificial intelligence|ai|intelligent|robots)\b', message):
            responses = ['AI and ML are transforming industries from healthcare to finance.', 'Artificial intelligence aims to create systems that can perform tasks requiring human-like intelligence.', 'AI is everywhere now - from voice assistants to recommendation engines!', 'The future of AI is exciting! We are seeing breakthroughs in natural language and computer vision.']
            return jsonify({'response': random.choice(responses)})
        # Python questions.
        if re.search(r'\bpython\b', message):
            responses = ['Python is an excellent language for AI and data science! Libraries like NumPy, scikit-learn, and TensorFlow make it powerful for ML tasks.', 'Python is popular because of its simplicity and powerful libraries. Great choice for beginners and experts alike!', 'Fun fact: Python is named after Monty Python, not the snake! 🐍', 'Python libraries like Pandas, NumPy, and Matplotlib make data analysis incredibly efficient.']
            return jsonify({'response': random.choice(responses)})
        # Programming.
        if re.search(r'\b(code|coding|program|developer|software)\b', message):
            responses = ['Programming is like solving puzzles - challenging but rewarding!', 'The best way to learn coding is by building projects. What are you working on?', 'Every expert programmer was once a beginner. Keep practicing!', 'Good code is readable code. Always write for humans, not just machines.']
            return jsonify({'response': random.choice(responses)})
        # Data science.
        if re.search(r'\b(data science|data analysis|statistics|analytics)\b', message):
            responses = ['Data science combines statistics, programming, and domain knowledge to extract insights from data.', 'The data science workflow: collect, clean, explore, model, and communicate findings!', 'Data is the new oil, but only if you can refine it into actionable insights.', 'Visualization is key in data science - a good chart tells a thousand words!']
            return jsonify({'response': random.choice(responses)})
        # Projects or demos.
        if re.search(r'\b(project|demo|portfolio|website|build)\b', message):
            responses = ['This website showcases several interactive ML demos. Have you tried them all?', 'Building projects is the best way to learn! What are you interested in creating?', 'Check out the demos on this site - from neural networks to pathfinding algorithms!', 'Portfolio projects demonstrate your skills to employers. What tech stack are you using?']
            return jsonify({'response': random.choice(responses)})
        # How are you.
        if re.search(r'\b(how are you|how r u|whats up|wassup)\b', message):
            responses = ["I'm doing well, thanks for asking!", "I'm great! Ready to chat about AI.", "Doing fantastic! How about you?", "I'm excellent! Always happy to talk tech.", "Pretty good! What can I help you with today?"]
            return jsonify({'response': random.choice(responses)})
        # Thank you.
        if re.search(r'\b(thank|thanks|thx|appreciate)\b', message):
            responses = ["You're welcome!", "Happy to help!", "Anytime!", "Glad I could assist!", "My pleasure!", "No problem at all!"]
            return jsonify({'response': random.choice(responses)})
        # Weather or time.
        if re.search(r'\b(weather|temperature|time|date|day)\b', message):
            responses = ["I'm a chatbot focused on tech topics, but I'd love to chat about AI instead!", "I don't have access to real-time data, but I can discuss machine learning algorithms!", "Time flies when you're learning ML! Want to know more about neural networks?"]
            return jsonify({'response': random.choice(responses)})
        # Jokes.
        if re.search(r'\b(joke|funny|laugh|humor)\b', message):
            responses = ["Why do programmers prefer dark mode? Because light attracts bugs! 😄", "Why did the neural network go to therapy? It had too many layers of issues!", "What's a machine learning engineer's favorite exercise? Training data! 💪", "I'd tell you a UDP joke, but you might not get it... 😅"]
            return jsonify({'response': random.choice(responses)})
        # Affirmative responses.
        if re.search(r'\b(yes|yeah|yep|sure|ok|okay|definitely)\b', message):
            responses = ["Great! What would you like to know?", "Awesome! How can I help?", "Perfect! What's on your mind?", "Cool! Let's chat.", "Nice! What topic interests you?"]
            return jsonify({'response': random.choice(responses)})
        # Negative responses.
        if re.search(r'\b(no|nope|nah|not really)\b', message):
            responses = ["No worries! Let me know if you change your mind.", "That's okay! Feel free to ask anything else.", "Understood! What else can I help with?", "Fair enough! Want to talk about something else?"]
            return jsonify({'response': random.choice(responses)})
        # Learning.
        if re.search(r'\b(learn|study|tutorial|course|beginner)\b', message):
            responses = ["Learning AI is a journey! Start with Python basics, then move to libraries like scikit-learn.", "Great resources for learning: Coursera, fast.ai, and hands-on Kaggle competitions!", "The best way to learn is by doing. Try building small projects first!", "Don't get overwhelmed - focus on fundamentals before diving into advanced topics."]
            return jsonify({'response': random.choice(responses)})
        # Default fallback.
        fallbacks = ["That's interesting! Tell me more.", "I'm not sure I understand. Can you rephrase that?", "Hmm, I don't have a good answer for that. Try asking about AI or machine learning!", "Interesting question! I'm still learning. Ask me about neural networks or Python.", "I'd love to know more about that! Can you elaborate?", "That's a bit outside my expertise, but I'm always learning! Ask me about tech topics.", "Curious! Want to discuss AI, ML, or programming instead?", "I might not know that one, but I'm great with machine learning questions!"]
        return jsonify({'response': random.choice(fallbacks)})
    except Exception as e:
        logger.error(f"Chatbot error: {e}")
        return jsonify({'error': 'Chat failed.'}), 500

@lru_cache(maxsize=1)
def _get_password_strength_model():
    """Build the small demonstration classifier once per process."""
    from sklearn.ensemble import RandomForestClassifier

    training_features = np.array([
        [8, 1, 1, 1, 1, 6],
        [6, 1, 0, 1, 0, 5],
        [12, 1, 1, 1, 1, 10],
        [5, 1, 0, 0, 0, 4],
        [15, 1, 1, 1, 1, 14],
    ])
    training_labels = np.array([1, 0, 2, 0, 2])
    model = RandomForestClassifier(
        n_estimators=10,
        random_state=42,
        max_depth=3,
    )
    return model.fit(training_features, training_labels)


@app.route('/api/password-strength', methods=['POST'])
def predict_password_strength():
    """Predict password strength using ML features and classify as weak/medium/strong."""
    try:
        import string

        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        action = data.get('action', 'predict')
        if action == 'generate':
            # Generate a random password.
            raw_length = data.get('length', 12)
            if isinstance(raw_length, bool):
                return jsonify({'error': 'Length must be 4-64.'}), 400
            try:
                length = int(raw_length)
            except (TypeError, ValueError):
                return jsonify({'error': 'Length must be 4-64.'}), 400
            if length < 4 or length > 64:
                return jsonify({'error': 'Length must be 4-64.'}), 400
            special_chars = '!#$%&'
            chars = string.ascii_letters + string.digits + special_chars
            password = ''.join(random.choice(chars) for _ in range(length))
            return jsonify({'password': password})
        # Extract password for prediction.
        password = data.get('password', '')
        if not isinstance(password, str):
            return jsonify({'error': 'Password must be text.'}), 400
        if not password:
            return jsonify({'error': 'No password provided.'}), 400
        # Feature extraction.
        length = len(password)
        has_lower = any(c.islower() for c in password)
        has_upper = any(c.isupper() for c in password)
        has_digit = any(c.isdigit() for c in password)
        has_special = any(c in string.punctuation for c in password)
        unique_chars = len(set(password))
        # Simple scoring-based classification.
        score = 0
        if length >= 8:
            score += 1
        if length >= 12:
            score += 1
        if has_lower:
            score += 1
        if has_upper:
            score += 1
        if has_digit:
            score += 1
        if has_special:
            score += 1
        if unique_chars >= length * 0.75:
            score += 1
        model = _get_password_strength_model()
        features = np.array([[length, int(has_lower), int(has_upper), int(has_digit), int(has_special), unique_chars]])
        pred = int(model.predict(features)[0])
        proba = model.predict_proba(features)[0]
        strength_map = {0: 'weak', 1: 'medium', 2: 'strong'}
        return jsonify({'strength': strength_map[pred], 'score': score, 'probability': proba.tolist(), 'features': {'length': length, 'has_lower': has_lower, 'has_upper': has_upper, 'has_digit': has_digit, 'has_special': has_special, 'unique_chars': unique_chars}})
    except Exception as e:
        logger.error(f"Password strength error: {e}")
        return jsonify({'error': 'Prediction failed.'}), 500

@app.route('/api/decision-tree', methods=['POST'])
def train_decision_tree():
    """Train a decision tree on provided data points.

    Expected JSON input:
        {"points": [{"x": 0.5, "y": 0.3, "class": 0}, ...]}.

    Returns:
        JSON response with decision boundary grid.
    """
    try:
        from sklearn.tree import DecisionTreeClassifier
        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        points = data.get('points', [])
        if len(points) < 2:
            return jsonify({'error': 'Need at least 2 points'}), 400
        # Extract features and labels.
        X = [[p['x'], p['y']] for p in points]
        y = [p['class'] for p in points]
        # Train decision tree.
        clf = DecisionTreeClassifier(max_depth=5, random_state=42)
        clf.fit(X, y)
        # Generate prediction grid.
        grid_size = 30
        x_min, x_max = 0, 1
        y_min, y_max = 0, 1
        xx = np.linspace(x_min, x_max, grid_size)
        yy = np.linspace(y_min, y_max, grid_size)
        grid = []
        for yi in yy:
            row = []
            for xi in xx:
                pred = int(clf.predict([[xi, yi]])[0])
                row.append(pred)
            grid.append(row)
        return jsonify({'grid': grid, 'grid_size': grid_size})
    except Exception as e:
        logger.error(f"Decision tree error: {e}")
        return jsonify({'error': 'Training failed'}), 500

@app.route('/api/predict', methods=['POST'])
@app.route('/api/wafer/predict', methods=['POST'])
@app.route('/api/wafer-predict', methods=['POST'])
def wafer_predict():
    """AI Inference & Semiconductor Equipment Diagnosis Endpoint.

    In a production fab, this route receives a 2D wafer array from metrology tools,
    passes it through a deep learning model (e.g., PyTorch CNN), and returns the
    classified defect pattern, confidence score, and root-cause machine maintenance action.

    Expected JSON input (optional fields):
        {
            "wafer_map": [[0, 1, ...], ...],
            "defect_type": "Center" | "Edge-Ring" | "Scratch" | "Random" | "Edge-Loc" | "Donut" | "None",
            "simulate_delay": true
        }

    Returns:
        JSON response with predicted defect classification, confidence, faulty machine,
        maintenance action, yield impact, and probability breakdown.
    """
    try:
        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        simulate_delay = data.get('simulate_delay', True)
        if simulate_delay:
            time.sleep(0.35)

        wafer_map = data.get('wafer_map')
        preset_type = data.get('defect_type')

        classified_type = None
        stats = {
            'total_dies': 0,
            'defective_dies': 0,
            'passing_dies': 0,
            'yield_rate': 100.0,
            'defect_density': 0.0
        }

        if wafer_map and isinstance(wafer_map, list) and len(wafer_map) > 0:
            rows = len(wafer_map)
            cols = len(wafer_map[0]) if rows > 0 else 0
            cx, cy = (cols - 1) / 2.0, (rows - 1) / 2.0
            max_r = min(cx, cy)

            defect_coords = []
            valid_dies = 0

            for r in range(rows):
                for c in range(cols):
                    val = wafer_map[r][c]
                    if val is not None and val != -1:
                        valid_dies += 1
                        if val == 1:
                            nx = (c - cx) / max_r if max_r > 0 else 0.0
                            ny = (r - cy) / max_r if max_r > 0 else 0.0
                            dist = float(np.sqrt(nx**2 + ny**2))
                            angle = float(np.arctan2(ny, nx))
                            defect_coords.append((nx, ny, dist, angle))

            total_defects = len(defect_coords)
            stats['total_dies'] = valid_dies
            stats['defective_dies'] = total_defects
            stats['passing_dies'] = max(0, valid_dies - total_defects)
            stats['yield_rate'] = round((stats['passing_dies'] / valid_dies * 100.0), 2) if valid_dies > 0 else 100.0
            stats['defect_density'] = round((total_defects / valid_dies * 100.0), 2) if valid_dies > 0 else 0.0

            if total_defects == 0 or stats['yield_rate'] >= 99.8:
                classified_type = 'None'
            elif preset_type and any(p['type'] == preset_type for p in DEFECT_PROFILES):
                classified_type = preset_type
            else:
                dists = [d[2] for d in defect_coords]
                angles = [d[3] for d in defect_coords]

                center_count = sum(1 for d in dists if d <= 0.38)
                donut_count = sum(1 for d in dists if 0.38 < d <= 0.72)
                edge_count = sum(1 for d in dists if d > 0.72)

                center_ratio = center_count / total_defects
                donut_ratio = donut_count / total_defects
                edge_ratio = edge_count / total_defects

                is_scratch = False
                if total_defects >= 4:
                    pts_x = np.array([d[0] for d in defect_coords])
                    pts_y = np.array([d[1] for d in defect_coords])
                    cov = np.cov(pts_x, pts_y) if len(pts_x) > 1 else np.zeros((2, 2))
                    eigvals = np.linalg.eigvals(cov) if cov.shape == (2, 2) else [0, 0]
                    eig_ratio = (max(eigvals) / (min(eigvals) + 1e-5)) if min(eigvals) > 0 else 1.0
                    if eig_ratio > 4.2:
                        is_scratch = True

                is_edge_loc = False
                if edge_ratio > 0.40 and len(angles) >= 4:
                    ang_std = float(np.std(angles))
                    if ang_std < 0.85:
                        is_edge_loc = True

                if is_scratch:
                    classified_type = 'Scratch'
                elif is_edge_loc:
                    classified_type = 'Edge-Loc'
                elif edge_ratio > 0.52:
                    classified_type = 'Edge-Ring'
                elif center_ratio > 0.48:
                    classified_type = 'Center'
                elif donut_ratio > 0.48:
                    classified_type = 'Donut'
                else:
                    classified_type = 'Random'

        if not classified_type:
            if preset_type and any(p['type'] == preset_type for p in DEFECT_PROFILES):
                classified_type = preset_type
            else:
                classified_type = random.choice(['Center', 'Edge-Ring', 'Scratch', 'Random', 'Edge-Loc', 'Donut'])

        profile = next((p for p in DEFECT_PROFILES if p['type'] == classified_type), DEFECT_PROFILES[0])

        if classified_type == 'None':
            base_confidence = round(random.uniform(98.5, 99.9), 1)
        else:
            base_confidence = round(random.uniform(92.0, 99.4), 1)

        remaining_prob = max(0.0, 100.0 - base_confidence)
        other_types = [p['type'] for p in DEFECT_PROFILES if p['type'] != classified_type]
        weights = np.random.dirichlet(np.ones(len(other_types)))

        probabilities = {classified_type: base_confidence}
        for otype, w in zip(other_types, weights, strict=True):
            probabilities[otype] = round(float(w * remaining_prob), 1)

        return jsonify({
            'defect_type': profile['type'],
            'defect_name': profile['name'],
            'confidence': base_confidence,
            'machine': profile['machine'],
            'tool_id': profile['tool_id'],
            'action': profile['action'],
            'yield_impact': profile['yield_impact'],
            'severity': profile['severity'],
            'mechanism': profile['mechanism'],
            'probabilities': probabilities,
            'stats': stats,
            'status': 'success'
        })
    except Exception as e:
        logger.error(f"Wafer defect prediction error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': 'Wafer anomaly prediction failed.'}), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Predict digit from canvas drawing using the trained model.

    Expected JSON input:
        {"image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA..."}.

    Returns:
        JSON response with prediction results:
        {"prediction": 7, "confidence": "98.2%", "probabilities": [...]}.
    """
    try:
        # Verify model is loaded.
        if digit_model is None:
            logger.error("No trained model available")
            return jsonify({'error': 'Model not loaded'}), 500
        # Extract image data from request.
        data = _json_object_body()
        if data is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        image_data = data.get('image')
        if not image_data:
            return jsonify({'error': 'No image data provided'}), 400
        # Preprocess the image.
        processed_image = enhanced_preprocess(image_data)
        if processed_image is None:
            return jsonify({'error': 'Failed to process image'}), 400
        # Apply data scaling if scaler is available.
        if scaler is not None:
            processed_image = scaler.transform(processed_image)
        # Make prediction.
        predicted_digit = int(digit_model.predict(processed_image)[0])
        probabilities = digit_model.predict_proba(processed_image)[0]
        confidence = float(np.max(probabilities))
        logger.info(f"Prediction: {predicted_digit} (confidence: {confidence:.3f})")
        # Return prediction results.
        return jsonify({
            'prediction': predicted_digit,
            'confidence': f"{confidence * 100:.1f}%",
            'probabilities': probabilities.tolist()
        })
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': 'Prediction failed'}), 500

@app.route('/api/fab-yield', methods=['POST'])
def predict_fab_yield():
    """Predict semiconductor wafer yield from fab process telemetry."""
    global fab_yield_model, fab_feature_importance, fab_prediction_sigma
    try:
        if fab_yield_model is None:
            return jsonify({'error': 'Fab yield model is unavailable.'}), 500
        payload = _json_object_body()
        if payload is None:
            return jsonify({'error': 'JSON body must be an object.'}), 400
        feature_labels = {name: cfg['label'] for name, cfg in FAB_FEATURE_CONFIG.items()}
        features = {}
        for name, cfg in FAB_FEATURE_CONFIG.items():
            min_value = cfg['min']
            max_value = cfg['max']
            raw_value = payload.get(name, cfg['default'])
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                return jsonify({'error': f'Invalid value for {name}.'}), 400
            if value < min_value or value > max_value:
                return jsonify({
                    'error': f'{name} must be between {min_value} and {max_value}.'
                }), 400
            features[name] = value
        X = np.array([[
            features['etch_uniformity'],
            features['overlay_error'],
            features['particle_count'],
            features['chamber_pressure'],
            features['temperature_delta'],
            features['tool_age_days'],
            features['vibration_index']
        ]], dtype=float)
        prediction = float(fab_yield_model.predict(X)[0])
        prediction = min(max(prediction, 55.0), 99.95)
        stress_score = (
            (100.0 - features['etch_uniformity']) / 20.0
            + features['overlay_error'] / 8.0
            + features['particle_count'] / 120.0
            + abs(features['chamber_pressure'] - 55.0) / 20.0
            + abs(features['temperature_delta']) / 4.0
            + features['tool_age_days'] / 1500.0
            + features['vibration_index'] / 2.5
        )
        uncertainty_scale = min(max(stress_score / 3.2, 0.8), 1.8)
        uncertainty = float(fab_prediction_sigma * uncertainty_scale)
        if prediction >= 95.0:
            risk = 'Low'
        elif prediction >= 89.0:
            risk = 'Moderate'
        else:
            risk = 'High'
        recommendations = []
        if features['particle_count'] > 70:
            recommendations.append('Increase chamber clean frequency and review pre-exposure filtration performance.')
        if features['overlay_error'] > 4.0:
            recommendations.append('Run scanner alignment calibration and verify stage servo drift compensation.')
        if abs(features['temperature_delta']) > 2.0:
            recommendations.append('Stabilize thermal zones and check closed-loop heater control tuning.')
        if features['vibration_index'] > 1.4:
            recommendations.append('Inspect vacuum pumps and tool isolation mounts for vibration-induced overlay drift.')
        if features['tool_age_days'] > 1000:
            recommendations.append('Prioritize preventative maintenance window for aging subassemblies and seals.')
        if features['etch_uniformity'] < 90:
            recommendations.append('Audit gas flow balancing and endpoint detection for etch non-uniformity.')
        if not recommendations:
            recommendations.append('Process appears healthy; continue SPC monitoring and keep current PM cadence.')
        driver_deviation = {
            'etch_uniformity': (100.0 - features['etch_uniformity']) / 20.0,
            'overlay_error': (features['overlay_error'] - 0.5) / 7.5,
            'particle_count': features['particle_count'] / 120.0,
            'chamber_pressure': abs(features['chamber_pressure'] - 55.0) / 20.0,
            'temperature_delta': abs(features['temperature_delta']) / 4.0,
            'tool_age_days': (features['tool_age_days'] - 30.0) / 1470.0,
            'vibration_index': (features['vibration_index'] - 0.1) / 2.4
        }
        driver_scores = {
            name: max(deviation, 0.0) * (fab_feature_importance.get(name, 0.0) + 0.05)
            for name, deviation in driver_deviation.items()
        }
        total_score = sum(driver_scores.values())
        ranked_drivers = sorted(
            driver_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )[:3]
        top_drivers = [
            {
                'name': feature_labels.get(name, name),
                'importance_pct': round((score / total_score) * 100, 1) if total_score > 0 else 0.0
            }
            for name, score in ranked_drivers
        ]
        return jsonify({
            'predicted_yield': round(prediction, 2),
            'risk_level': risk,
            'confidence_window': {
                'low': round(max(55.0, prediction - uncertainty), 2),
                'high': round(min(99.95, prediction + uncertainty), 2)
            },
            'top_drivers': top_drivers,
            'recommendations': recommendations,
            'inputs': features
        })
    except Exception as e:
        logger.error(f"Fab yield prediction error: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': 'Fab yield prediction failed.'}), 500

@app.errorhandler(404)
def page_not_found(error):
    """Handle 404 Not Found errors.

    Args:
        error: The 404 error object.

    Returns:
        tuple: Rendered 404 template and HTTP status code.
    """
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_server_error(error):
    """Handle 500 Internal Server errors.

    Args:
        error: The 500 error object.

    Returns:
        tuple: Error template and HTTP status code.
    """
    return render_template('404.html'), 500

@app.context_processor
def inject_global_vars():
    """Inject global variables into all templates.

    Returns:
        dict: Dictionary of global template variables.
    """
    return {
        'current_year': 2025,
        'site_name': 'Ryan Thompson'
    }

def create_app():
    """Application factory.

    Returns:
        Flask: The Flask app instance.
    """
    return app

def initialize_models():
    """Initialize machine learning models used by the website."""
    global digit_model, scaler, fab_yield_model, fab_feature_importance, fab_prediction_sigma
    try:
        # Initialize handwriting recognition model.
        logger.info("Initializing handwriting recognition model...")
        digit_model, scaler = load_sklearn_model()
        if digit_model is not None:
            logger.info("Handwriting model loaded successfully")
        else:
            logger.warning("Handwriting model not available")
        # Preserve the established fab training data after removing the housing demo.
        rng = np.random.default_rng(42)
        rng.uniform(600, 3500, 400)
        rng.integers(1, 6, 400)
        rng.integers(1, 4, 400)
        rng.choice([0, 0.5], 400)
        rng.integers(1960, 2025, 400)
        rng.normal(0, 30000, 400)

        # Initialize fab yield intelligence model from synthetic process telemetry.
        logger.info("Initializing fab yield intelligence model...")
        n_fab_samples = 1200
        etch_uniformity = rng.uniform(FAB_FEATURE_CONFIG['etch_uniformity']['min'], FAB_FEATURE_CONFIG['etch_uniformity']['max'], n_fab_samples)
        overlay_error = rng.uniform(FAB_FEATURE_CONFIG['overlay_error']['min'], FAB_FEATURE_CONFIG['overlay_error']['max'], n_fab_samples)
        particle_count = rng.uniform(FAB_FEATURE_CONFIG['particle_count']['min'], FAB_FEATURE_CONFIG['particle_count']['max'], n_fab_samples)
        chamber_pressure = rng.uniform(FAB_FEATURE_CONFIG['chamber_pressure']['min'], FAB_FEATURE_CONFIG['chamber_pressure']['max'], n_fab_samples)
        temperature_delta = rng.uniform(FAB_FEATURE_CONFIG['temperature_delta']['min'], FAB_FEATURE_CONFIG['temperature_delta']['max'], n_fab_samples)
        tool_age_days = rng.uniform(FAB_FEATURE_CONFIG['tool_age_days']['min'], FAB_FEATURE_CONFIG['tool_age_days']['max'], n_fab_samples)
        vibration_index = rng.uniform(FAB_FEATURE_CONFIG['vibration_index']['min'], FAB_FEATURE_CONFIG['vibration_index']['max'], n_fab_samples)
        yield_rate = (
            98.5
            - 0.42 * overlay_error
            - 0.05 * particle_count
            - 0.03 * np.abs(chamber_pressure - 55)
            - 0.65 * np.abs(temperature_delta)
            - 0.002 * tool_age_days
            - 2.0 * vibration_index
            - 0.08 * np.power(100 - etch_uniformity, 1.2)
            + rng.normal(0, 0.75, n_fab_samples)
        )
        yield_rate = np.clip(yield_rate, 55.0, 99.95)
        X_fab = np.column_stack([
            etch_uniformity,
            overlay_error,
            particle_count,
            chamber_pressure,
            temperature_delta,
            tool_age_days,
            vibration_index
        ])
        fab_yield_model = RandomForestRegressor(
            n_estimators=220,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42
        )
        fab_yield_model.fit(X_fab, yield_rate)
        feature_order = list(FAB_FEATURE_CONFIG.keys())
        fab_feature_importance = {
            name: float(score)
            for name, score in zip(
                feature_order,
                fab_yield_model.feature_importances_,
                strict=True,
            )
        }
        train_pred = fab_yield_model.predict(X_fab)
        fab_prediction_sigma = float(np.std(yield_rate - train_pred))
        logger.info("Fab yield intelligence model initialized successfully")
    except Exception as e:
        logger.error(f"Model initialization failed: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")

# Initialize models when module is loaded.
initialize_models()

if __name__ == '__main__':
    # Run the application in development mode.
    # Note: Use a production WSGI server like Gunicorn for production deployment.
    app.run(
        debug=Config.DEBUG,
        host=Config.HOST,
        port=Config.PORT,
        threaded=True  # Enable threading for better performance.
    )
