import os
import time
import math
import urllib.request
from collections import deque
from io import BytesIO

import numpy as np
from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import onnxruntime as ort

from inference import predict_endpoint

# --- Configuration ---
RATE = 16000
CHUNK = 512
VAD_THRESHOLD = 0.5
PRE_SPEECH_MS = 200
STOP_MS = 1000
MAX_DURATION_SECONDS = 8

# Silero ONNX model
ONNX_MODEL_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)
ONNX_MODEL_PATH = "/data/workspace/model/turn/silero_vad.onnx"

MODEL_RESET_STATES_TIME = 5.0


class SileroVAD:
    """Minimal Silero VAD ONNX wrapper for 16 kHz, mono, chunk=512."""

    def __init__(self, model_path: str):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"], sess_options=opts
        )
        self.context_size = 64
        self._state = None
        self._context = None
        self._last_reset_time = time.time()
        self._init_states()

    def _init_states(self):
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.context_size), dtype=np.float32)

    def maybe_reset(self):
        if (time.time() - self._last_reset_time) >= MODEL_RESET_STATES_TIME:
            self._init_states()
            self._last_reset_time = time.time()

    def prob(self, chunk_f32: np.ndarray) -> float:
        """Compute speech probability for one chunk of length 512."""
        x = np.reshape(chunk_f32, (1, -1))
        if x.shape[1] != CHUNK:
            raise ValueError(f"Expected {CHUNK} samples, got {x.shape[1]}")
        x = np.concatenate((self._context, x), axis=1)

        ort_inputs = {
            "input": x.astype(np.float32),
            "state": self._state,
            "sr": np.array(16000, dtype=np.int64)
        }
        out, self._state = self.session.run(None, ort_inputs)

        self._context = x[:, -self.context_size:]
        self.maybe_reset()

        return float(out[0][0])


def ensure_model(path: str = ONNX_MODEL_PATH, url: str = ONNX_MODEL_URL) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("Downloading Silero VAD ONNX model...")
        urllib.request.urlretrieve(url, path)
        print("ONNX model downloaded.")
    return path


# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global VAD instance and session storage
vad_model = None
sessions = {}


class AudioSession:
    """Manages audio processing state for one client session."""

    def __init__(self):
        chunk_ms = (CHUNK / RATE) * 1000.0
        self.pre_chunks = math.ceil(PRE_SPEECH_MS / chunk_ms)
        self.stop_chunks = math.ceil(STOP_MS / chunk_ms)
        self.max_chunks = math.ceil(MAX_DURATION_SECONDS / (CHUNK / RATE))

        self.pre_buffer = deque(maxlen=self.pre_chunks)
        self.segment = []
        self.speech_active = False
        self.trailing_silence = 0
        self.since_trigger_chunks = 0
        self.audio_buffer = b''  # Buffer for incomplete chunks

    def reset(self):
        """Reset session state after processing a segment."""
        self.segment.clear()
        self.speech_active = False
        self.trailing_silence = 0
        self.since_trigger_chunks = 0
        self.pre_buffer.clear()


@app.route('/')
def index():
    """Serve the main HTML page."""
    return render_template('index.html')


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "model_loaded": vad_model is not None})


@socketio.on('connect')
def handle_connect():
    """Handle new client connection."""
    print(f"Client connected: {id}")
    sessions[id] = AudioSession()
    emit('status', {'message': 'Connected to server', 'status': 'ready'})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection."""
    if id in sessions:
        del sessions[id]
    print(f"Client disconnected: {id}")


@socketio.on('audio_data')
def handle_audio_data(data):
    """Handle incoming audio data from client."""
    global vad_model

    if id not in sessions:
        sessions[id] = AudioSession()

    session = sessions[id]

    try:
        # data['audio'] is base64 encoded audio blob from browser
        # We expect the client to send PCM Float32 data at 16kHz mono
        audio_bytes = data['audio']

        # Append to buffer
        session.audio_buffer += audio_bytes

        # Process complete chunks
        bytes_per_sample = 4  # float32
        chunk_bytes = CHUNK * bytes_per_sample

        while len(session.audio_buffer) >= chunk_bytes:
            # Extract one chunk
            chunk_data = session.audio_buffer[:chunk_bytes]
            session.audio_buffer = session.audio_buffer[chunk_bytes:]

            # Convert to float32 numpy array
            f32 = np.frombuffer(chunk_data, dtype=np.float32)

            if len(f32) != CHUNK:
                continue

            # Run VAD
            is_speech = vad_model.prob(f32) > VAD_THRESHOLD

            # Emit VAD result for visualization
            emit('vad_result', {'is_speech': bool(is_speech), 'timestamp': time.time()})

            if not session.speech_active:
                # Warmup pre-speech buffer until trigger
                session.pre_buffer.append(f32)
                if is_speech:
                    # Trigger: start a new segment with pre-speech
                    session.segment = list(session.pre_buffer)
                    session.segment.append(f32)
                    session.speech_active = True
                    session.trailing_silence = 0
                    session.since_trigger_chunks = 1
                    emit('status', {'message': 'Speech detected, recording...', 'status': 'recording'})
            else:
                # Already in a segment
                session.segment.append(f32)
                session.since_trigger_chunks += 1
                if is_speech:
                    session.trailing_silence = 0
                else:
                    session.trailing_silence += 1

                # End conditions
                if session.trailing_silence >= session.stop_chunks or \
                   session.since_trigger_chunks >= session.max_chunks:
                    # Process segment
                    segment_audio = np.concatenate(session.segment, dtype=np.float32)
                    result = process_segment(segment_audio)

                    # Send result to client
                    emit('prediction_result', result)

                    # Reset for next segment
                    session.reset()
                    emit('status', {'message': 'Listening...', 'status': 'ready'})

    except Exception as e:
        print(f"Error processing audio: {e}")
        emit('error', {'message': str(e)})


def process_segment(segment_audio_f32: np.ndarray) -> dict:
    """Process a complete audio segment and return prediction."""
    if segment_audio_f32.size == 0:
        return {'error': 'Empty audio segment'}

    dur_sec = segment_audio_f32.size / RATE
    print(f"Processing segment ({dur_sec:.2f}s)...")

    t0 = time.perf_counter()
    result = predict_endpoint(segment_audio_f32)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    pred = result.get("prediction", 0)
    prob = result.get("probability", float("nan"))

    print(f"Prediction: {'Complete' if pred == 1 else 'Incomplete'}, Prob: {prob:.4f}")

    return {
        'prediction': 'Complete' if pred == 1 else 'Incomplete',
        'probability': prob,
        'duration': dur_sec,
        'inference_time_ms': dt_ms
    }


def main():
    global vad_model

    # Initialize VAD model
    print("Loading Silero VAD model...")
    model_path = ensure_model()
    vad_model = SileroVAD(model_path)
    print("VAD model loaded successfully!")

    # Start server
    port = int(os.environ.get('PORT', 5000))
    print(f"\n{'='*60}")
    print(f"WebUI Server Starting...")
    print(f"Access the application at: http://localhost:{port}")
    print(f"Make sure to forward port {port} in VSCode!")
    print(f"{'='*60}\n")

    socketio.run(app, host='0.0.0.0', port=port, debug=True, allow_unsafe_werkzeug=True)


if __name__ == '__main__':
    main()
