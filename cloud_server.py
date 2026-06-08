"""
MASTERMIND Cloud Backend
Deploy this to Railway, Render, Fly.io, or any Python host.
Set ANTHROPIC_API_KEY as an environment variable — users never see it.

Deploy steps (Railway):
  1. Push this file + mastering_engine.py to a GitHub repo
  2. Connect repo to Railway
  3. Set env var: ANTHROPIC_API_KEY=sk-ant-...
  4. Railway auto-deploys, gives you a URL like https://mastermind.up.railway.app
  5. Set HOSTED_BACKEND_URL in app.py to that URL

Cost estimate: ~$0.015 per master (Claude Sonnet) + server ~$5/mo on Railway free tier
"""

import os
import json
import tempfile
import traceback
import urllib.request
from flask import Flask, request, jsonify, send_file
import io

from mastering_engine import master, full_analysis

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 300 * 1024 * 1024  # 300MB

ANTHROPIC_API_KEY = os.environ.get('ANTHROPIC_API_KEY', '')
RATE_LIMIT = {}  # Simple in-memory rate limiting — swap for Redis in production


def cors(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return response

@app.after_request
def after(r): return cors(r)

@app.route('/options', methods=['OPTIONS'])
@app.route('/master', methods=['OPTIONS'])
@app.route('/explain', methods=['OPTIONS'])
def options(): return '', 204


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'version': '1.0.0'})


@app.route('/master', methods=['POST'])
def master_route():
    try:
        if 'target' not in request.files or 'reference' not in request.files:
            return jsonify({'error': 'Upload both target and reference files'}), 400

        target_bytes    = request.files['target'].read()
        reference_bytes = request.files['reference'].read()

        if not target_bytes or not reference_bytes:
            return jsonify({'error': 'One or both files are empty'}), 400

        wav_bytes, report = master(target_bytes, reference_bytes)

        # Store temp file
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav', prefix='mm_')
        tmp.write(wav_bytes); tmp.close()
        app.config.setdefault('FILES', {})[os.path.basename(tmp.name).replace('mm_','').replace('.wav','')] = tmp.name

        return jsonify({
            'analysis':    report,
            'download_id': os.path.basename(tmp.name).replace('mm_','').replace('.wav',''),
            'file_size_kb': len(wav_bytes) // 1024,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/download/<did>')
def download_route(did):
    files = app.config.get('FILES', {})
    path  = files.get(did)
    if not path or not os.path.exists(path):
        return jsonify({'error': 'File not found'}), 404
    data = open(path, 'rb').read()
    os.unlink(path); files.pop(did, None)
    return send_file(io.BytesIO(data), mimetype='audio/wav',
                     as_attachment=True, download_name='mastered.wav')


@app.route('/explain', methods=['POST'])
def explain_route():
    try:
        body     = request.get_json()
        analysis = body.get('analysis')
        if not analysis:
            return jsonify({'error': 'analysis required'}), 400
        if not ANTHROPIC_API_KEY:
            return jsonify({'error': 'Server not configured with API key'}), 500

        result = call_claude(analysis, ANTHROPIC_API_KEY)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


def call_claude(analysis, api_key):
    t = analysis['target']
    m = analysis['mastered']
    r = analysis['reference']
    p = analysis['processing']
    tb = t['bands']; mb = m['bands']

    prompt = f"""You are a world-class mastering engineer giving detailed feedback to a music producer.

BEFORE MASTERING (their mix):
  RMS: {t['rms_db']:.1f} dB | Peak: {t['peak_db']:.1f} dB | LUFS: {t['lufs']:.1f}
  Stereo width: {t['stereo_width']*100:.1f}%
  Sub-bass {tb['sub_bass']*100:.1f}% | Bass {tb['bass']*100:.1f}% | Low-mid {tb['low_mid']*100:.1f}% | High-mid {tb['high_mid']*100:.1f}% | Presence {tb['presence']*100:.1f}% | Air {tb['air']*100:.1f}%

REFERENCE TRACK:
  RMS: {r['rms_db']:.1f} dB | Peak: {r['peak_db']:.1f} dB | LUFS: {r['lufs']:.1f}
  Stereo width: {r['stereo_width']*100:.1f}%

AFTER MASTERING:
  RMS: {m['rms_db']:.1f} dB | Peak: {m['peak_db']:.1f} dB | LUFS: {m['lufs']:.1f}
  Stereo width: {m['stereo_width']*100:.1f}%
  Sub-bass {mb['sub_bass']*100:.1f}% | Bass {mb['bass']*100:.1f}% | Low-mid {mb['low_mid']*100:.1f}% | High-mid {mb['high_mid']*100:.1f}% | Presence {mb['presence']*100:.1f}% | Air {mb['air']*100:.1f}%

PROCESSING APPLIED:
  Gain: {p['gain_applied_db']:+.1f} dB | EQ: yes | Compression: yes | Limiter: {p['limiter_ceiling']} dBTP
  Stereo adjustment: {"yes" if p['stereo_adjusted'] else "no"}

For each section write:
- WHAT was done (specific numbers)
- WHERE in the frequency/dynamic range it happened
- WHY it was needed based on the measurements
- How it affects the listening experience

Be direct, specific, and educational. Write like a mentor, not a manual.

Return ONLY this JSON (no backticks):
{{
  "summary": "2-3 sentence overall assessment",
  "mix_score": <integer 1-100 rating of the original mix quality>,
  "learning_tip": "One actionable thing they can fix in the mix before next time",
  "sections": [
    {{
      "id": "loudness",
      "icon": "🔊",
      "title": "LOUDNESS & GAIN",
      "what": "Specific description of what was done",
      "where": "Where in the signal chain / frequency range",
      "why": "Why this was needed based on the numbers",
      "how_it_sounds": "How this changes the listening experience",
      "before": "{t['rms_db']:.1f} dB RMS",
      "after": "{m['rms_db']:.1f} dB RMS",
      "delta": "{p['gain_applied_db']:+.1f} dB applied"
    }},
    {{
      "id": "eq",
      "icon": "🎛",
      "title": "FREQUENCY BALANCE",
      "what": "...", "where": "...", "why": "...", "how_it_sounds": "...",
      "before": "Original spectrum",
      "after": "Matched to reference",
      "delta": "Multiple bands adjusted"
    }},
    {{
      "id": "dynamics",
      "icon": "📊",
      "title": "DYNAMICS & COMPRESSION",
      "what": "...", "where": "...", "why": "...", "how_it_sounds": "...",
      "before": "Uncompressed",
      "after": "3-band compressed",
      "delta": "Tightened transients"
    }},
    {{
      "id": "stereo",
      "icon": "↔",
      "title": "STEREO FIELD",
      "what": "...", "where": "...", "why": "...", "how_it_sounds": "...",
      "before": "{t['stereo_width']*100:.1f}% width",
      "after": "{m['stereo_width']*100:.1f}% width",
      "delta": "{"Widened" if m['stereo_width'] > t['stereo_width'] else "Narrowed"}"
    }},
    {{
      "id": "limiter",
      "icon": "🔒",
      "title": "LIMITING & CEILING",
      "what": "...", "where": "...", "why": "...", "how_it_sounds": "...",
      "before": "{t['peak_db']:.1f} dBTP peak",
      "after": "{p['limiter_ceiling']} dBTP ceiling",
      "delta": "{t['peak_db'] - p['limiter_ceiling']:.1f} dB of limiting"
    }}
  ]
}}"""

    payload = json.dumps({
        'model': 'claude-sonnet-4-20250514',
        'max_tokens': 1800,
        'messages': [{'role': 'user', 'content': prompt}]
    }).encode()

    req = urllib.request.Request(
        'https://api.anthropic.com/v1/messages',
        data=payload,
        headers={
            'Content-Type': 'application/json',
            'x-api-key': api_key,
            'anthropic-version': '2023-06-01',
        }
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read())
    text = ''.join(b.get('text','') for b in data['content'])
    return json.loads(text.strip().lstrip('```json').lstrip('```').rstrip('```').strip())


if __name__ == '__main__':
    print("🎛  MASTERMIND Cloud Backend")
    print("   Set ANTHROPIC_API_KEY env var before deploying")
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))
