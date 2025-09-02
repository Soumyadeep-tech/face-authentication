from flask import Flask, request, jsonify, send_from_directory
import face_recognition
import numpy as np
import base64
import io
from PIL import Image
import os

app = Flask(__name__, static_folder='static', static_url_path='')

# In-memory "DB": {user_id: [embedding, ...]}
user_db = {}

def decode_image(b64str):
    # Accept data URLs like "data:image/png;base64,...."
    if b64str.startswith('data:'):
        b64str = b64str.split(',', 1)[1]
    img_bytes = base64.b64decode(b64str)
    return Image.open(io.BytesIO(img_bytes)).convert('RGB')

def get_face_embedding(pil_image):
    img = np.array(pil_image)
    face_locations = face_recognition.face_locations(img)
    if len(face_locations) == 0:
        return None, "no_face_detected"
    face_encodings = face_recognition.face_encodings(img, known_face_locations=face_locations)
    if len(face_encodings) == 0:
        return None, "encoding_failed"
    return face_encodings[0], None  # 128-d vector

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/enroll', methods=['POST'])
def enroll():
    data = request.json
    user_id = data.get('user_id')
    img_b64 = data.get('image')
    if not user_id or not img_b64:
        return jsonify({"error":"missing user_id or image"}), 400
    img = decode_image(img_b64)
    emb, err = get_face_embedding(img)
    if err: return jsonify({"error":err}), 400
    emb = emb / np.linalg.norm(emb)
    user_db.setdefault(user_id, []).append(emb.tolist())
    return jsonify({"status":"enrolled", "user_id":user_id})

@app.route('/authenticate', methods=['POST'])
def authenticate():
    data = request.json
    img_b64 = data.get('image')
    if not img_b64:
        return jsonify({"error":"missing image"}), 400
    img = decode_image(img_b64)
    emb, err = get_face_embedding(img)
    if err: return jsonify({"error":err}), 400
    emb = emb / np.linalg.norm(emb)
    max_user_id = None
    best_sim = -1
    for user_id, embeddings in user_db.items():
        for stored in embeddings:
            stored = np.array(stored)
            sim = float(np.dot(emb, stored))  # cosine similarity since both normalized
            if sim > best_sim:
                best_sim = sim
                max_user_id = user_id
    THRESH = float(os.environ.get('SIMILARITY_THRESHOLD', 0.5))
    if best_sim >= THRESH:
        return jsonify({"authenticated":True, "user_id":max_user_id, "similarity":best_sim})
    else:
        return jsonify({"authenticated":False, "similarity":best_sim})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)