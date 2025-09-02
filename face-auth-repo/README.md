# Face Authentication Prototype (Flask)

**What this repo contains**
- `server.py` — Flask server with `/enroll` and `/authenticate` endpoints
- `static/index.html` — simple in-browser webcam demo to enroll/authenticate
- `requirements.txt` — Python dependencies

**Quick start (Linux / WSL / macOS)**
1. Create and activate a virtualenv:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
2. Install dependencies (face_recognition requires `dlib`; follow platform-specific install if it fails):
   ```bash
   pip install -r requirements.txt
   ```
   *On Ubuntu you may need:* `sudo apt-get install build-essential cmake libgtk-3-dev libboost-all-dev` and `pip install dlib` first.
3. Run the server:
   ```bash
   python server.py
   ```
4. Open http://localhost:5000 in your browser, allow camera, and try enrolling & authenticating.

**Notes & next steps**
- This is a prototype. It stores embeddings in memory (not persisted). For production, store encrypted embeddings in a DB and use a vector index (Faiss/Milvus).
- Add liveness/anti-spoofing checks before trusting authentication.
- Tune `SIMILARITY_THRESHOLD` via environment variable; default is `0.5`.

**License**: MIT