"""
Test 4: 3D Exercise Viewer & Local HTTP Asset Verification
Starts a local HTTP server inside the same process, probes viewer_test.html,
Three.js ES modules, and sample .glb 3D animated models, and verifies glTF binary headers.
"""
import functools
import http.server
import json
import pathlib
import socketserver
import threading
import urllib.request

BASE = pathlib.Path(r"E:\Graduation Project")
FRONTEND_DIR = BASE / "frontend_3d"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def main():
    handler = functools.partial(QuietHandler, directory=str(FRONTEND_DIR))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        paths = [
            "/viewer_test.html",
            "/node_modules/three/build/three.module.js",
            "/node_modules/three/examples/jsm/controls/OrbitControls.js",
            "/node_modules/three/examples/jsm/loaders/GLTFLoader.js",
            "/models_glb/pack/models/squat.glb",
            "/models_glb/pack/models/push_up.glb",
            "/models_glb/pack/models/bicep_curl.glb",
            "/models_glb/pack/models/romanian_deadlift.glb",
        ]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        results = {}
        try:
            for p in paths:
                url = f"http://127.0.0.1:{port}{p}"
                with opener.open(url, timeout=5) as resp:
                    data = resp.read()
                    status = resp.status
                    is_glb = p.endswith(".glb")
                    valid_magic = data[:4] == b"glTF" if is_glb else True
                    assert status == 200 and len(data) > 0 and valid_magic, f"Failed check for {p}"
                    results[p] = {
                        "status": status,
                        "bytes": len(data),
                        "glb_magic_ok": valid_magic if is_glb else None,
                    }
                    print(f"  200 OK | {len(data):8d} bytes | {p}" + (" [glTF header OK]" if is_glb else ""))
        finally:
            httpd.shutdown()

    # Also verify all 24 .glb files have valid glTF binary magic header
    glb_dir = FRONTEND_DIR / "models_glb" / "pack" / "models"
    all_glbs = sorted(glb_dir.glob("*.glb"))
    for g in all_glbs:
        assert g.read_bytes()[:4] == b"glTF", f"Corrupt GLB header: {g}"
    print(f"Verified glTF binary header on all {len(all_glbs)} .glb files!")

    out_path = BASE / "tests" / "test_4_results.json"
    out_path.write_text(json.dumps({"port_probed": port, "assets": results, "total_valid_glbs": len(all_glbs)}, indent=2), encoding="utf-8")
    print(f"\nTest 4 PASSED! Results saved to {out_path}")


if __name__ == "__main__":
    main()
