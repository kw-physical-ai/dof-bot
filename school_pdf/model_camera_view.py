"""Show the paper policy's input pixels alongside the two live camera views."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit

from camera_stream import CameraStream
from school_pdf.policy import preprocess_image


PAGE = b'''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DOFBOT camera view</title>
<style>
body{font:16px system-ui,sans-serif;background:#101820;color:#edf0f4;margin:2rem}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(245px,1fr));gap:1.5rem}
img{width:100%;background:#050708;object-fit:contain;aspect-ratio:4/3}
#model{aspect-ratio:1;image-rendering:pixelated;max-width:384px}h2{font-size:1rem}
</style>
<h1>DOFBOT camera view</h1><main>
<section><h2>Model input / CSI 96 x 96</h2><img id="model" alt="Model input"></section>
<section><h2>External CSI / original view</h2><img id="csi" alt="External camera"></section>
<section><h2>Wrist USB / reference only</h2><img id="wrist" alt="Wrist camera"></section>
</main><p id="status" role="status"></p>
<script>
async function update(){
  const stamp=Date.now();
  const items=[['model','/model.png'],['csi','/csi.jpg'],['wrist','/wrist.jpg']];
  const results=await Promise.allSettled(items.map(async ([id,path])=>{
    const response=await fetch(path+'?t='+stamp);
    if(!response.ok) throw Error(id+' unavailable');
    const el=document.getElementById(id), old=el.src;
    el.src=URL.createObjectURL(await response.blob());
    if(old.startsWith('blob:')) URL.revokeObjectURL(old);
  }));
  const missing=results.filter(x=>x.status==='rejected').map(x=>x.reason.message);
  document.getElementById('status').textContent=missing.join(' / ');
  setTimeout(update,350);
} update();
</script></html>'''


def main():
    usb = list(Path('/dev/v4l/by-id').glob('*video-index0'))
    if len(usb) != 1:
        raise RuntimeError('Expected one wrist USB camera')
    frames = {}
    lock = Lock()
    stream = CameraStream(0, bind='127.0.0.1', device=[str(usb[0]), 'csi0'], fps=10, _serve=False)

    def update(index, frame):
        ok, jpeg = stream.cv2.imencode('.jpg', frame)
        if ok:
            with lock:
                frames[index] = jpeg.tobytes()

    for index, source in enumerate(stream.sources):
        source.set_frame_sink(lambda _id, _time, frame, index=index: update(index, frame))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/':
                return self.reply(PAGE, 'text/html; charset=utf-8')
            cameras = {'/model.png': 1, '/csi.jpg': 1, '/wrist.jpg': 0}
            if path not in cameras:
                return self.send_error(404)
            with lock:
                frame = frames.get(cameras[path])
            if frame is None or stream.error:
                return self.send_error(503)
            if path != '/model.png':
                return self.reply(frame, 'image/jpeg')
            with TemporaryDirectory() as directory:
                jpeg = Path(directory) / 'csi.jpg'
                jpeg.write_bytes(frame)
                rgb = preprocess_image(jpeg, 96).mul(255).round().byte().permute(1, 2, 0).numpy()
            ok, png = stream.cv2.imencode('.png', rgb[:, :, ::-1])
            if not ok:
                return self.send_error(503)
            self.reply(png.tobytes(), 'image/png')

        def reply(self, data, kind):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    try:
        with ThreadingHTTPServer(('127.0.0.1', 8081), Handler) as server:
            print('CAMERA_VIEW_READY', flush=True)
            server.serve_forever()
    finally:
        stream.close()


if __name__ == '__main__':
    main()
