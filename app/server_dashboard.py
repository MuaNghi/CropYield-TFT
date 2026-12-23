from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import server_v2
original=server_v2.Handler.do_GET
ROOT=Path(__file__).resolve().parent
routes={"/v2":("templates/index_v2.html","text/html"),"/static/style_v2.css":("static/style_v2.css","text/css"),"/static/app_v2.js":("static/app_v2.js","application/javascript")}
def get(self):
    from urllib.parse import urlsplit
    route=routes.get(urlsplit(self.path).path)
    if route is None: return original(self)
    body=(ROOT/route[0]).read_bytes()
    self.send_response(200); self.send_header("Content-Type",route[1]+"; charset=utf-8"); self.send_header("Content-Length",str(len(body))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(body)
server_v2.Handler.do_GET=get
if __name__=="__main__": server_v2.main()
