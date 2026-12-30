from pathlib import Path
import json,urllib.request,uuid
from PIL import Image
from src.helmet_detection import HelmetDetector,FINAL_CHECKPOINT
root=Path.cwd();out=Path(Path('.tmp/emergency_audit_path.txt').read_text());detector=HelmetDetector(FINAL_CHECKPOINT)
def api(mode,payload):
 b=uuid.uuid4().hex
 body=(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="frame.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()+payload+f'\r\n--{b}--\r\n'.encode())
 req=urllib.request.Request('http://127.0.0.1:8001/api/detect/'+mode,data=body,headers={'Content-Type':'multipart/form-data; boundary='+b})
 return json.load(urllib.request.urlopen(req,timeout=30))['detections']
rows=[]
for p in [*out.glob('*/frame.jpg'), *out.glob('entry_exit/sample_*.jpg')]:
 raw=[{'class_id':d.class_id,'class_name':detector.model.names[d.class_id],'confidence':d.confidence,'box':list(d.xyxy)} for d in detector.predict(Image.open(p).convert('RGB'))]
 a=api('frame',p.read_bytes());b=api('image',p.read_bytes());rows.append({'path':str(p),'direct':raw,'frame':a,'image_upload':b,'exact_match':raw==a==b})
(out/'parity.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))

