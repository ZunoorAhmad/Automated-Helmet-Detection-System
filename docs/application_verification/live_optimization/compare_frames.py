"""Compare saved camera bytes; never access evaluation datasets."""
import json,urllib.request,uuid
from pathlib import Path
from PIL import Image
from src.helmet_detection import HelmetDetector,FINAL_CHECKPOINT
p=Path(__file__).resolve().parent
detector=HelmetDetector(FINAL_CHECKPOINT)
def api(mode,payload):
 boundary=uuid.uuid4().hex
 body=(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="camera.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()+payload+f'\r\n--{boundary}--\r\n'.encode())
 req=urllib.request.Request('http://127.0.0.1:8001/api/detect/'+mode,data=body,headers={'Content-Type':'multipart/form-data; boundary='+boundary})
 with urllib.request.urlopen(req,timeout=30) as response:return json.load(response)
results=[]
for frame in sorted(p.rglob('camera_config_*.jpg')):
 payload=frame.read_bytes();a=api('frame',payload);b=api('image',payload)
 direct=[{'class_id':d.class_id,'class_name':detector.model.names[d.class_id],'confidence':d.confidence,'box':list(d.xyxy)} for d in detector.predict(Image.open(frame).convert('RGB'))]
 results.append({'image':frame.relative_to(p).as_posix(),'direct':direct,'frame':a['detections'],'image_upload':b['detections'],'exact_match':direct==a['detections']==b['detections']})
p.joinpath('endpoint_comparison.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
