"""Isolated diagnostics only; production implementation remains unchanged."""
from time import perf_counter
from threading import local
import backend.detection as detection
from backend.main import app
import uvicorn
state=local()
def instrument(owner,name,key):
    original=getattr(owner,name)
    def wrapped(*args,**kwargs):
        start=perf_counter()
        result=original(*args,**kwargs)
        if hasattr(state,"timings"): state.timings[key]=(perf_counter()-start)*1000
        return result
    setattr(owner,name,wrapped)
instrument(detection,"decode_image","decode_ms")
instrument(detection,"annotate","annotation_ms")
instrument(detection.HelmetDetector,"predict","predict_ms")
original=detection.DetectionService.detect
def measured(self,*args,**kwargs):
    state.timings={}
    result=original(self,*args,**kwargs)
    result["audit_timings"]=dict(state.timings)
    result["audit_timings"]["encode_and_other_ms"]=max(0,result["processing_ms"]-sum(state.timings.values()))
    return result
detection.DetectionService.detect=measured
if __name__=="__main__": uvicorn.run(app,host="127.0.0.1",port=8002,log_level="warning")
