// Webcam-only, class-independent short-lived association. No model scores altered.
export function iou(a, b) {
  const intersection = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]))
  const area = r => Math.max(0, r[2]-r[0]) * Math.max(0, r[3]-r[1])
  return intersection / Math.max(1, area(a) + area(b) - intersection)
}
export class TemporalTracker {
  constructor() { this.reset() }
  reset() { this.tracks = []; this.nextId = 1; this.last = null }
  update(detections, now) {
    if (this.last !== null && now - this.last > 750) this.tracks = []
    this.last = now
    const pairs = []
    detections.forEach((d, di) => this.tracks.forEach((t, ti) => {
      const overlap = iou(d.box, t.box)
      if (overlap >= .35) pairs.push({di, ti, overlap})
    }))
    pairs.sort((a,b) => b.overlap-a.overlap)
    const assigned = new Map(), used = new Set()
    for (const p of pairs) if (!assigned.has(p.di) && !used.has(p.ti)) { assigned.set(p.di,p.ti); used.add(p.ti) }
    const next = detections.map((d, di) => {
      // Crowded or duplicate boxes cannot be reliably associated: never mix their histories.
      const ambiguous = pairs.filter(p => p.di===di).length > 1 ||
        pairs.some(p => p.di===di && pairs.filter(q => q.ti===p.ti).length > 1)
      const conflict = detections.some((other, j) => j!==di && other.class_id!==d.class_id && iou(other.box,d.box)>.65)
      const old = !ambiguous && assigned.has(di) ? this.tracks[assigned.get(di)] : null
      const track = {id:old?.id ?? this.nextId++, box:[...d.box], history:old ? [...old.history] : [], first:old?.first ?? now}
      track.history.push({cls:d.class_id, confidence:d.confidence, conflict:conflict || ambiguous})
      track.history = track.history.slice(-5)
      const votes=[0,0]
      track.history.forEach((h,i) => { votes[h.cls] += h.confidence * Math.pow(.8,track.history.length-1-i) })
      const winner=votes[0]>=votes[1]?0:1
      const recent=track.history.slice(-3)
      // Any conflict in this short history causes abstention; persistent model errors can still stabilize.
      const stable=recent.length===3 && track.history.every(h=>h.cls===winner && !h.conflict) && recent.every(h=>h.cls===winner) && votes[winner]/Math.max(.0001,votes[0]+votes[1])>=.8
      return {...track, raw:d, stable_class:stable?winner:null, class_name:stable?(winner===0?'With Helmet':'Without Helmet'):'Uncertain', stable_after_ms:stable?now-track.first:null}
    })
    this.tracks=next // Unmatched objects disappear immediately; no predicted or old boxes are drawn.
    return next
  }
}
export async function renderLiveFrame(blob, tracks) {
  const bitmap=await createImageBitmap(blob)
  try {
    const canvas=document.createElement('canvas'); canvas.width=bitmap.width; canvas.height=bitmap.height
    const ctx=canvas.getContext('2d'); ctx.drawImage(bitmap,0,0)
    ctx.font=`${Math.max(14,Math.round(canvas.width/35))}px Arial`;ctx.lineWidth=3
    for(const t of tracks) {
      const [x1,y1,x2,y2]=t.box;const color=t.stable_class===null?'#8b6300':t.stable_class===0?'#007d55':'#b94200'
      ctx.strokeStyle=color;ctx.strokeRect(x1,y1,x2-x1,y2-y1)
      const text=`${t.class_name} | raw ${t.raw.class_name} ${Math.round(t.raw.confidence*100)}%`
      const x=Math.max(0,Math.min(x1,canvas.width-ctx.measureText(text).width-8)),y=Math.max(20,y1)
      ctx.fillStyle=color;ctx.fillRect(x,y-20,Math.min(canvas.width,ctx.measureText(text).width+8),24)
      ctx.fillStyle='white';ctx.fillText(text,x+4,y-2)
    }
    return canvas.toDataURL('image/jpeg',.9)
  } finally { bitmap.close() }
}
