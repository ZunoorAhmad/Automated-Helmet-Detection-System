import { useEffect, useRef, useState } from 'react'
import { detect } from './api'
import { TemporalTracker, renderLiveFrame } from './temporal'
import { Empty, Heading, Icon, Stats, zeroCounts } from './ui'

function cameraError(error) {
  if (error.name === 'NotAllowedError') return 'Camera access was denied. Allow camera access in your browser and Windows privacy settings.'
  if (error.name === 'NotFoundError') return 'No camera was found. Connect or enable your webcam.'
  if (error.name === 'NotReadableError') return 'The camera could not be opened. Close other apps using it and try again.'
  return error.message || 'The camera could not be started.'
}

export default function LivePage({ record }) {
  const [state, setState] = useState('idle')
  const [result, setResult] = useState(null)
  const [fps, setFps] = useState(null)
  const [error, setError] = useState('')
  const [interval, setIntervalMs] = useState(180)
  const [width, setWidth] = useState(640)
  const [quality, setQuality] = useState(85)
  const [stabilize, setStabilize] = useState(false)
  const diagnostics = useRef([])
  const video = useRef(null)
  const session = useRef(null)

  function release() {
    const active = session.current
    session.current = null
    if (active) {
      clearTimeout(active.timer)
      clearTimeout(active.expiry)
      active.request?.abort()
      active.stream?.getTracks().forEach(track => track.stop())
    }
    if (video.current) video.current.srcObject = null
  }

  useEffect(() => {
    window.addEventListener('pagehide', release)
    return () => {
      window.removeEventListener('pagehide', release)
      release()
    }
  }, [])

  function stop(message = '') {
    release()
    setState('idle')
    setResult(null)
    setFps(null)
    setError(message)
  }

  async function start() {
    if (session.current) return
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera access requires localhost or a secure HTTPS page.')
      return
    }
    const frameWidth = Number(width), jpegQuality = Number(quality), delay = Number(interval)
    if (!Number.isInteger(frameWidth) || frameWidth < 320 || frameWidth > 960 ||
        !Number.isInteger(jpegQuality) || jpegQuality < 40 || jpegQuality > 95 ||
        !Number.isInteger(delay) || delay < 80 || delay > 2000) {
      setError('Use a frame width of 320–960 px, JPEG quality of 40–95%, and interval of 80–2000 ms.')
      return
    }
    const active = { stream: null, timer: null, request: null, tracker: new TemporalTracker() }
    diagnostics.current = []
    session.current = active
    setState('starting')
    setError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: frameWidth }, facingMode: 'user' }, audio: false,
      })
      if (session.current !== active) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      active.stream = stream
      stream.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
        if (session.current === active) stop('The webcam disconnected or access was revoked.')
      }, { once: true }))
      video.current.srcObject = stream
      await video.current.play()
      if (session.current !== active) return
      setState('live')
      const canvas = document.createElement('canvas')
      const context = canvas.getContext('2d')
      if (!context) throw new Error('The browser could not prepare video frames.')
      const completions = []

      async function processFrame() {
        if (session.current !== active) return
        const started = performance.now()
        try {
          const source = video.current
          if (source?.videoWidth && source.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
            canvas.width = Math.min(frameWidth, source.videoWidth)
            canvas.height = Math.max(1, Math.round(source.videoHeight * canvas.width / source.videoWidth))
            context.drawImage(source, 0, 0, canvas.width, canvas.height)
            const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', jpegQuality / 100))
            if (session.current !== active) return
            if (!blob) throw new Error('The browser could not encode the camera frame.')
            active.request = new AbortController()
            const detection = await detect('frame', blob, active.request.signal)
            if (session.current !== active) return
            completions.push(performance.now())
            if (completions.length > 11) completions.shift()
            if (completions.length > 1) {
              setFps((completions.length - 1) * 1000 / (completions.at(-1) - completions[0]))
            }
            const tracks = active.tracker.update(detection.detections, performance.now())
            const displayTracks = stabilize ? tracks : tracks.map(t => ({...t, stable_class:t.raw.class_id, class_name:t.raw.class_name}))
            const annotated = await renderLiveFrame(blob, displayTracks)
            if (session.current !== active) return
            const displayed = {...detection, annotated_image:annotated,
              with_helmet:displayTracks.filter(t=>t.stable_class===0).length,
              without_helmet:displayTracks.filter(t=>t.stable_class===1).length,
              uncertain:displayTracks.filter(t=>t.stable_class===null).length, tracks:displayTracks}
            diagnostics.current.push({time:new Date().toISOString(), raw:detection.detections, tracks:displayTracks, processing_ms:detection.processing_ms})
            if(diagnostics.current.length>300) diagnostics.current.shift()
            setResult(displayed)
            clearTimeout(active.expiry)
            active.expiry=setTimeout(()=>{if(session.current===active){setResult(null);active.tracker.reset()}},750)
            setError('')
            record({...displayed, total:displayed.with_helmet + displayed.without_helmet})
          }
        } catch (error) {
          if (session.current !== active) return
          if (error.status === 429) {
            setError('Detector busy. Retrying the next frame…')
          } else {
            stop(error.message)
            return
          }
        } finally {
          active.request = null
        }
        if (session.current === active) {
          active.timer = setTimeout(processFrame, Math.max(0, delay - (performance.now() - started)))
        }
      }
      processFrame()
    } catch (error) {
      if (session.current === active) stop(cameraError(error))
    }
  }

  return <>
    <Heading title="Live detection">Run helmet detection on frames from your browser camera.</Heading>
    <div className="live-layout">
      <section className="card">
        <div className="section-heading"><h2>Detection feed</h2>
          <span className="chip"><i className={`dot ${state === 'live' ? 'good' : ''}`} />{state === 'live' ? 'Camera active' : state === 'starting' ? 'Requesting camera' : 'Camera off'}</span>
        </div>
        <div className="preview live-preview">
          <video ref={video} playsInline muted aria-label="Webcam preview" hidden={state !== 'live' || !!result} />
          {result && <img src={result.annotated_image} alt="Annotated webcam frame" />}
          {state !== 'live' && <Empty icon="camera" title={state === 'starting' ? 'Requesting camera access' : 'Camera is off'}>
            {state === 'starting' ? 'Allow access when the browser asks.' : 'Select Start Camera when you’re ready.'}
          </Empty>}
        </div>
      </section>
      <section className="card controls-card">
        <h2>Camera controls</h2>
        <p className="muted">Detection starts when the camera opens.</p>
        <div className="actions">
          <button className="button primary" disabled={state !== 'idle'} onClick={start}><Icon name="camera" />Start Camera</button>
          <button className="button" disabled={state === 'idle'} onClick={() => stop()}>Stop Camera</button>
        </div>
        <div className="settings">
          <label><input type="checkbox" checked={stabilize} onChange={e=>setStabilize(e.target.checked)} disabled={state !== 'idle'} />Temporal stabilization (live only)</label>
          <label>Frame width (px)<input type="number" min="320" max="960" value={width} onChange={e => setWidth(e.target.value)} disabled={state !== 'idle'} /></label>
          <label>JPEG quality (%)<input type="number" min="40" max="95" value={quality} onChange={e => setQuality(e.target.value)} disabled={state !== 'idle'} /></label>
          <label>Frame interval (ms)<input type="number" min="80" max="2000" value={interval} onChange={e => setIntervalMs(e.target.value)} disabled={state !== 'idle'} /></label>
        </div>
        <div className="readout"><span>Processing rate</span><strong>{fps === null ? '— FPS' : `${fps.toFixed(1)} FPS`}</strong></div>
        {error && <p className="error" role="alert">{error}</p>}
      </section>
    </div>
    <Stats counts={result || zeroCounts} title="Objects in frame" />
    <p className="muted">Uncertain: {result?.uncertain || 0}. Stabilization can repeat model errors; consistency does not establish correctness. Raw confidence remains visible. Dashboard class counts exclude uncertain observations.</p>
    {result?.tracks?.map(t=><p key={t.id}>Track {t.id}: {t.class_name}; raw {t.raw.class_name} {(t.raw.confidence*100).toFixed(1)}%</p>)}
    <button className="button" onClick={()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(diagnostics.current,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='live-diagnostics.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}}>Download raw/stabilized diagnostics (last 300 frames)</button>
  </>
}
