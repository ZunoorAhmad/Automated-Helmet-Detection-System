import { useEffect, useRef, useState } from 'react'
import { detect } from './api'
import { Empty, Heading, Icon, Results } from './ui'

const types = ['image/jpeg', 'image/png', 'image/webp']

export default function ImagePage({ record }) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const input = useRef(null)
  const request = useRef(null)

  useEffect(() => () => request.current?.abort(), [])
  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function select(next) {
    request.current?.abort()
    request.current = null
    setPending(false)
    setResult(null)
    setPreview('')
    setFile(null)
    setError('')
    if (!next) return
    if (!types.includes(next.type)) return setError('Choose a JPEG, PNG, or WebP image.')
    if (!next.size || next.size > 8 * 1024 * 1024) return setError('Choose a non-empty image up to 8 MiB.')
    setFile(next)
  }

  async function run() {
    if (!file || request.current) return
    const controller = new AbortController()
    request.current = controller
    setPending(true)
    setError('')
    setResult(null)
    try {
      const detection = await detect('image', file, controller.signal)
      if (controller.signal.aborted) return
      setResult(detection)
      record(file.name, detection)
    } catch (error) {
      if (!controller.signal.aborted) setError(error.message)
    } finally {
      if (request.current === controller) {
        request.current = null
        setPending(false)
      }
    }
  }

  return <>
    <Heading title="Image detection">Upload a still image to inspect helmet use.</Heading>
    <section className="card upload-card">
      <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" aria-label="Choose an image file" hidden
        onChange={event => { if (event.target.files[0]) select(event.target.files[0]); event.target.value = '' }} />
      <button type="button" className={`dropzone ${dragging ? 'dragging' : ''}`} onClick={() => input.current.click()}
        onDragOver={event => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)}
        onDrop={event => { event.preventDefault(); setDragging(false); if (event.dataTransfer.files[0]) select(event.dataTransfer.files[0]) }}>
        <span className="icon-tile"><Icon name="upload" size={24} /></span>
        <strong>{file ? file.name : 'Drop an image here'}</strong>
        <span>{file ? 'Browse to replace the image' : 'Browse files · JPEG, PNG or WebP · up to 8 MiB'}</span>
      </button>
      <div className="actions"><button className="button primary" disabled={!file || pending} onClick={run}>
        <Icon name="scan" />{pending ? 'Detecting…' : 'Detect Helmets'}</button>
        {file && <button className="button" onClick={() => select(null)}>Clear image</button>}
        {pending && <span role="status" className="muted">Running YOLO11n inference…</span>}
      </div>
      {error && <p className="error" role="alert">{error}</p>}
    </section>
    {file && <div className="preview-grid">
      <section className="card"><h2>Original image</h2><div className="preview">{preview &&
        <img src={preview} alt="Original upload" onError={() => setError('The image preview could not be decoded.')} />}</div></section>
      <section className="card"><h2>Annotated result</h2><div className="preview">
        {result ? <img src={result.annotated_image} alt="Annotated helmet detections" /> :
          <Empty title={pending ? 'Analyzing image…' : 'Ready for detection'}>{pending ? 'Waiting for the model response.' : 'Select Detect Helmets to see the result here.'}</Empty>}
      </div></section>
    </div>}
    <Results result={result} />
  </>
}
