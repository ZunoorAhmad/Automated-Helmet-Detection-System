import { useEffect, useState } from 'react'
import { api } from './api'
import ImagePage from './ImagePage'
import LivePage from './LivePage'
import { Empty, Heading, Icon, Results, Stats, timestamp, zeroCounts } from './ui'

const pages = [
  ['dashboard', 'Dashboard', 'dashboard'], ['image', 'Image detection', 'image'],
  ['live', 'Live detection', 'camera'], ['history', 'History', 'history'], ['model', 'Model info', 'model'],
]
const currentPage = () => pages.find(([id]) => `#${id}` === window.location.hash)?.[0] || 'dashboard'
const add = (a, b) => ({
  total: a.total + b.total, with_helmet: a.with_helmet + b.with_helmet, without_helmet: a.without_helmet + b.without_helmet,
})

function HistoryList({ items, onSelect }) {
  if (!items.length) return <Empty icon="history" title="No image detections yet">Analyze an image to add it to your session history.</Empty>
  return <ul className="history-list">{items.map(item => <li key={item.id}>
    <button className="history-row" onClick={() => onSelect(item.id)}>
      <img src={item.result.annotated_image} alt="" />
      <span><strong>{item.name}</strong><small>{timestamp(item.time)} · {item.result.with_helmet} with helmet · {item.result.without_helmet} without</small></span>
      <span className="history-total">{item.result.total} {item.result.total === 1 ? 'object' : 'objects'}</span><Icon name="arrow" size={16} />
    </button>
  </li>)}</ul>
}

function Dashboard({ health, session, items, onSelect }) {
  const counts = session.counts
  const helmetPercent = counts.total ? Math.round(100 * counts.with_helmet / counts.total) : 0
  return <>
    <Heading title="Dashboard">Review helmet use in still images or your live camera feed.</Heading>
    <section className="card overview">
      <div><span className="chip blue"><Icon name="model" size={14} /> {health?.model?.replace('Ultralytics ', '') || 'Detector'}</span>
        <h2>Automated Helmet Detection System</h2>
        <p>Analyze images and browser webcam frames with the project’s trained two-class detector.</p>
        <div className="actions"><a className="button primary" href="#image"><Icon name="image" />Analyze image</a>
          <a className="button" href="#live"><Icon name="camera" />Open live detection</a></div>
      </div>
      <div className="overview-status">
        <span className="icon-tile blue"><Icon name="scan" size={26} /></span>
        <strong>{health?.model_loaded ? 'Detector ready' : health === null ? 'Checking detector' : 'Detector offline'}</strong>
        <span>{session.mode ? `Last detection: ${session.mode}` : 'Awaiting your first detection'}</span>
      </div>
    </section>
    <Stats counts={counts} title="Session detections" />
    <div className="dashboard-grid">
      <section className="card"><div className="section-heading"><h2>Recent image detections</h2><a href="#history">View history <Icon name="arrow" size={14} /></a></div>
        <HistoryList items={items.slice(0, 4)} onSelect={onSelect} />
      </section>
      <section className="card"><h2>Class distribution</h2>
        <p className="muted">Counts include repeated detections across webcam frames.</p>
        {counts.total ? <>
          <div className="distribution" role="img" aria-label={`${helmetPercent}% with helmet, ${100 - helmetPercent}% without helmet`}>
            <div style={{ width: `${helmetPercent}%` }} />
          </div>
          <div className="legend"><span><i className="dot good" />With Helmet</span><strong>{helmetPercent}%</strong>
            <span><i className="dot warn" />Without Helmet</span><strong>{100 - helmetPercent}%</strong></div>
        </> : <Empty icon="scan" title="No detections to chart">The distribution appears when the model returns objects.</Empty>}
      </section>
    </div>
  </>
}

function History({ items, selected, onSelect, clear }) {
  const [confirm, setConfirm] = useState(false)
  useEffect(() => {
    if (!confirm) return
    const timer = setTimeout(() => setConfirm(false), 4000)
    return () => clearTimeout(timer)
  }, [confirm])
  const item = items.find(entry => entry.id === selected)
  return <>
    <Heading title="Detection history" action={items.length > 0 &&
      <button className={`button ${confirm ? 'danger' : ''}`} onClick={() => {
        if (confirm) { clear(); setConfirm(false) } else setConfirm(true)
      }}>{confirm ? 'Confirm clear history' : 'Clear history'}</button>}>
      Review uploaded image results from this tab. History clears when the page reloads.
    </Heading>
    <section className="card"><div className="section-heading"><h2>Image results</h2><span className="chip">{items.length} saved this session</span></div>
      <HistoryList items={items} onSelect={onSelect} /></section>
    {item && <>
      <section className="card"><div className="section-heading"><h2>{item.name}</h2><time dateTime={item.time}>{new Date(item.time).toLocaleString()}</time></div>
        <div className="preview"><img src={item.result.annotated_image} alt={`Saved result for ${item.name}`} /></div></section>
      <Results result={item.result} />
    </>}
  </>
}

function ModelPage() {
  const [model, setModel] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    api('model/info', { signal: controller.signal }).then(setModel).catch(error => {
      if (!controller.signal.aborted) setError(error.message)
    })
    return () => controller.abort()
  }, [])
  return <>
    <Heading title="Model information">Checkpoint, training configuration, and dataset provenance.</Heading>
    {error && <p className="error" role="alert">{error}</p>}
    {!model && !error && <p role="status">Loading model information…</p>}
    {model && <div className="dashboard-grid">
      <section className="card"><span className="icon-tile blue"><Icon name="model" /></span><h2>{model.architecture}</h2>
        <dl><dt>Checkpoint</dt><dd><code>{model.checkpoint}</code></dd>
          <dt>Classes</dt><dd>{Object.entries(model.classes).map(([id, name]) => <div key={id}>{id} · {name}</div>)}</dd>
          <dt>Training</dt><dd>{model.training ? <>{model.training.epochs} epochs on {model.training.device}, {model.training.image_size} px, batch {model.training.batch}, seed {model.training.seed}</> : 'Custom checkpoint; training provenance unavailable.'}</dd>
        </dl>
      </section>
      <section className="card"><h2>Dataset and limitations</h2>
        <p><a href={model.dataset.url} target="_blank" rel="noreferrer">{model.dataset.name} on Kaggle</a> matches the local archive’s BikesHelmets filenames. The Kaggle listing credits {model.dataset.credit}.</p>
        <p>Pascal VOC annotations were repaired and converted to YOLO labels. The experiments used the reviewed, frozen Cloud v2 dataset with 373 training, 76 validation and 75 test images. YOLO letterboxes and normalizes inputs at {model.inference_size} px for inference.</p>
        <p className="muted">{model.evaluation ? `${model.architecture} achieved ${(model.evaluation.ap50 * 100).toFixed(2)}% AP50 and ${(model.evaluation.ap50_95 * 100).toFixed(2)}% AP50-95 in the ${model.evaluation.images}-image ${model.evaluation.split}. Small objects, indoor webcam appearances, and label limitations remain.` : 'A custom checkpoint is configured; recorded evaluation does not describe it.'} Predictions can miss objects or label them incorrectly.</p>
      </section>
    </div>}
  </>
}

export default function App() {
  const [page, setPage] = useState(currentPage)
  const [items, setItems] = useState([])
  const [selected, setSelected] = useState(null)
  const [session, setSession] = useState({ counts: zeroCounts, mode: null })
  const [health, setHealth] = useState(null)
  useEffect(() => {
    const change = () => { setPage(currentPage()); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    const controller = new AbortController()
    api('health', { signal: controller.signal }).then(setHealth).catch(() => {
      if (!controller.signal.aborted) setHealth({ model_loaded: false })
    })
    return () => controller.abort()
  }, [page])

  function record(result, mode) {
    setSession(previous => ({ counts: add(previous.counts, result), mode }))
  }
  function recordImage(name, result) {
    record(result, 'Image')
    const entry = { id: crypto.randomUUID(), name, time: new Date().toISOString(), result }
    setItems(previous => [entry, ...previous].slice(0, 30))
  }
  function inspect(id) {
    setSelected(id)
    window.location.hash = 'history'
  }
  return <>
    <a className="skip" href="#main-content" onClick={event => { event.preventDefault(); document.querySelector('main').focus() }}>Skip to content</a>
    <div className="topbar"><div className="top-inner">
      <a className="brand" href="#dashboard"><span><Icon name="shield" size={23} /></span> Helmet Detection</a>
      <nav aria-label="Main navigation">{pages.map(([id, title, icon]) =>
        <a key={id} href={`#${id}`} aria-current={page === id ? 'page' : undefined}><Icon name={icon} size={17} />{title}</a>
      )}</nav>
      <span className={`chip api-chip ${health?.model_loaded ? 'good' : ''}`}><i className={`dot ${health?.model_loaded ? 'good' : ''}`} />
        {health === null ? 'Connecting' : health.model_loaded ? 'Model online' : 'API offline'}</span>
    </div></div>
    <main id="main-content" tabIndex="-1" key={page}>
      {page === 'dashboard' && <Dashboard health={health} session={session} items={items} onSelect={inspect} />}
      {page === 'image' && <ImagePage record={recordImage} />}
      {page === 'live' && <LivePage record={result => record(result, 'Live camera')} />}
      {page === 'history' && <History items={items} selected={selected} onSelect={setSelected} clear={() => { setItems([]); setSelected(null) }} />}
      {page === 'model' && <ModelPage />}
    </main>
  </>
}
