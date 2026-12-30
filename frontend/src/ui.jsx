const paths = {
  shield: <><path d="M12 3 4 6v5c0 5 3.4 8.3 8 10 4.6-1.7 8-5 8-10V6z"/><path d="m8.5 12 2.2 2.2 4.8-4.8"/></>,
  dashboard: <><rect x="3" y="3" width="7" height="7" rx="1.4"/><rect x="14" y="3" width="7" height="7" rx="1.4"/><rect x="3" y="14" width="7" height="7" rx="1.4"/><rect x="14" y="14" width="7" height="7" rx="1.4"/></>,
  image: <><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="9" r="1.5"/><path d="m3 16 4-4 4 4 4-5 6 6"/></>,
  camera: <><rect x="3" y="6" width="13" height="12" rx="2"/><path d="m16 10 5-3v10l-5-3"/></>,
  history: <><path d="M3 12a9 9 0 1 1 2.6 6.4M3 5v7h7"/><path d="M12 7v5l3 2"/></>,
  model: <><rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/></>,
  scan: <><path d="M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3M4 12h16"/><path d="M9 8h6m-6 8h6"/></>,
  alert: <><path d="M10.3 4.4 2.9 18a1.4 1.4 0 0 0 1.2 2h15.8a1.4 1.4 0 0 0 1.2-2L13.7 4.4a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4m0 3h.01"/></>,
  arrow: <path d="M4 12h15m-6-6 6 6-6 6"/>,
  upload: <><path d="M12 15V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></>,
}

export function Icon({ name, size = 20 }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none"
    stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">{paths[name]}</svg>
}

export function Heading({ title, children, action }) {
  return <header className="page-heading"><div><h1>{title}</h1><p>{children}</p></div>{action}</header>
}

export function Empty({ icon = 'scan', title, children }) {
  return <div className="empty"><span className="icon-tile"><Icon name={icon} size={25} /></span>
    <strong>{title}</strong>{children && <p>{children}</p>}</div>
}

export function Stats({ counts, title = 'Total objects' }) {
  return <div className="stats">
    {[[title, counts.total, 'scan', 'blue'], ['With Helmet', counts.with_helmet, 'shield', 'good'],
      ['Without Helmet', counts.without_helmet, 'alert', 'warn']].map(([label, value, icon, tone]) =>
      <div className="card stat" key={label}><span className={`icon-tile ${tone}`}><Icon name={icon} /></span>
        <div><p>{label}</p><strong>{value}</strong></div></div>)}
  </div>
}

export function Results({ result }) {
  if (!result) return null
  return <>
    <Stats counts={result} />
    <section className="card">
      <div className="section-heading"><h2>Detected objects</h2><span className="chip">{result.processing_ms} ms · backend</span></div>
      {result.total ? <ol className="detections">{[...result.detections].sort((a, b) => b.confidence - a.confidence).map((item, index) =>
        <li key={index}><span><i className={`dot ${item.class_id === 0 ? 'good' : 'warn'}`} />{item.class_name}</span>
          <strong>{Math.round(item.confidence * 100)}%</strong></li>)}</ol>
        : <Empty title="No helmets or unprotected heads detected">Try another image, or improve the lighting and framing.</Empty>}
    </section>
  </>
}

export const zeroCounts = { total: 0, with_helmet: 0, without_helmet: 0 }
export const timestamp = value => new Date(value).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
