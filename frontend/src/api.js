export async function api(path, options) {
  let response
  try {
    response = await fetch(`/api/${path}`, options)
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new Error('Cannot reach the detection API. Check that FastAPI is running.')
  }
  const payload = await response.json().catch(() => null)
  if (!response.ok || !payload) {
    const error = new Error(typeof payload?.detail === 'string'
      ? payload.detail : 'The detection API could not complete the request.')
    error.status = response.status
    throw error
  }
  return payload
}

export function detect(mode, file, signal) {
  const body = new FormData()
  body.append('file', file, mode === 'frame' ? 'camera.jpg' : file.name)
  return api(`detect/${mode}`, { method: 'POST', body, signal })
}
