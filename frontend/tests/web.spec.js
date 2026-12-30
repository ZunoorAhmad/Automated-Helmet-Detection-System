import { readFileSync } from 'node:fs'
import { test, expect } from '@playwright/test'

const sample = new URL('../../data/processed/helmet_detection_cloud_v2/images/val/BikesHelmets303.png', import.meta.url)

test('real upload, browser output, history inspection and clear', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Dashboard' })).toBeVisible()
  await expect(page.getByText('Model online')).toBeVisible()
  await expect(page.getByText('No image detections yet')).toBeVisible()
  await page.getByRole('link', { name: 'Analyze image' }).click()
  const input = page.getByLabel('Choose an image file')
  await input.setInputFiles({ name: 'invalid.png', mimeType: 'image/png', buffer: Buffer.from('not an image') })
  await page.getByRole('button', { name: 'Detect Helmets' }).click()
  await expect(page.getByRole('alert')).toHaveText(/image is damaged/)
  await input.setInputFiles({ name: 'BikesHelmets303.png', mimeType: 'image/png', buffer: readFileSync(sample) })
  await expect(page.getByAltText('Original upload')).toBeVisible()
  const response = page.waitForResponse(response => response.url().endsWith('/api/detect/image') && response.ok())
  await page.getByRole('button', { name: 'Detect Helmets' }).click()
  const result = await (await response).json()
  expect(result.with_helmet).toBeGreaterThan(0)
  expect(result.without_helmet).toBeGreaterThan(0)
  await expect(page.getByAltText('Annotated helmet detections')).toBeVisible()
  await expect(page.getByRole('listitem').first()).toBeVisible()
  await page.getByRole('link', { name: 'Dashboard', exact: true }).click()
  await expect(page.getByText('Session detections')).toBeVisible()
  await page.getByRole('button', { name: /BikesHelmets303/ }).click()
  await expect(page.getByAltText('Saved result for BikesHelmets303.png')).toBeVisible()
  await page.getByRole('button', { name: 'Clear history' }).click()
  await page.getByRole('button', { name: 'Confirm clear history' }).click()
  await expect(page.getByText('No image detections yet')).toBeVisible()
  await page.getByRole('link', { name: 'Model info' }).click()
  await expect(page.getByText(/40 epochs on Tesla T4 GPU 0/)).toBeVisible()
})

test('image request exposes loading and a recoverable backend error', async ({ page }) => {
  let unblock
  const wait = new Promise(resolve => { unblock = resolve })
  await page.route('**/api/detect/image', async route => {
    await wait
    await route.fulfill({ status: 500, json: { detail: 'Detection failed. Try again.' } })
  })
  await page.goto('/#image')
  await page.getByLabel('Choose an image file').setInputFiles({
    name: 'sample.png', mimeType: 'image/png', buffer: readFileSync(sample),
  })
  await page.getByRole('button', { name: 'Detect Helmets' }).click()
  try {
    await expect(page.getByRole('button', { name: 'Detecting…' })).toBeDisabled()
    await expect(page.getByRole('status')).toContainText('Running YOLO11n')
  } finally { unblock() }
  await expect(page.getByRole('alert')).toHaveText('Detection failed. Try again.')
  await expect(page.getByRole('button', { name: 'Detect Helmets' })).toBeEnabled()
})

test('mock camera uses real frame API and releases tracks on stop and navigation', async ({ page }) => {
  await page.addInitScript(() => {
    window.cameraTracks = []
    navigator.mediaDevices.getUserMedia = async () => {
      const canvas = document.createElement('canvas')
      canvas.width = 640
      canvas.height = 480
      const context = canvas.getContext('2d')
      context.fillStyle = '#bbbbbb'
      const stream = canvas.captureStream(15)
      const timer = setInterval(() => context.fillRect(0, 0, 640, 480), 35)
      const track = stream.getVideoTracks()[0]
      const stop = track.stop.bind(track)
      track.stop = () => { clearInterval(timer); stop() }
      window.cameraTracks.push(track)
      return stream
    }
  })
  await page.goto('/#live')
  const response = page.waitForResponse(response => response.url().endsWith('/api/detect/frame') && response.ok())
  await page.getByRole('button', { name: 'Start Camera' }).click()
  expect((await (await response).json()).annotated_image).toMatch(/^data:image\/jpeg;base64,/)
  await expect(page.getByAltText('Annotated webcam frame')).toBeVisible()
  await expect(page.getByText(/^\d+(\.\d+)? FPS$/)).toBeVisible()
  await page.getByRole('button', { name: 'Stop Camera' }).click()
  await expect.poll(() => page.evaluate(() => window.cameraTracks[0].readyState)).toBe('ended')
  await expect(page.getByAltText('Annotated webcam frame')).toHaveCount(0)
  await page.getByRole('button', { name: 'Start Camera' }).click()
  await expect(page.getByText('Camera active')).toBeVisible()
  await page.getByRole('link', { name: 'Dashboard', exact: true }).click()
  await expect.poll(() => page.evaluate(() => window.cameraTracks[1].readyState)).toBe('ended')
})

test('camera permission denied message on a mobile dark-mode viewport', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 820 })
  await page.emulateMedia({ colorScheme: 'dark', reducedMotion: 'reduce' })
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => { throw new DOMException('Denied', 'NotAllowedError') }
  })
  await page.goto('/#live')
  await page.getByRole('button', { name: 'Start Camera' }).click()
  await expect(page.getByRole('alert')).toContainText('Camera access was denied')
  await expect(page.getByRole('button', { name: 'Stop Camera' })).toBeDisabled()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(375)
})

test('leaving while the camera permission request is pending releases the late stream', async ({ page }) => {
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = () => new Promise(resolve => {
      window.grantCamera = () => {
        const canvas = document.createElement('canvas')
        const stream = canvas.captureStream()
        window.lateTrack = stream.getVideoTracks()[0]
        resolve(stream)
      }
    })
  })
  await page.goto('/#live')
  await page.getByRole('button', { name: 'Start Camera' }).click()
  await expect(page.getByText('Requesting camera access')).toBeVisible()
  await page.getByRole('link', { name: 'Dashboard', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Dashboard' })).toBeVisible()
  await page.evaluate(() => window.grantCamera())
  await expect.poll(() => page.evaluate(() => window.lateTrack.readyState)).toBe('ended')
})


test('empty result and successful pages produce no browser errors', async ({ page }) => {
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()) })
  await page.route('**/api/detect/image', route => route.fulfill({ json: {
    width: 100, height: 100, total: 0, with_helmet: 0, without_helmet: 0,
    detections: [], annotated_image: 'data:image/png;base64,' + readFileSync(sample).toString('base64'), processing_ms: 1,
  } }))
  await page.goto('/#image')
  await page.getByLabel('Choose an image file').setInputFiles({name:'sample.png',mimeType:'image/png',buffer:readFileSync(sample)})
  await page.getByRole('button', {name:'Detect Helmets'}).click()
  await expect(page.getByText('No helmets or unprotected heads detected')).toBeVisible()
  expect(errors).toEqual([])
})


test('live stabilization abstains, clears missing boxes and resets between camera sessions', async ({page})=>{
 await page.addInitScript(()=>{window.cameraTracks=[];navigator.mediaDevices.getUserMedia=async()=>{const c=document.createElement('canvas');c.width=640;c.height=480;const ctx=c.getContext('2d');const timer=setInterval(()=>ctx.fillRect(0,0,640,480),30);const s=c.captureStream(15);const t=s.getVideoTracks()[0];const stop=t.stop.bind(t);t.stop=()=>{clearInterval(timer);stop()};cameraTracks.push(t);return s}})
 let cls=0,empty=false
 await page.route('**/api/detect/frame',route=>route.fulfill({json:{width:640,height:480,total:empty?0:1,with_helmet:cls===0?1:0,without_helmet:cls===1?1:0,processing_ms:1,annotated_image:'unused',detections:empty?[]:[{class_id:cls,class_name:cls===0?'With Helmet':'Without Helmet',confidence:.8,box:[20,20,120,120]}]}}))
 await page.goto('/#live');await page.getByLabel('Temporal stabilization (live only)').check();await page.getByRole('button',{name:'Start Camera',exact:true}).click()
 await expect(page.getByText(/Track .*Uncertain;/)).toBeVisible()
 await expect(page.getByText(/Track .*With Helmet;/)).toBeVisible()
 cls=1;await expect(page.getByText(/Track .*Uncertain;/)).toBeVisible()
 empty=true;await expect(page.getByText(/^Track /)).toHaveCount(0)
 await page.getByRole('button',{name:'Stop Camera',exact:true}).click()
 await expect.poll(()=>page.evaluate(()=>cameraTracks[0].readyState)).toBe('ended')
 empty=false;cls=0;await page.getByRole('button',{name:'Start Camera',exact:true}).click()
 await expect(page.getByText(/Track .*Uncertain;/)).toBeVisible()
 await page.getByRole('button',{name:'Stop Camera',exact:true}).click()
 await expect.poll(()=>page.evaluate(()=>cameraTracks.every(t=>t.readyState==='ended'))).toBe(true)
})
