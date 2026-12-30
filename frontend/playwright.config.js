import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests',
  workers: 1,
  use: {
    baseURL: process.env.HELMET_TEST_URL || 'http://localhost:5173',
    channel: process.env.HELMET_TEST_BROWSER || undefined,
  },
})
