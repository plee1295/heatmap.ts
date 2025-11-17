import { defineConfig } from 'vite'

export default defineConfig({
  root: '.',           // use project root (where index.html is)
  publicDir: false,    // optional, if you don't have a /public folder
  server: {
    port: 5173
  }
})
