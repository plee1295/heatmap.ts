import { defineConfig } from 'tsup'

export default defineConfig({
  entry: ['src/main.ts'],   // your library entry
  format: ['esm'],          // ESM-only, since "type": "module"
  dts: false,               // we use tsc for .d.ts
  sourcemap: true,
  minify: true,
  splitting: false,         // single-file bundle
  clean: true,              // clean dist before build
  target: 'es2020'
})
