import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

const local = path => fileURLToPath(new URL(path, import.meta.url));

export default defineConfig({
  base: './',
  server: { fs: { allow: [local('.'), local('../assets')] } },
  build: { rollupOptions: { input: { home: local('index.html'), benchmark: local('benchmark.html'), tasks: local('tasks.html') } } }
});
