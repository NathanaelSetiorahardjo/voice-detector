import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Phone testing note: the microphone only works on https or localhost, so a phone that opens
// http://<laptop-ip>:5173 can upload files but cannot record. See README.md.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
});
