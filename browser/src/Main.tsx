import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import './styles/tokens.css';
import './styles/fonts.css';

async function mountApp() {
  // HTML preloads start the downloads early. Explicit loads also prepare the
  // fonts before any text is mounted, including the initially empty result.
  const fonts = await Promise.allSettled([
    document.fonts.load('400 24px "Inter"'),
    document.fonts.load('400 20px "Departure Mono"'),
  ]);

  // A failed font request must not prevent the app from opening.
  if (fonts.some(font => font.status === 'rejected')) {
    console.warn('A font could not load; using the configured fallback.');
  }

  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}

void mountApp();
