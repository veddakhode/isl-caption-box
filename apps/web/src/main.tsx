import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App.tsx';
import { LearnISLPage, isLearnRoute } from './LearnISLPage.tsx';
import './index.css';

const rootEl = document.getElementById('root');
if (!rootEl) {
  throw new Error('Root element #root not found in index.html');
}

const learnRoute = isLearnRoute(window.location.pathname);
if (learnRoute) document.title = 'Learn ISL | ISL Caption Box';

createRoot(rootEl).render(
  <StrictMode>
    {learnRoute ? <LearnISLPage /> : <App />}
  </StrictMode>,
);
